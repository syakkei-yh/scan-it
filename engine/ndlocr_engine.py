"""NDLOCR-Lite ver.2 (ONNX) lazy singleton wrapper with:
  - Per-character softmax probabilities for PARSeq crops
  - Parallel confidence-gated cascade (rec30 / rec50 -> upgrade low-conf crops to rec100)
  - DEIM duplicate/overlapping line-box deduplication (eliminates double-line garbles)
  - TableCenterNet structure extraction (ORT 1.32+ DeformConv native) -> GFM Markdown
  - Optional variant kanji normalization (異体字包摂 via character_inclusion)
  - Explicit unload() to reclaim M1 8GB RAM after export batches.
"""
from __future__ import annotations

import gc
import importlib.util
import sys
import threading
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Optional, Sequence

import cv2
import numpy as np
from yaml import safe_load

from .vision_ocr import OcrLineItem, OcrPageResult, OcrTableItem, detect_headings

_ENGINE_LOCK = threading.Lock()
_SINGLETON: Optional["NDLOCREngine"] = None


def is_ndlocr_available() -> bool:
    """Check whether ndlocr-lite v2 modules are installed without importing heavy runtimes."""
    try:
        return all(
            importlib.util.find_spec(mod) is not None
            for mod in ("deim", "model_download", "parseq", "tablecenternet")
        )
    except Exception:
        return False


def normalize_variant_kanji(text: str) -> str:
    """Normalize old/variant kanji (異体字) to modern shinjitai using NDL's inclusion table."""
    if not text:
        return text
    try:
        from character_inclusion import apply_character_inclusion

        return apply_character_inclusion(text)
    except Exception:
        return text


def _softmax_rows(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=1, keepdims=True)


def _clean_punct_spaces_with_probs(chars: list[str], probs: list[float]) -> tuple[str, list[float]]:
    """Drop ASCII spaces immediately adjacent to Japanese comma/period while keeping probs aligned."""
    if not chars:
        return "", []
    n = len(chars)
    out_c: list[str] = []
    out_p: list[float] = []
    punct = {"、", "。"}
    for i, (ch, pr) in enumerate(zip(chars, probs)):
        if ch == " ":
            prev_ch = chars[i - 1] if i > 0 else ""
            next_ch = chars[i + 1] if i + 1 < n else ""
            if prev_ch in punct or next_ch in punct:
                continue
        out_c.append(ch)
        out_p.append(pr)
    return "".join(out_c), out_p


def _to_rgb(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
    # Book PDF Studio passes BGR OpenCV arrays
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def html_table_to_markdown(html: str) -> tuple[str, int, int]:
    """Convert a TableCenterNet HTML <table> into clean GFM Markdown respecting colspan/rowspan."""
    if not html or "<table" not in html.lower():
        return "", 0, 0
    try:
        from lxml import html as lxml_html

        doc = lxml_html.fromstring(html)
        tbl_nodes = doc.xpath("//table")
        if not tbl_nodes:
            return "", 0, 0
        tbl = tbl_nodes[0]
        tr_nodes = tbl.xpath(".//tr")
        if not tr_nodes:
            return "", 0, 0

        grid: dict[tuple[int, int], str] = {}
        max_col = 0
        for ri, tr in enumerate(tr_nodes):
            ci = 0
            cells = tr.xpath("./th|./td")
            for cell in cells:
                while (ri, ci) in grid:
                    ci += 1
                raw = " ".join("".join(cell.itertext()).split())
                escaped = raw.replace("|", "\\|")
                try:
                    colspan = max(1, int(cell.get("colspan") or 1))
                except ValueError:
                    colspan = 1
                try:
                    rowspan = max(1, int(cell.get("rowspan") or 1))
                except ValueError:
                    rowspan = 1
                for dr in range(rowspan):
                    for dc in range(colspan):
                        # Keep cell text in top-left slot; blank spanned duplicates for readability
                        grid[(ri + dr, ci + dc)] = escaped if (dr == 0 and dc == 0) else ""
                ci += colspan
                if ci > max_col:
                    max_col = ci

        num_rows = len(tr_nodes)
        if num_rows == 0 or max_col == 0:
            return "", 0, 0

        # Drop completely empty columns caused by uniform colspan (e.g. every row has colspan=2)
        active_cols: list[int] = []
        for c in range(max_col):
            if any(grid.get((r, c), "") != "" for r in range(num_rows)):
                active_cols.append(c)
        if not active_cols:
            return "", 0, 0

        md_rows: list[str] = []
        for r in range(num_rows):
            vals = [grid.get((r, c), "") for c in active_cols]
            if r > 0 and not any(vals):
                continue
            md_rows.append("| " + " | ".join(vals) + " |")
            if r == 0:
                md_rows.append("| " + " | ".join(["---"] * len(active_cols)) + " |")
        return "\n".join(md_rows), num_rows, len(active_cols)
    except Exception:
        return "", 0, 0


def _bbox_area(b: tuple[float, float, float, float]) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _bbox_intersection(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return iw * ih


def deduplicate_deim_line_dets(detections: list[dict[str, Any]], line_class_indices: set[int]) -> list[dict[str, Any]]:
    """Remove duplicate/overlapping DEIM line boxes (e.g. 2-row merged boxes or split line duplicates).

    Non-line detections (text_block, table, figure, etc.) are preserved untouched.
    """
    non_lines = [d for d in detections if int(d.get("class_index", -1)) not in line_class_indices]
    lines = [d for d in detections if int(d.get("class_index", -1)) in line_class_indices]
    if len(lines) <= 1:
        return detections

    def _is_vert(d: dict[str, Any]) -> bool:
        x0, y0, x1, y1 = d["box"]
        return (y1 - y0) > (x1 - x0) * 1.15

    def _thickness(d: dict[str, Any], vert: bool) -> float:
        x0, y0, x1, y1 = d["box"]
        return float(x1 - x0) if vert else float(y1 - y0)

    def _length(d: dict[str, Any], vert: bool) -> float:
        x0, y0, x1, y1 = d["box"]
        return float(y1 - y0) if vert else float(x1 - x0)

    kept_lines: list[dict[str, Any]] = []
    for orient_vert in (False, True):
        group = [d for d in lines if _is_vert(d) == orient_vert]
        if not group:
            continue
        thicknesses = [_thickness(d, orient_vert) for d in group]
        med_thick = float(np.median(thicknesses)) if thicknesses else 40.0
        drop = [False] * len(group)

        # Pass 1: drop abnormally fat merged boxes (> 1.60 * median thickness) that swallow normal lines
        for i, di in enumerate(group):
            ti = thicknesses[i]
            if ti <= med_thick * 1.60:
                continue
            bi = tuple(float(v) for v in di["box"])
            swallowed = 0
            for j, dj in enumerate(group):
                if i == j or thicknesses[j] > med_thick * 1.45:
                    continue
                bj = tuple(float(v) for v in dj["box"])
                inter = _bbox_intersection(bi, bj)
                if inter >= 0.55 * max(1.0, _bbox_area(bj)):
                    swallowed += 1
            if swallowed >= 1:
                drop[i] = True

        # Pass 2: resolve remaining same-orientation overlaps (>= 50% of smaller box area)
        active_indices = [i for i in range(len(group)) if not drop[i]]
        # Prefer normal thickness, longer coverage, then higher detector confidence
        def _rank(idx: int) -> tuple[float, float, float]:
            d = group[idx]
            th = thicknesses[idx]
            fat_penalty = 0.0 if th <= med_thick * 1.45 else -1.0
            conf = float(d.get("confidence", 0.0))
            ln = _length(d, orient_vert)
            # Strongly favor longer line when confidence is reasonable (>= 0.45)
            return (fat_penalty, ln if conf >= 0.45 else ln * 0.5, conf)

        active_indices.sort(key=_rank, reverse=True)
        final_idx: list[int] = []
        for idx in active_indices:
            bi = tuple(float(v) for v in group[idx]["box"])
            ai = max(1.0, _bbox_area(bi))
            is_dup = False
            for k in final_idx:
                bk = tuple(float(v) for v in group[k]["box"])
                ak = max(1.0, _bbox_area(bk))
                inter = _bbox_intersection(bi, bk)
                if inter / min(ai, ak) >= 0.50:
                    is_dup = True
                    break
            if not is_dup:
                final_idx.append(idx)

        for idx in final_idx:
            kept_lines.append(group[idx])

    return non_lines + kept_lines


class NDLOCREngine:
    """Lazy-loaded resident ONNX engine for NDLOCR-Lite ver.2."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._loaded = False
        self._detector = None
        self._rec30 = None
        self._rec50 = None
        self._rec100 = None
        self._tbl_rec = None
        self._tbl_path: Optional[Path] = None
        self._charlist: list[str] = []
        self._classeslist: list[str] = []
        self._line_class_indices: set[int] = {1, 2, 3, 4, 5, 16}

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        with self._lock:
            if self._loaded:
                return
            import model_download as md
            import ocr as ndl_ocr
            from deim import DEIM
            from parseq import PARSEQ

            base_dir = Path(ndl_ocr.__file__).resolve().parent
            bundled = base_dir / "model"

            det_path = md.get_model_path(*md.MODELS["det_weights"], bundled)
            r30_path = md.get_model_path(*md.MODELS["rec_weights30"], bundled)
            r50_path = md.get_model_path(*md.MODELS["rec_weights50"], bundled)
            r100_path = md.get_model_path(*md.MODELS["rec_weights"], bundled)
            tbl_fname, tbl_sha = md.TABLE_MODEL
            self._tbl_path = md.get_model_path(tbl_fname, tbl_sha, bundled)

            config_dir = base_dir / "config"
            if not (config_dir / "ndl.yaml").is_file():
                meipass = getattr(sys, "_MEIPASS", None)
                if meipass and (Path(meipass) / "config" / "ndl.yaml").is_file():
                    config_dir = Path(meipass) / "config"
            det_classes = str(config_dir / "ndl.yaml")
            rec_classes = str(config_dir / "NDLmoji.yaml")
            with open(rec_classes, encoding="utf-8") as f:
                self._charlist = list(safe_load(f)["model"]["charset_train"])

            self._detector = DEIM(
                model_path=str(det_path),
                class_mapping_path=det_classes,
                score_threshold=0.2,
                conf_threshold=0.25,
                iou_threshold=0.2,
                overlap_threshold=0.9,
                device="cpu",
            )
            self._classeslist = list(self._detector.classes.values())
            self._rec30 = PARSEQ(model_path=str(r30_path), charlist=self._charlist, device="cpu")
            self._rec50 = PARSEQ(model_path=str(r50_path), charlist=self._charlist, device="cpu")
            self._rec100 = PARSEQ(model_path=str(r100_path), charlist=self._charlist, device="cpu")
            # Tune PARSeq ONNX Runtime CPU sessions (intra=2 is ~1.65x faster than default intra=1 on M1)
            try:
                import onnxruntime as ort

                for rec_obj, mpath in (
                    (self._rec30, r30_path),
                    (self._rec50, r50_path),
                    (self._rec100, r100_path),
                ):
                    opts = ort.SessionOptions()
                    opts.intra_op_num_threads = 2
                    opts.inter_op_num_threads = 1
                    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                    sess = ort.InferenceSession(str(mpath), sess_options=opts, providers=["CPUExecutionProvider"])
                    rec_obj.session = sess
                    rec_obj.input_names = [i.name for i in sess.get_inputs()]
                    rec_obj.output_names = [o.name for o in sess.get_outputs()]
            except Exception:
                pass
            self._loaded = True

    def _ensure_table_recognizer(self):
        self._ensure_loaded()
        if self._tbl_rec is None:
            import tablecenternet as tcn

            assert self._tbl_path is not None
            self._tbl_rec = tcn.TableCenterNetRecognizer(Path(self._tbl_path), device="cpu")
        return self._tbl_rec

    def unload(self) -> None:
        """Release all ONNX sessions and trigger GC to free memory on 8GB M1 Macs."""
        with self._lock:
            self._detector = None
            self._rec30 = None
            self._rec50 = None
            self._rec100 = None
            self._tbl_rec = None
            self._loaded = False
        gc.collect()

    @staticmethod
    def read_crop_with_probs(rec: Any, crop_rgb: np.ndarray) -> tuple[str, list[float]]:
        """Run PARSeq ONNX session on one RGB line crop and return (text, per_char_probs)."""
        if crop_rgb is None or crop_rgb.size == 0 or crop_rgb.shape[0] < 2 or crop_rgb.shape[1] < 2:
            return "", []
        inp = rec.preprocess(crop_rgb)
        logits = rec.session.run(rec.output_names, {rec.input_names[0]: inp})[0][0]
        probs = _softmax_rows(logits)
        indices = np.argmax(probs, axis=1)
        stop = np.where(indices == 0)[0]
        end = int(stop[0]) if stop.size > 0 else len(indices)
        chars: list[str] = []
        cprobs: list[float] = []
        charlist = rec.charlist
        for t in range(end):
            ci = int(indices[t]) - 1
            if 0 <= ci < len(charlist):
                chars.append(charlist[ci])
                cprobs.append(float(probs[t, indices[t]]))
        return _clean_punct_spaces_with_probs(chars, cprobs)

    def read_crop_rec100(self, crop_rgb: np.ndarray) -> tuple[str, list[float]]:
        """Read a single RGB line crop directly with the highest-capacity PARSeq-100 model."""
        self._ensure_loaded()
        return self.read_crop_with_probs(self._rec100, crop_rgb)

    def read_crops_rec100_parallel(
        self, crops_rgb: Sequence[np.ndarray], *, max_workers: int = 3
    ) -> list[tuple[str, list[float]]]:
        """Read multiple RGB line crops concurrently with PARSeq-100."""
        self._ensure_loaded()
        n = len(crops_rgb)
        if n == 0:
            return []
        if n <= 1:
            return [self.read_crop_with_probs(self._rec100, crops_rgb[0])]
        with ThreadPoolExecutor(max_workers=max(1, min(max_workers, n))) as ex:
            return list(ex.map(lambda c: self.read_crop_with_probs(self._rec100, c), crops_rgb))

    def read_crops_cascade(
        self,
        crops_rgb: Sequence[np.ndarray],
        *,
        pred_char_counts: Optional[Sequence[float]] = None,
        max_workers: int = 3,
        upgrade_thresh: float = 0.88,
        force_rec100_indices: Optional[set[int]] = None,
    ) -> list[tuple[str, list[float], str]]:
        """Run parallel cascade following NDLOCR-Lite v2's trained routing (pred_char_cnt):
          - < 30 chars -> PARSeq-30 (499 epochs; strongest on vertical books & 縦中横!)
          - < 50 chars -> PARSeq-50 (278 epochs)
          - else       -> PARSeq-100 (153 epochs)
        Low-confidence lines upgrade automatically to PARSeq-100 (or keep rec30 when rec30
        read a short vertical/tcy line more cleanly than rec100).

        Returns list of (text, char_probs, model_tag) where model_tag in {'r30','r50','r100'}.
        """
        self._ensure_loaded()
        n = len(crops_rgb)
        if n == 0:
            return []

        force_set = force_rec100_indices or set()

        def _pick_initial(idx: int, crop: np.ndarray) -> tuple[Any, str]:
            if idx in force_set:
                return self._rec100, "r100"
            if pred_char_counts is not None and idx < len(pred_char_counts):
                pcc = float(pred_char_counts[idx])
                if pcc < 28.0:
                    return self._rec30, "r30"
                if pcc < 48.0:
                    return self._rec50, "r50"
                return self._rec100, "r100"
            h, w = crop.shape[:2] if crop is not None and crop.size > 0 else (1, 1)
            aspect = max(h, w) / max(1.0, float(min(h, w)))
            # Keep short/medium lines on rec30 (499 epochs, best 縦中横 accuracy)
            if aspect < 21.5:
                return self._rec30, "r30"
            if aspect < 28.0:
                return self._rec50, "r50"
            return self._rec100, "r100"

        def _run_one(idx: int) -> tuple[str, list[float], str]:
            crop = crops_rgb[idx]
            rec, tag = _pick_initial(idx, crop)
            txt, probs = self.read_crop_with_probs(rec, crop)
            if tag != "r100":
                min_p = min(probs) if probs else 0.0
                # Upgrade only when genuinely uncertain or near model capacity limit
                cap = 26 if tag == "r30" else 44
                if (min_p < upgrade_thresh and len(txt) > 18) or len(txt) >= cap:
                    txt100, probs100 = self.read_crop_with_probs(self._rec100, crop)
                    if txt100:
                        min_p100 = min(probs100) if probs100 else 0.0
                        # For short lines (<= 24 chars), keep rec30/50 if rec100 is less confident
                        if len(txt) <= 24 and min_p100 < min_p and len(txt) < cap:
                            return txt, probs, tag
                        return txt100, probs100, "r100"
            return txt, probs, tag

        if n <= 2:
            return [_run_one(i) for i in range(n)]
        with ThreadPoolExecutor(max_workers=max(1, min(max_workers, n))) as ex:
            return list(ex.map(_run_one, range(n)))

    def detect_layout(self, img_rgb: np.ndarray, *, input_name: str = "page.png") -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
        """Run DEIMv2 layout detection + deduplication + XY-Cut reading order.

        Returns (page_xml, ordered_line_entries, table_regions).
        """
        self._ensure_loaded()
        from ndl_parser import convert_to_xml_string3
        from reading_order.xy_cut.eval import eval_xml
        import tablecenternet as tcn

        img_h, img_w = img_rgb.shape[:2]
        raw_dets = self._detector.detect(img_rgb)
        detections = deduplicate_deim_line_dets(raw_dets, self._line_class_indices)

        resultobj = [{0: []}, {i: [] for i in range(17)}]
        for det in detections:
            xmin, ymin, xmax, ymax = det["box"]
            conf = det["confidence"]
            ci = int(det["class_index"])
            if ci == 0:
                resultobj[0][0].append([xmin, ymin, xmax, ymax])
            if ci in resultobj[1]:
                resultobj[1][ci].append([
                    xmin,
                    ymin,
                    xmax,
                    ymax,
                    conf,
                    det.get("pred_char_count", 100.0),
                    det.get("pred_markdown_style", 0.0),
                ])

        xmlstr = convert_to_xml_string3(img_w, img_h, input_name, self._classeslist, resultobj)
        xmlstr = "<OCRDATASET>" + xmlstr.replace("&", "&amp;") + "</OCRDATASET>"
        root = ET.fromstring(xmlstr)
        eval_xml(root, logger=None)

        # Assign block_id per XML TEXTBLOCK parent for Markdown paragraph separation
        block_id_map: dict[int, int] = {}
        next_bid = 0
        page_elem = root.find("PAGE")
        if page_elem is not None:
            for child in page_elem:
                if child.tag in ("TEXTBLOCK", "BLOCK"):
                    for ln in child.findall(".//LINE"):
                        block_id_map[id(ln)] = next_bid
                    next_bid += 1

        line_elems = list(root.findall(".//LINE"))
        line_entries: list[dict[str, Any]] = []
        for idx, le in enumerate(line_elems):
            x = int(float(le.get("X", "0")))
            y = int(float(le.get("Y", "0")))
            lw = max(1, int(float(le.get("WIDTH", "1"))))
            lh = max(1, int(float(le.get("HEIGHT", "1"))))
            try:
                conf = float(le.get("CONF", "0.0"))
            except ValueError:
                conf = 0.0
            try:
                order = int(float(le.get("ORDER", str(idx))))
            except ValueError:
                order = idx
            try:
                pred_char_cnt = float(le.get("PRED_CHAR_CNT", "100.0"))
            except ValueError:
                pred_char_cnt = 100.0
            type_str = le.get("TYPE", "")
            x0 = max(0, min(img_w - 1, x))
            y0 = max(0, min(img_h - 1, y))
            x1 = max(x0 + 1, min(img_w, x + lw))
            y1 = max(y0 + 1, min(img_h, y + lh))
            line_entries.append({
                "idx": idx,
                "order": order,
                "bbox": (float(x0), float(y0), float(x1), float(y1)),
                "conf": conf,
                "pred_char_cnt": pred_char_cnt,
                "is_vertical": bool(lh > lw * 1.15),
                "type": type_str,
                "block_id": block_id_map.get(id(le), -1),
            })

        # Sort by XY-Cut reading order when available
        line_entries.sort(key=lambda e: (e["order"], e["idx"]))
        page_xml = ET.tostring(page_elem, encoding="unicode") if page_elem is not None else ""
        table_regions = tcn.extract_table_regions(page_xml) if page_xml else []
        return page_xml, line_entries, table_regions

    def extract_tables(
        self,
        img_rgb: np.ndarray,
        page_xml: str,
        lines: Sequence[OcrLineItem],
    ) -> list[OcrTableItem]:
        """Run TableCenterNet on DEIM-detected table blocks using the supplied (fused) line texts."""
        import tablecenternet as tcn

        regions = tcn.extract_table_regions(page_xml)
        if not regions:
            return []

        tbl_rec = self._ensure_table_recognizer()
        json_lines = []
        for idx, ln in enumerate(lines):
            x0, y0, x1, y1 = ln.bbox
            json_lines.append({
                "boundingBox": [[x0, y0], [x0, y1], [x1, y0], [x1, y1]],
                "id": idx,
                "isVertical": "true" if ln.is_vertical else "false",
                "text": ln.text,
                "isTextline": "true",
                "confidence": float(ln.confidence),
                "class_index": 1,
            })
        page_res = {
            "page_xml": page_xml,
            "json_lines": json_lines,
            "text": "\n".join(ln.text for ln in lines),
            "img_width": img_rgb.shape[1],
            "img_height": img_rgb.shape[0],
        }
        _, raw_tables = tcn.infer_tables_from_page(img_rgb, page_res, tbl_rec)

        out: list[OcrTableItem] = []
        for tb, reg in zip(raw_tables, regions):
            html_str = str(tb.get("html") or "")
            if "table-error" in html_str:
                continue
            md_str, nrows, ncols = html_table_to_markdown(html_str)
            if not md_str:
                continue
            bx = reg["bbox"]
            out.append(
                OcrTableItem(
                    bbox=(float(bx[0]), float(bx[1]), float(bx[2]), float(bx[3])),
                    markdown=md_str,
                    html=html_str,
                    rows=nrows,
                    cols=ncols,
                )
            )
        return out

    def recognize_page_detailed(
        self,
        img: np.ndarray,
        *,
        writing_mode: str = "horizontal",
        enable_tables: bool = True,
        normalize_variants: bool = False,
    ) -> tuple[OcrPageResult, list[list[float]], str]:
        """Run full NDLOCR-Lite ver.2 pipeline returning (OcrPageResult, per_line_char_probs, page_xml)."""
        img_rgb = _to_rgb(img)
        img_h, img_w = img_rgb.shape[:2]
        page_xml, line_entries, table_regions = self.detect_layout(img_rgb)

        crops: list[np.ndarray] = []
        pred_counts: list[float] = []
        for e in line_entries:
            x0, y0, x1, y1 = [int(round(v)) for v in e["bbox"]]
            crops.append(img_rgb[y0:y1, x0:x1])
            pred_counts.append(float(e.get("pred_char_cnt", 100.0)))

        rec_results = self.read_crops_cascade(
            crops,
            pred_char_counts=pred_counts,
            max_workers=4,
            upgrade_thresh=0.88,
        )

        ocr_lines: list[OcrLineItem] = []
        per_line_probs: list[list[float]] = []
        for e, (txt, probs, _tag) in zip(line_entries, rec_results):
            clean = txt.strip()
            if not clean:
                continue
            if normalize_variants:
                clean = normalize_variant_kanji(clean)
            mean_p = float(np.mean(probs)) if probs else float(e["conf"])
            ocr_lines.append(
                OcrLineItem(
                    text=clean,
                    bbox=e["bbox"],
                    confidence=mean_p,
                    is_vertical=bool(e["is_vertical"]),
                    block_id=int(e["block_id"]),
                )
            )
            per_line_probs.append(probs)

        tables: list[OcrTableItem] = []
        if enable_tables and table_regions and ocr_lines:
            try:
                tables = self.extract_tables(img_rgb, page_xml, ocr_lines)
            except Exception as exc:
                print(f"[NDLOCR] TableCenterNet skipped: {exc}", flush=True)

        mean_conf = float(np.mean([ln.confidence for ln in ocr_lines])) if ocr_lines else 1.0
        headings = detect_headings(ocr_lines, writing_mode)
        full_text = "\n".join(ln.text for ln in ocr_lines)
        return (
            OcrPageResult(
                page_w=img_w,
                page_h=img_h,
                lines=ocr_lines,
                headings=headings,
                mean_confidence=mean_conf,
                full_text=full_text,
                tables=tables,
                engine_used="ndlocr",
                normalize_variants=normalize_variants,
            ),
            per_line_probs,
            page_xml,
        )


def get_ndlocr_engine() -> NDLOCREngine:
    global _SINGLETON
    if _SINGLETON is None:
        with _ENGINE_LOCK:
            if _SINGLETON is None:
                _SINGLETON = NDLOCREngine()
    return _SINGLETON


def release_ndlocr_engine() -> None:
    """Unload cached NDLOCR-Lite ONNX sessions and free memory."""
    global _SINGLETON
    with _ENGINE_LOCK:
        if _SINGLETON is not None:
            _SINGLETON.unload()
            _SINGLETON = None
    gc.collect()


def recognize_page_ndlocr(
    img: np.ndarray,
    *,
    writing_mode: str = "horizontal",
    enable_tables: bool = True,
    normalize_variants: bool = False,
) -> OcrPageResult:
    """Convenience entrypoint running standalone NDLOCR-Lite ver.2 OCR."""
    eng = get_ndlocr_engine()
    result, _probs, _xml = eng.recognize_page_detailed(
        img,
        writing_mode=writing_mode,
        enable_tables=enable_tables,
        normalize_variants=normalize_variants,
    )
    return result
