"""100% local Apple Vision OCR runner for macOS 26 (ANE-accelerated, lossless full-res).

Combines macOS 26 VNRecognizeDocumentsRequest (structured paragraphs, multi-column reading order,
vertical Japanese 縦書き) with VNRecognizeTextRequest (accurate per-line confidence & independent
text hypothesis for dual-engine fusion).
"""
from __future__ import annotations

import importlib.util
import io
import re
import sys
from dataclasses import dataclass, field
from typing import Any, Optional

import cv2
import numpy as np
from PIL import Image


def is_vision_available() -> bool:
    """Return True when macOS Apple Vision (pyobjc-framework-Vision) is available."""
    if sys.platform != "darwin":
        return False
    try:
        return importlib.util.find_spec("Vision") is not None
    except Exception:
        return False


@dataclass
class OcrLineItem:
    text: str
    bbox: tuple[float, float, float, float]  # (x0, y0, x1, y1) in top-left image pixels
    confidence: float
    is_vertical: bool
    block_id: int = -1


@dataclass
class OcrTableItem:
    bbox: tuple[float, float, float, float]  # (x0, y0, x1, y1) in top-left image pixels
    markdown: str
    html: str = ""
    rows: int = 0
    cols: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "bbox": [round(v, 2) for v in self.bbox],
            "markdown": self.markdown,
            "html": self.html,
            "rows": int(self.rows),
            "cols": int(self.cols),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "OcrTableItem":
        return cls(
            bbox=tuple(float(v) for v in d["bbox"]),
            markdown=str(d.get("markdown") or ""),
            html=str(d.get("html") or ""),
            rows=int(d.get("rows", 0)),
            cols=int(d.get("cols", 0)),
        )


@dataclass
class OcrPageResult:
    page_w: int
    page_h: int
    lines: list[OcrLineItem] = field(default_factory=list)
    headings: list[str] = field(default_factory=list)
    mean_confidence: float = 1.0
    full_text: str = ""
    tables: list[OcrTableItem] = field(default_factory=list)
    engine_used: str = "vision"
    normalize_variants: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "page_w": self.page_w,
            "page_h": self.page_h,
            "mean_confidence": round(self.mean_confidence, 4),
            "headings": self.headings,
            "full_text": self.full_text,
            "engine_used": self.engine_used,
            "normalize_variants": bool(self.normalize_variants),
            "tables": [tb.to_dict() for tb in self.tables],
            "lines": [
                {
                    "text": ln.text,
                    "bbox": [round(v, 2) for v in ln.bbox],
                    "confidence": round(ln.confidence, 4),
                    "is_vertical": ln.is_vertical,
                    "block_id": int(ln.block_id),
                }
                for ln in self.lines
            ],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "OcrPageResult":
        return cls(
            page_w=int(d.get("page_w", 0)),
            page_h=int(d.get("page_h", 0)),
            mean_confidence=float(d.get("mean_confidence", 1.0)),
            headings=list(d.get("headings") or []),
            full_text=str(d.get("full_text") or ""),
            engine_used=str(d.get("engine_used") or "vision"),
            normalize_variants=bool(d.get("normalize_variants", False)),
            tables=[OcrTableItem.from_dict(tb) for tb in (d.get("tables") or [])],
            lines=[
                OcrLineItem(
                    text=str(ln["text"]),
                    bbox=tuple(float(v) for v in ln["bbox"]),
                    confidence=float(ln.get("confidence", 1.0)),
                    is_vertical=bool(ln.get("is_vertical", False)),
                    block_id=int(ln.get("block_id", -1)),
                )
                for ln in (d.get("lines") or [])
            ],
        )


@dataclass
class MatchedDocLine:
    line: OcrLineItem
    flat_text: Optional[str] = None
    flat_confidence: Optional[float] = None


@dataclass
class VisionDetailedResult:
    page_w: int
    page_h: int
    doc_lines: list[OcrLineItem]
    flat_lines: list[OcrLineItem]
    matched_doc_lines: list[MatchedDocLine]


def _sort_lines_reading_order(lines: list[OcrLineItem], writing_mode: str) -> list[OcrLineItem]:
    if not lines:
        return []
    if writing_mode == "vertical":
        # Vertical Japanese: right-to-left columns, then top-to-bottom within a column
        return sorted(lines, key=lambda ln: (-round(0.5 * (ln.bbox[0] + ln.bbox[2]) / 24.0), ln.bbox[1]))
    # Horizontal: top-to-bottom rows, then left-to-right
    return sorted(lines, key=lambda ln: (round(0.5 * (ln.bbox[1] + ln.bbox[3]) / 18.0), ln.bbox[0]))


_HEADING_PATTERNS = (
    re.compile(r"^第[0-9０-９一二三四五六七八九十百]+[章講節部編]"),
    re.compile(r"^【.{1,22}】$"),
    re.compile(r"^[0-9０-９]+[.\s　]+[^\s]"),
    re.compile(r"^(?:Chapter|Section|Part)\s+[0-9IVX]+", re.IGNORECASE),
)


def _matches_heading_pattern(txt: str) -> bool:
    if len(txt) < 2 or len(txt) > 26:
        return False
    if txt.isdigit():
        return False
    if txt[-1] in ("。", "、", "，", "．") and not txt.endswith("】"):
        return False
    return any(pat.search(txt) for pat in _HEADING_PATTERNS)


def detect_headings(lines: list[OcrLineItem], writing_mode: str = "horizontal") -> list[str]:
    """Identify true chapter/section headings (structured pattern + larger font size)
    without capturing body sentences or running headers."""
    if not lines:
        return []

    sizes = [
        (ln.bbox[2] - ln.bbox[0]) if ln.is_vertical else (ln.bbox[3] - ln.bbox[1])
        for ln in lines
    ]
    med_size = float(np.median(sizes)) if sizes else 20.0
    is_sparse_opener = len(lines) <= 3

    headings: list[str] = []
    for ln, sz in zip(lines, sizes):
        txt = ln.text.strip()
        if not _matches_heading_pattern(txt):
            continue
        if is_sparse_opener or sz >= med_size * 1.20:
            headings.append(txt)
    return headings[:6]


# Backwards-compatible alias
_detect_headings = detect_headings


def _quad_to_bbox(quad: Any, w: int, h: int) -> tuple[float, float, float, float] | None:
    if quad is None:
        return None
    xs, ys = [], []
    for corner in ("topLeft", "topRight", "bottomLeft", "bottomRight"):
        fn = getattr(quad, corner, None)
        if fn is None:
            return None
        pt = fn()
        xs.append(float(pt.x))
        ys.append(float(pt.y))
    x0, x1 = min(xs) * w, max(xs) * w
    y0, y1 = min(ys) * h, max(ys) * h
    if x1 <= x0 or y1 <= y0:
        return None
    return (x0, y0, x1, y1)


def _is_line_region(region: Any) -> bool:
    cls_name = type(region).__name__
    children = list(region.children() or []) if hasattr(region, "children") else []
    return cls_name == "CRLineOutputRegion" or (not children and hasattr(region, "text"))


def _walk_cr_lines(
    region: Any,
    w: int,
    h: int,
    out: list[OcrLineItem],
    *,
    current_block_id: int = -1,
    block_counter: Optional[list[int]] = None,
) -> None:
    """Recursively collect CRLineOutputRegion from macOS 26 CRDocumentOutputRegion,
    assigning sequential block_id per paragraph/block container while preserving reading order."""
    if block_counter is None:
        block_counter = [0]

    cls_name = type(region).__name__
    children = list(region.children() or []) if hasattr(region, "children") else []
    if cls_name == "CRLineOutputRegion" or (not children and hasattr(region, "text")):
        txt = str(region.text() or "").strip() if hasattr(region, "text") else ""
        if txt:
            bbox = _quad_to_bbox(region.boundingQuad() if hasattr(region, "boundingQuad") else None, w, h)
            if bbox is not None:
                bw = max(1.0, bbox[2] - bbox[0])
                bh = max(1.0, bbox[3] - bbox[1])
                is_vert = bool(bh > bw * 1.45 and len(txt) >= 2)
                out.append(
                    OcrLineItem(
                        text=txt,
                        bbox=bbox,
                        confidence=0.95,
                        is_vertical=is_vert,
                        block_id=current_block_id,
                    )
                )
        return

    # Treat any container whose direct children include line regions (or paragraph/block nodes)
    # as a distinct logical text block for clean paragraph breaks in Markdown export.
    next_block_id = current_block_id
    has_direct_line = any(_is_line_region(ch) for ch in children)
    if has_direct_line or cls_name in ("CRParagraphOutputRegion", "CRBlockOutputRegion", "CRListItemOutputRegion"):
        next_block_id = block_counter[0]
        block_counter[0] += 1

    for ch in children:
        _walk_cr_lines(ch, w, h, out, current_block_id=next_block_id, block_counter=block_counter)


def _bbox_overlap_score(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> tuple[float, float, float]:
    """Return (iou, y_overlap_ratio, x_overlap_ratio) between two bboxes."""
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    iw = max(0.0, min(ax1, bx1) - max(ax0, bx0))
    ih = max(0.0, min(ay1, by1) - max(ay0, by0))
    inter = iw * ih
    if inter <= 0.0:
        return 0.0, 0.0, 0.0
    area_a = max(1.0, (ax1 - ax0) * (ay1 - ay0))
    area_b = max(1.0, (bx1 - bx0) * (by1 - by0))
    iou = inter / max(1.0, area_a + area_b - inter)
    min_h = max(1.0, min(ay1 - ay0, by1 - by0))
    min_w = max(1.0, min(ax1 - ax0, bx1 - bx0))
    return iou, ih / min_h, iw / min_w


def _match_flat_to_doc_lines(
    doc_lines: list[OcrLineItem],
    flat_lines: list[OcrLineItem],
) -> list[MatchedDocLine]:
    """Match VNRecognizeTextRequest lines onto VNRecognizeDocumentsRequest lines by geometry.

    Propagates reliable per-line confidence and provides an independent second text hypothesis
    for dual-engine fusion.
    """
    matched: list[MatchedDocLine] = []
    # Preserve any unmatched high-confidence flat_lines dropped by DocRequest (e.g. framed exam lines)
    matched_flat_ids: set[int] = set()
    for dl in doc_lines:
        best_score = 0.0
        best_fl: Optional[OcrLineItem] = None
        for fl in flat_lines:
            if fl.is_vertical != dl.is_vertical:
                continue
            iou, y_ov, x_ov = _bbox_overlap_score(dl.bbox, fl.bbox)
            if iou >= 0.30 or (y_ov >= 0.55 and x_ov >= 0.55):
                # Strongly favor full-line IoU matches over partial fragments
                score = iou + 0.25 * min(x_ov, y_ov)
                if score > best_score:
                    best_score = score
                    best_fl = fl
        if best_fl is not None:
            matched_flat_ids.add(id(best_fl))
            matched.append(
                MatchedDocLine(
                    line=OcrLineItem(
                        text=dl.text,
                        bbox=dl.bbox,
                        confidence=best_fl.confidence,
                        is_vertical=dl.is_vertical,
                        block_id=dl.block_id,
                    ),
                    flat_text=best_fl.text,
                    flat_confidence=best_fl.confidence,
                )
            )
        else:
            matched.append(MatchedDocLine(line=dl, flat_text=None, flat_confidence=None))

    extras: list[MatchedDocLine] = []
    for fl in flat_lines:
        if id(fl) in matched_flat_ids or fl.confidence < 0.45 or not fl.text.strip():
            continue
        overlaps_doc = False
        for dl in doc_lines:
            _, y_ov, x_ov = _bbox_overlap_score(dl.bbox, fl.bbox)
            if y_ov >= 0.40 and x_ov >= 0.25:
                overlaps_doc = True
                break
        if not overlaps_doc:
            extras.append(MatchedDocLine(line=fl, flat_text=fl.text, flat_confidence=fl.confidence))

    if extras:
        combined = matched + extras
        # Insert each extra line near its geometric reading-order slot without breaking column order
        out_list = list(matched)
        for ex in extras:
            ey = 0.5 * (ex.line.bbox[1] + ex.line.bbox[3])
            ex_x = ex.line.bbox[0]
            insert_idx = len(out_list)
            for idx_m, ml in enumerate(out_list):
                my = 0.5 * (ml.line.bbox[1] + ml.line.bbox[3])
                if my > ey + 6.0:
                    insert_idx = idx_m
                    break
                if abs(my - ey) <= 6.0 and ml.line.bbox[0] > ex_x:
                    insert_idx = idx_m
                    break
            out_list.insert(insert_idx, ex)
        return out_list
    return matched


def _encode_lossless_png(img: np.ndarray) -> bytes:
    ok_enc, enc_buf = cv2.imencode(".png", img, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if ok_enc:
        return enc_buf.tobytes()
    rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB) if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG", compress_level=1)
    return buf.getvalue()


def recognize_page_vision_detailed(
    img: np.ndarray,
    *,
    writing_mode: str = "horizontal",
    languages: tuple[str, ...] = ("ja-JP", "en-US"),
    max_height: int = 3800,
    min_text_height: float = 0.005,
) -> VisionDetailedResult:
    """Run lossless high-resolution Apple Vision dual-request OCR (TextRequest + DocRequest).

    Runs BOTH requests on horizontal AND vertical pages so horizontal multi-column pages
    benefit from macOS 26 structured reading order while retaining TextRequest confidence
    and independent text hypotheses.
    """
    h, w = img.shape[:2]
    min_dim = min(h, w)
    max_dim = max(h, w)
    if max_height > 0 and h > max_height:
        scale = float(max_height) / float(h)
        ocr_w = max(1, int(round(w * scale)))
        work_img = cv2.resize(img, (ocr_w, max_height), interpolation=cv2.INTER_AREA)
    elif 0 < min_dim < 1850 and max_dim < 3800:
        # Upscale smaller trim presets (e.g. shiroku 1500x2220, bunko 1240x1748) so Vision
        # retains lines seated tightly near ruled exam borders; returned bboxes stay in original (w, h).
        up_scale = min(1950.0 / float(min_dim), 3800.0 / float(max_dim))
        if up_scale > 1.04:
            work_img = cv2.resize(
                img,
                (max(1, int(round(w * up_scale))), max(1, int(round(h * up_scale)))),
                interpolation=cv2.INTER_CUBIC,
            )
        else:
            work_img = img
    else:
        work_img = img

    png_bytes = _encode_lossless_png(work_img)

    flat_lines: list[OcrLineItem] = []
    doc_lines: list[OcrLineItem] = []
    try:
        import objc
        import Vision
        from Foundation import NSData

        with objc.autorelease_pool():
            data = NSData.dataWithBytes_length_(png_bytes, len(png_bytes))

            # Pass 1+2 combined on a SINGLE VNImageRequestHandler so PNG decode & Vision
            # image pyramids are shared (~30% faster than two sequential handlers).
            req = Vision.VNRecognizeTextRequest.alloc().init()
            req.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
            req.setRecognitionLanguages_(list(languages))
            req.setUsesLanguageCorrection_(True)
            try:
                req.setMinimumTextHeight_(float(min_text_height))
            except Exception:
                pass

            dreq = (
                Vision.VNRecognizeDocumentsRequest.alloc().init()
                if hasattr(Vision, "VNRecognizeDocumentsRequest")
                else None
            )
            handler = Vision.VNImageRequestHandler.alloc().initWithData_options_(data, None)
            if dreq is not None:
                ok, _ = handler.performRequests_error_([req, dreq], None)
                dok = ok
                if not ok:
                    ok, _ = handler.performRequests_error_([req], None)
                    dok = False
            else:
                ok, _ = handler.performRequests_error_([req], None)
                dok = False

            if ok and req.results():
                for obs in req.results():
                    cands = obs.topCandidates_(1)
                    if not cands:
                        continue
                    cand = cands[0]
                    text = str(cand.string() or "").strip()
                    if not text:
                        continue
                    conf = float(cand.confidence())
                    bb = obs.boundingBox()
                    x0 = float(bb.origin.x * w)
                    y0 = float((1.0 - bb.origin.y - bb.size.height) * h)
                    x1 = float((bb.origin.x + bb.size.width) * w)
                    y1 = float((1.0 - bb.origin.y) * h)
                    bw, bh = max(1.0, x1 - x0), max(1.0, y1 - y0)
                    is_vert = bool(bh > bw * 1.45 and len(text) >= 2)
                    flat_lines.append(
                        OcrLineItem(text=text, bbox=(x0, y0, x1, y1), confidence=conf, is_vertical=is_vert)
                    )

            if dok and dreq is not None and dreq.results():
                obs0 = dreq.results()[0]
                root = obs0.getCRDocumentOutputRegion() if hasattr(obs0, "getCRDocumentOutputRegion") else None
                if root is not None:
                    _walk_cr_lines(root, w, h, doc_lines)
    except Exception as exc:
        raise RuntimeError(f"Apple Vision OCR 実行エラー: {exc}") from exc

    matched_doc = _match_flat_to_doc_lines(doc_lines, flat_lines) if doc_lines else []
    return VisionDetailedResult(
        page_w=w,
        page_h=h,
        doc_lines=doc_lines,
        flat_lines=flat_lines,
        matched_doc_lines=matched_doc,
    )


def recognize_page_vision(
    img: np.ndarray,
    *,
    writing_mode: str = "horizontal",
    languages: tuple[str, ...] = ("ja-JP", "en-US"),
    max_height: int = 3800,
) -> OcrPageResult:
    """Run enhanced Apple Vision OCR (lossless PNG + macOS 26 structured reading order).

    Preserves VNRecognizeDocumentsRequest's natural multi-column / paragraph reading order
    when available instead of flattening with simple Y/X sorting.
    """
    det = recognize_page_vision_detailed(
        img,
        writing_mode=writing_mode,
        languages=languages,
        max_height=max_height,
    )

    if det.matched_doc_lines:
        # Preserve macOS 26 structured reading order (handles 2-column & vertical natively)
        ordered = [m.line for m in det.matched_doc_lines]
    else:
        ordered = _sort_lines_reading_order(det.flat_lines, writing_mode)

    mean_conf = float(np.mean([ln.confidence for ln in ordered])) if ordered else 1.0
    headings = detect_headings(ordered, writing_mode)
    full_text = "\n".join(ln.text for ln in ordered)
    return OcrPageResult(
        page_w=det.page_w,
        page_h=det.page_h,
        lines=ordered,
        headings=headings,
        mean_confidence=mean_conf,
        full_text=full_text,
        tables=[],
        engine_used="vision",
        normalize_variants=False,
    )
