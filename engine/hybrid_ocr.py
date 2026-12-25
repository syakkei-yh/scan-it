"""Highest-accuracy Dual-Engine Japanese OCR Fusion (Apple Vision + NDLOCR-Lite ver.2 + TableCenterNet).

Modes:
  - "best"   (default): Accuracy-first ensemble.
      * Horizontal: Lossless full-res Apple Vision DocRequest (perfect 2-col reading order & English)
        + TextRequest (independent hypothesis & confidence) + NDLOCR-Lite v2 PARSeq per-character
        probability fusion (3-way majority vote + high-confidence kanji/drop recovery with strict
        CJK/ASCII script guards) + DEIM/TableCenterNet structured Markdown tables.
      * Vertical: NDLOCR-Lite v2 primary (clean ruby exclusion, 縦中横, exact old kanji)
        + Apple Vision cross-check only on low-confidence PARSeq lines (never re-injects ruby).
  - "ndlocr": Standalone NDLOCR-Lite ver.2 (with DEIM overlap deduplication & TableCenterNet).
  - "vision": Enhanced standalone Apple Vision (lossless PNG + macOS 26 DocRequest for both modes).
"""
from __future__ import annotations

import difflib
from typing import Optional

import cv2
import numpy as np

from .ndlocr_engine import (
    get_ndlocr_engine,
    is_ndlocr_available,
    normalize_variant_kanji,
    recognize_page_ndlocr,
    release_ndlocr_engine,
)
from .vision_ocr import (
    OcrLineItem,
    OcrPageResult,
    OcrTableItem,
    detect_headings,
    is_vision_available,
    recognize_page_vision,
    recognize_page_vision_detailed,
)

__all__ = [
    "is_ndlocr_available",
    "is_vision_available",
    "recognize_page",
    "release_ocr_models",
]

_OPEN_BRACKETS = set("「『（［【〔〈《({[")
_CLOSE_BRACKETS = set("」』）］】〕〉》)}]")
_BRACKET_PAIRS = {
    "「": "」",
    "『": "』",
    "（": "）",
    "［": "］",
    "【": "】",
    "〔": "〕",
    "〈": "〉",
    "《": "》",
    "(": ")",
    "[": "]",
    "{": "}",
}
_PUNCT_EQ = {
    ("［", "["), ("[", "［"),
    ("］", "]"), ("]", "］"),
    ("（", "("), ("(", "（"),
    ("）", ")"), (")", "）"),
    ("、", ","), (",", "、"),
    ("。", "."), (".", "。"),
    ("：", ":"), (":", "："),
    ("；", ";"), (";", "；"),
    ("！", "!"), ("!", "！"),
    ("？", "?"), ("?", "？"),
}


def _to_rgb(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _is_cjk(ch: str) -> bool:
    if not ch:
        return False
    cp = ord(ch)
    return (
        0x3040 <= cp <= 0x30FF  # Hiragana / Katakana
        or 0x3400 <= cp <= 0x4DBF  # CJK Ext. A
        or 0x4E00 <= cp <= 0x9FFF  # CJK Unified Ideographs
        or 0xF900 <= cp <= 0xFAFF  # CJK Compatibility Ideographs
    )


def _is_kanji_or_kana(ch: str) -> bool:
    return _is_cjk(ch)


def _is_mostly_ascii(text: str) -> bool:
    non_ws = [c for c in text if not c.isspace()]
    if not non_ws:
        return False
    ascii_cnt = sum(1 for c in non_ws if ord(c) < 128)
    return (ascii_cnt / float(len(non_ws))) >= 0.60


def _is_trivial_punct_diff(a: str, b: str) -> bool:
    if a.strip() == b.strip():
        return True
    if len(a) == 1 and len(b) == 1 and (a, b) in _PUNCT_EQ:
        return True
    return False


def _has_mismatched_bracket_closing(full_text: str, pos: int, old_ch: str, new_ch: str) -> bool:
    """Detect e.g. '【令和4年試験問題」' where Vision closed '【' with '」' instead of '】'."""
    if old_ch not in _CLOSE_BRACKETS or new_ch not in _CLOSE_BRACKETS:
        return False
    # Look back for the nearest unclosed opening bracket
    stack: list[str] = []
    for ch in full_text[:pos]:
        if ch in _BRACKET_PAIRS:
            stack.append(_BRACKET_PAIRS[ch])
        elif ch in _CLOSE_BRACKETS and stack:
            if stack[-1] == ch:
                stack.pop()
    if not stack:
        return False
    expected_close = stack[-1]
    if old_ch == expected_close or (old_ch, expected_close) in _PUNCT_EQ:
        return False
    # Treat full/half width equivalents of expected close as matching
    if new_ch == expected_close or (new_ch, expected_close) in _PUNCT_EQ:
        return True
    return False


def _violates_cjk_ascii_guard(doc_text: str, i1: int, i2: int, old_s: str, new_s: str) -> bool:
    """Block replacing a CJK char surrounded by Japanese text with an isolated ASCII letter/digit
    (prevents errors like '心証'->'6証' or '平成'->'F成')."""
    if len(old_s) == 1 and len(new_s) == 1 and _is_kanji_or_kana(old_s) and new_s.isascii() and new_s.isalnum():
        prev_ch = doc_text[i1 - 1] if i1 > 0 else ""
        next_ch = doc_text[i2] if i2 < len(doc_text) else ""
        if _is_kanji_or_kana(prev_ch) or _is_kanji_or_kana(next_ch):
            return True
    return False


def _flat_agrees_with_span(
    doc_text: str,
    flat_text: Optional[str],
    i1: int,
    i2: int,
    new_s: str,
) -> bool:
    """Check whether Vision TextRequest (`flat_text`) agrees with substituting `doc_text[i1:i2] -> new_s`."""
    if not flat_text:
        return False
    sm = difflib.SequenceMatcher(None, doc_text, flat_text)
    for tag, a1, a2, b1, b2 in sm.get_opcodes():
        if tag == "equal":
            continue
        if a1 == i1 and a2 == i2:
            if flat_text[b1:b2] == new_s:
                return True
        # Also allow fuzzy match when the span is contained inside a slightly wider opcode window
        if a1 <= i1 and i2 <= a2 and (a2 - a1) <= 6:
            offset_l = i1 - a1
            offset_r = a2 - i2
            cand_slice = flat_text[b1 + offset_l : b2 - offset_r] if (b2 - b1) >= (offset_l + offset_r) else ""
            if cand_slice == new_s:
                return True
    return False


def _is_isolated_noise_char(doc_text: str, i1: int, i2: int, old_s: str) -> bool:
    if len(old_s) != 1:
        return False
    ch = old_s
    # Isolated middle-dot or punctuation artifacts inside Japanese words
    return ch in ("・", "·", "|", "`", "~", "^", "_") and i1 > 0 and i2 < len(doc_text)


def _fuse_line_3way(
    doc_text: str,
    flat_text: Optional[str],
    flat_conf: Optional[float],
    parseq_text: str,
    parseq_probs: list[float],
) -> tuple[str, int]:
    """Fuse Apple Vision DocRequest (`doc_text`), Vision TextRequest (`flat_text`),
    and PARSeq (`parseq_text` + `parseq_probs`) at character-span granularity.

    Returns (fused_text, num_corrections_applied).
    """
    if not doc_text:
        return doc_text, 0
    if not parseq_text or doc_text == parseq_text:
        return doc_text, 0
    # Protect English / ASCII lines where Apple Vision excels
    if _is_mostly_ascii(doc_text):
        return doc_text, 0

    sm = difflib.SequenceMatcher(None, doc_text, parseq_text)
    out: list[str] = []
    changes = 0

    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            out.append(doc_text[i1:i2])
            continue

        old_s = doc_text[i1:i2]
        new_s = parseq_text[j1:j2]
        span_probs = parseq_probs[j1:j2] if j2 > j1 else []
        min_p = min(span_probs) if span_probs else 0.0

        # Guard: skip trivial punctuation/quote width differences, UNLESS fixing a mismatched bracket closing
        if _is_trivial_punct_diff(old_s, new_s):
            if len(old_s) == 1 and len(new_s) == 1 and _has_mismatched_bracket_closing(doc_text, i1, old_s, new_s):
                out.append(new_s)
                changes += 1
            else:
                out.append(old_s)
            continue

        # Protect Japanese punctuation/curly quotes from being downgraded to ASCII punctuation/symbols
        if len(old_s) == 1 and len(new_s) == 1:
            if old_s in ("“", "”", "‘", "’") and new_s in ('"', "'"):
                out.append(old_s)
                continue
            if old_s in ("＝", "ー") and new_s in ("=", "-"):
                out.append(old_s)
                continue
            if old_s in ("！", "？", "。", "、", "：") and new_s in (";", ",", ".", ":", "!"):
                out.append(old_s)
                continue

        # Protect full-width Japanese opening/closing brackets from ASCII conversion
        if tag == "replace" and len(old_s) == 1 and len(new_s) == 1:
            if old_s in _OPEN_BRACKETS and ord(old_s) > 127 and new_s in _OPEN_BRACKETS and ord(new_s) < 128:
                out.append(old_s)
                continue
            if old_s in _CLOSE_BRACKETS and new_s in _CLOSE_BRACKETS:
                if _has_mismatched_bracket_closing(doc_text, i1, old_s, new_s) and min_p >= 0.70:
                    fw_map = {"]": "］", ")": "）", "}": "｝"}
                    out.append(fw_map.get(new_s, new_s) if ord(old_s) > 127 else new_s)
                    changes += 1
                else:
                    out.append(old_s)
                continue

        # Protect multi-char spans like 'II］' -> ']' or '3）' -> '3)' where closing bracket gets stripped/narrowed
        if (
            old_s
            and new_s
            and old_s[-1] in _CLOSE_BRACKETS
            and new_s[-1] in _CLOSE_BRACKETS
            and len(new_s) < len(old_s)
            and any(c in "IVXivxⅠⅡⅢⅣⅤⅥⅦⅧⅨⅩ" for c in old_s[:-1])
        ):
            out.append(old_s)
            continue
        if (
            len(old_s) >= 1
            and len(new_s) >= 1
            and old_s[-1] in _CLOSE_BRACKETS
            and ord(old_s[-1]) > 127
            and new_s[-1] in _CLOSE_BRACKETS
            and ord(new_s[-1]) < 128
            and (old_s[:-1] == new_s[:-1])
        ):
            out.append(old_s)
            continue
        if (
            len(old_s) >= 1
            and len(new_s) >= 1
            and old_s[0] in _OPEN_BRACKETS
            and ord(old_s[0]) > 127
            and new_s[0] in _OPEN_BRACKETS
            and ord(new_s[0]) < 128
            and (old_s[1:] == new_s[1:])
        ):
            out.append(old_s)
            continue

        # Protect Roman numerals inside brackets (e.g. ［類型II］) from PARSeq deletion/mangling
        if old_s and all(c in "IVXivxⅠⅡⅢⅣⅤⅥⅦⅧⅨⅩ" for c in old_s):
            if (i1 > 0 and doc_text[i1 - 1] in _OPEN_BRACKETS) or (i2 < len(doc_text) and doc_text[i2] in _CLOSE_BRACKETS):
                out.append(old_s)
                continue

        # Hard script guard: never corrupt CJK kanji/kana into isolated ASCII letter/digit
        if _violates_cjk_ascii_guard(doc_text, i1, i2, old_s, new_s):
            out.append(old_s)
            continue

        # Guard: ignore wild large-span divergence (likely crop misalignment)
        if len(old_s) > 4 or len(new_s) > 4:
            out.append(old_s)
            continue

        flat_agrees = _flat_agrees_with_span(doc_text, flat_text, i1, i2, new_s)

        # Rule 1: 2-of-3 majority vote (Vision TextReq + PARSeq both agree against Vision DocReq)
        if flat_agrees:
            out.append(new_s)
            changes += 1
            continue

        # Rule 2: High-confidence PARSeq override
        # When BOTH Vision DocReq and TextReq agree with high confidence (>= 0.90), demand
        # ultra-high PARSeq confidence (>= 0.97) to prevent spurious kanji flips (e.g. 大->人, 問->間).
        both_vision_agree_high = (
            flat_text is not None
            and doc_text[i1:i2] in flat_text
            and not _flat_agrees_with_span(doc_text, flat_text, i1, i2, new_s)
            and (flat_conf is not None and flat_conf >= 0.90)
        )
        replace_thresh = 0.97 if both_vision_agree_high else 0.88

        if tag == "replace":
            if min_p >= replace_thresh:
                out.append(new_s)
                changes += 1
            else:
                out.append(old_s)
        elif tag == "insert":
            # Recover characters dropped by Apple Vision (e.g. 'た', '令', '御', '欠', '犯', '「')
            if new_s.strip() == "":
                out.append(old_s)
            elif len(new_s) <= 3 and min_p >= 0.90:
                out.append(new_s)
                changes += 1
            else:
                out.append(old_s)
        elif tag == "delete":
            # Never drop Vision characters unless flat_text ALSO dropped them (genuine Vision DocReq artifact)
            if old_s == "・" and flat_text and "・" in flat_text:
                out.append(old_s)
            elif (flat_conf is not None and flat_conf < 0.55) and _is_isolated_noise_char(doc_text, i1, i2, old_s):
                changes += 1
            else:
                out.append(old_s)
        else:
            out.append(old_s)

    return "".join(out), changes


def _fuse_vertical_low_conf_line(
    ndl_text: str,
    ndl_probs: list[float],
    vis_text: str,
) -> str:
    """Conservatively patch only very low-confidence isolated errors in a vertical NDLOCR line
    using a matched Apple Vision column line. Never re-injects ruby or alters valid old kanji."""
    if not ndl_text or not vis_text or len(ndl_probs) != len(ndl_text):
        return ndl_text
    if min(ndl_probs) >= 0.82:
        return ndl_text
    # Skip if Vision length is much larger (likely ruby was merged into Vision's column)
    if len(vis_text) > len(ndl_text) + 2:
        return ndl_text

    sm = difflib.SequenceMatcher(None, ndl_text, vis_text)
    out: list[str] = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            out.append(ndl_text[i1:i2])
            continue
        if tag == "replace" and (i2 - i1) == 1 and (j2 - j1) == 1:
            p = ndl_probs[i1]
            old_ch = ndl_text[i1]
            new_ch = vis_text[j1]
            # Only patch if PARSeq itself is genuinely uncertain (< 0.72)
            # and not silently converting old kanji to modern shinjitai
            if p < 0.72 and normalize_variant_kanji(old_ch) != new_ch:
                out.append(new_ch)
            else:
                out.append(old_ch)
        else:
            out.append(ndl_text[i1:i2])
    return "".join(out)


def _crop_horizontal_line(rgb: np.ndarray, bbox: tuple[float, float, float, float]) -> np.ndarray:
    h, w = rgb.shape[:2]
    x0, y0, x1, y1 = bbox
    bh = max(4.0, y1 - y0)
    pad_y = max(3, int(round(bh * 0.14)))
    pad_x = max(4, int(round(bh * 0.16)))
    cx0 = max(0, int(x0) - pad_x)
    cy0 = max(0, int(y0) - pad_y)
    cx1 = min(w, int(x1) + pad_x)
    cy1 = min(h, int(y1) + pad_y)
    return rgb[cy0:cy1, cx0:cx1]


def _recognize_best_horizontal(
    img: np.ndarray,
    *,
    enable_tables: bool,
    normalize_variants: bool,
) -> OcrPageResult:
    vis = recognize_page_vision_detailed(img, writing_mode="horizontal")
    rgb = _to_rgb(img)
    eng = get_ndlocr_engine()

    # Use structured DocRequest lines (2-col reading order intact); fallback to sorted flat lines
    if vis.matched_doc_lines:
        base_entries = vis.matched_doc_lines
    else:
        from .vision_ocr import MatchedDocLine, _sort_lines_reading_order

        sorted_flat = _sort_lines_reading_order(vis.flat_lines, "horizontal")
        base_entries = [MatchedDocLine(line=ln, flat_text=ln.text, flat_confidence=ln.confidence) for ln in sorted_flat]

    # Step 1: Parallel PARSeq cascade across all Vision line crops
    crops = [_crop_horizontal_line(rgb, m.line.bbox) for m in base_entries]
    # Upgrade lines that are ASCII-free & non-empty via cascade
    cascade_res = eng.read_crops_cascade(crops, max_workers=4, upgrade_thresh=0.88)

    # Step 2: Re-read any disagreeing lines that used r30/r50 with the highest-capacity rec100
    upgrade_indices: list[int] = []
    for idx, (m, (p_txt, _probs, tag)) in enumerate(zip(base_entries, cascade_res)):
        if tag != "r100" and m.line.text.strip() != p_txt and not _is_mostly_ascii(m.line.text):
            upgrade_indices.append(idx)
    if upgrade_indices:
        for idx in upgrade_indices:
            p_txt100, probs100 = eng.read_crop_rec100(crops[idx])
            if p_txt100:
                cascade_res[idx] = (p_txt100, probs100, "r100")

    # Step 3: 3-way character-level fusion
    fused_lines: list[OcrLineItem] = []
    for m, (p_txt, p_probs, _tag) in zip(base_entries, cascade_res):
        fused_text, _n_chg = _fuse_line_3way(
            doc_text=m.line.text.strip(),
            flat_text=m.flat_text.strip() if m.flat_text else None,
            flat_conf=m.flat_confidence,
            parseq_text=p_txt,
            parseq_probs=p_probs,
        )
        if normalize_variants:
            fused_text = normalize_variant_kanji(fused_text)
        mean_p = float(np.mean(p_probs)) if p_probs else m.line.confidence
        fused_conf = max(m.line.confidence, mean_p) if p_probs else m.line.confidence
        fused_lines.append(
            OcrLineItem(
                text=fused_text,
                bbox=m.line.bbox,
                confidence=round(float(fused_conf), 4),
                is_vertical=m.line.is_vertical,
                block_id=m.line.block_id,
            )
        )

    # Step 4: Detect table regions via DEIMv2 and run TableCenterNet with FUSED high-accuracy text
    tables: list[OcrTableItem] = []
    if enable_tables and fused_lines:
        try:
            page_xml, _deim_lines, table_regions = eng.detect_layout(rgb)
            if table_regions:
                tables = eng.extract_tables(rgb, page_xml, fused_lines)
                if normalize_variants:
                    for tb in tables:
                        tb.markdown = normalize_variant_kanji(tb.markdown)
                        tb.html = normalize_variant_kanji(tb.html)
        except Exception as exc:
            print(f"[HybridOCR] Table extraction skipped: {exc}", flush=True)

    mean_conf = float(np.mean([ln.confidence for ln in fused_lines])) if fused_lines else 1.0
    headings = detect_headings(fused_lines, "horizontal")
    full_text = "\n".join(ln.text for ln in fused_lines)
    return OcrPageResult(
        page_w=vis.page_w,
        page_h=vis.page_h,
        lines=fused_lines,
        headings=headings,
        mean_confidence=mean_conf,
        full_text=full_text,
        tables=tables,
        engine_used="best",
        normalize_variants=normalize_variants,
    )


def _recognize_best_vertical(
    img: np.ndarray,
    *,
    enable_tables: bool,
    normalize_variants: bool,
) -> OcrPageResult:
    eng = get_ndlocr_engine()
    # Keep raw old kanji during Vision cross-check, then normalize at the very end if requested
    ndl_res, per_line_probs, _page_xml = eng.recognize_page_detailed(
        img,
        writing_mode="vertical",
        enable_tables=enable_tables,
        normalize_variants=False,
    )

    # Only call Apple Vision cross-check when available (macOS) and at least one PARSeq line has low confidence (< 0.82)
    needs_crosscheck = is_vision_available() and any((probs and min(probs) < 0.82) for probs in per_line_probs)
    lines = list(ndl_res.lines)
    if needs_crosscheck:
        try:
            vis = recognize_page_vision_detailed(img, writing_mode="vertical")
            vis_cols = vis.doc_lines or vis.flat_lines
            for i, (ln, probs) in enumerate(zip(lines, per_line_probs)):
                if not probs or min(probs) >= 0.82:
                    continue
                x0, y0, x1, y1 = ln.bbox
                # Find the Vision column with strongest horizontal overlap
                best_ov = 0.0
                best_vt = ""
                for vl in vis_cols:
                    if not vl.is_vertical:
                        continue
                    iw = max(0.0, min(x1, vl.bbox[2]) - max(x0, vl.bbox[0]))
                    ih = max(0.0, min(y1, vl.bbox[3]) - max(y0, vl.bbox[1]))
                    min_w = max(1.0, min(x1 - x0, vl.bbox[2] - vl.bbox[0]))
                    min_h = max(1.0, min(y1 - y0, vl.bbox[3] - vl.bbox[1]))
                    if iw / min_w >= 0.55 and ih / min_h >= 0.55:
                        ov = iw * ih
                        if ov > best_ov:
                            best_ov = ov
                            best_vt = vl.text
                if best_vt:
                    patched = _fuse_vertical_low_conf_line(ln.text, probs, best_vt)
                    if patched != ln.text:
                        lines[i] = OcrLineItem(
                            text=patched,
                            bbox=ln.bbox,
                            confidence=ln.confidence,
                            is_vertical=ln.is_vertical,
                            block_id=ln.block_id,
                        )
        except Exception as exc:
            print(f"[HybridOCR] Vertical Vision cross-check skipped: {exc}", flush=True)

    if normalize_variants:
        lines = [
            OcrLineItem(
                text=normalize_variant_kanji(ln.text),
                bbox=ln.bbox,
                confidence=ln.confidence,
                is_vertical=ln.is_vertical,
                block_id=ln.block_id,
            )
            for ln in lines
        ]
        for tb in ndl_res.tables:
            tb.markdown = normalize_variant_kanji(tb.markdown)
            tb.html = normalize_variant_kanji(tb.html)

    mean_conf = float(np.mean([ln.confidence for ln in lines])) if lines else 1.0
    headings = detect_headings(lines, "vertical")
    full_text = "\n".join(ln.text for ln in lines)
    return OcrPageResult(
        page_w=ndl_res.page_w,
        page_h=ndl_res.page_h,
        lines=lines,
        headings=headings,
        mean_confidence=mean_conf,
        full_text=full_text,
        tables=ndl_res.tables,
        engine_used="best",
        normalize_variants=normalize_variants,
    )


def recognize_page(
    img: np.ndarray,
    *,
    writing_mode: str = "horizontal",
    ocr_engine: str = "best",
    normalize_variants: bool = False,
    enable_tables: bool = True,
) -> OcrPageResult:
    """Unified OCR entrypoint for Scan It!.

    Args:
        img: Dewarped grayscale or BGR uint8 page image.
        writing_mode: "horizontal" | "vertical".
        ocr_engine: "best" (Vision + NDLOCR-Lite v2 ensemble) | "ndlocr" | "vision".
        normalize_variants: Convert old/variant kanji (異体字) to modern shinjitai.
        enable_tables: Detect & extract structured GFM Markdown tables via TableCenterNet.
    """
    engine_key = (ocr_engine or "best").strip().lower()
    if engine_key == "vision":
        if not is_vision_available():
            raise RuntimeError("Apple Vision OCR は macOS 専用です。NDLOCR-Lite ver.2 を使用してください。")
        res = recognize_page_vision(img, writing_mode=writing_mode)
        if normalize_variants:
            res.lines = [
                OcrLineItem(
                    text=normalize_variant_kanji(ln.text),
                    bbox=ln.bbox,
                    confidence=ln.confidence,
                    is_vertical=ln.is_vertical,
                    block_id=ln.block_id,
                )
                for ln in res.lines
            ]
            res.full_text = "\n".join(ln.text for ln in res.lines)
            res.headings = detect_headings(res.lines, writing_mode)
            res.normalize_variants = True
        return res

    if engine_key == "ndlocr" or (engine_key == "best" and not is_vision_available()):
        try:
            res = recognize_page_ndlocr(
                img,
                writing_mode=writing_mode,
                enable_tables=enable_tables,
                normalize_variants=normalize_variants,
            )
            if engine_key == "best" and not is_vision_available():
                res.engine_used = "best"
            return res
        except Exception as exc:
            if not is_vision_available():
                raise
            print(f"[HybridOCR] NDLOCR-Lite failed, falling back to Vision: {exc}", flush=True)
            res = recognize_page_vision(img, writing_mode=writing_mode)
            res.engine_used = "vision_fallback"
            res.normalize_variants = normalize_variants
            return res

    # Default: "best" dual-engine accuracy-first ensemble
    try:
        if writing_mode == "vertical":
            return _recognize_best_vertical(
                img,
                enable_tables=enable_tables,
                normalize_variants=normalize_variants,
            )
        return _recognize_best_horizontal(
            img,
            enable_tables=enable_tables,
            normalize_variants=normalize_variants,
        )
    except Exception as exc:
        print(f"[HybridOCR] Hybrid engine failed, falling back to Vision: {exc}", flush=True)
        res = recognize_page_vision(img, writing_mode=writing_mode)
        res.engine_used = "vision_fallback"
        res.normalize_variants = normalize_variants
        return res


def release_ocr_models() -> None:
    """Release heavy ONNX OCR sessions (NDLOCR-Lite / TableCenterNet) to keep M1 8GB RAM clean."""
    release_ndlocr_engine()
