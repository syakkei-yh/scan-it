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
import re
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


_LEGAL_PARTY_X_RE = re.compile(r"[✕×](?=(?:社|銀行|株式会社|有限会社|商事|工業|食品|病院|大学|法人))")


def _normalize_parseq_commas(doc_text: str, parseq_text: str) -> str:
    """Normalize Japanese-context ASCII commas from PARSeq to match doc_text's comma style
    so punctuation differences never merge with adjacent kanji edits (e.g. '。読' vs ',譲')."""
    if "," not in parseq_text:
        return parseq_text
    comma_style = "，" if doc_text.count("，") > doc_text.count("、") else "、"
    chars = list(parseq_text)
    n = len(chars)
    for i, ch in enumerate(chars):
        if ch != ",":
            continue
        prev_ch = chars[i - 1] if i > 0 else ""
        next_ch = chars[i + 1] if i + 1 < n else ""
        if _is_cjk(prev_ch) or _is_cjk(next_ch) or prev_ch in _CLOSE_BRACKETS or next_ch in _OPEN_BRACKETS:
            chars[i] = comma_style
    return "".join(chars)


def _is_safe_party_symbol_fix(doc_text: str, i1: int, i2: int, old_s: str, new_s: str) -> bool:
    """Allow well-known Japanese legal/exam party-label confusions (e.g. アロ->アC, 株主日->株主B, ✕社->X社)."""
    if len(old_s) != 1 or len(new_s) != 1:
        return False
    prev_ch = doc_text[i1 - 1] if i1 > 0 else ""
    next_ch = doc_text[i2] if i2 < len(doc_text) else ""
    if old_s in ("✕", "×") and new_s in ("X", "x") and next_ch in ("社", "銀", "株", "商", "法", "ら"):
        return True
    if old_s in ("ロ", "口") and new_s in ("C", "D"):
        if prev_ch in ("ア", "イ", "ウ", "エ", "オ", "締", "役", "、", "，", "・") or next_ch in ("は", "の", "が", "に", "を", "と", "ら", "社", "、", "。"):
            return True
    if old_s == "日" and new_s == "B":
        if prev_ch in ("主", "ア", "イ", "ウ", "エ", "、", "，") or next_ch in ("に", "は", "の", "が", "を", "と", "ら", "生", "社"):
            return True
    return False


def _postprocess_fused_text(text: str) -> str:
    if not text:
        return text
    return _LEGAL_PARTY_X_RE.sub("X", text)


def _violates_cjk_ascii_guard(doc_text: str, i1: int, i2: int, old_s: str, new_s: str) -> bool:
    """Block replacing a CJK char surrounded by Japanese text with an isolated ASCII letter/digit
    (prevents errors like '心証'->'6証' or '平成'->'F成'), while allowing verified legal party symbols."""
    if _is_safe_party_symbol_fix(doc_text, i1, i2, old_s, new_s):
        return False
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
        return _postprocess_fused_text(doc_text), 0
    # Protect English / ASCII lines where Apple Vision excels
    if _is_mostly_ascii(doc_text):
        return doc_text, 0

    # Pre-normalize Japanese-context ASCII commas so '。読' vs ',譲' aligns cleanly as 2 single-char ops
    parseq_norm = _normalize_parseq_commas(doc_text, parseq_text)
    if doc_text == parseq_norm:
        return _postprocess_fused_text(doc_text), 0

    sm = difflib.SequenceMatcher(None, doc_text, parseq_norm)
    out: list[str] = []
    changes = 0

    # Expand equal-length multi-char replace opcodes (e.g. '。読' vs '、譲') into single-char ops
    # so punctuation probability never masks a high-confidence adjacent kanji fix.
    expanded_ops: list[tuple[str, int, int, int, int]] = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "replace" and (i2 - i1) == (j2 - j1) and (i2 - i1) > 1:
            for k in range(i2 - i1):
                expanded_ops.append(("replace", i1 + k, i1 + k + 1, j1 + k, j1 + k + 1))
        else:
            expanded_ops.append((tag, i1, i2, j1, j2))

    for tag, i1, i2, j1, j2 in expanded_ops:
        if tag == "equal":
            out.append(doc_text[i1:i2])
            continue

        old_s = doc_text[i1:i2]
        new_s = parseq_norm[j1:j2]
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

        # Allow mid-sentence Vision '。'/'：' -> PARSeq '、'/'，' when surrounded by Japanese text & high confidence
        if (
            tag == "replace"
            and len(old_s) == 1
            and len(new_s) == 1
            and old_s in ("。", "：")
            and new_s in ("、", "，")
            and i1 > 0
            and i2 < len(doc_text)
            and _is_cjk(doc_text[i1 - 1])
            and _is_cjk(doc_text[i2])
            and min_p >= 0.78
        ):
            out.append(new_s)
            changes += 1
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

        # Rule 2: High-confidence PARSeq override (with lower threshold when Vision DocReq & TextReq disagree)
        # When BOTH Vision DocReq and TextReq agree with high confidence (>= 0.90), demand
        # ultra-high PARSeq confidence (>= 0.97) to prevent spurious kanji flips (e.g. 大->人, 問->間).
        vision_self_disagree = (
            flat_text is not None
            and doc_text != flat_text
            and old_s
            and old_s not in flat_text
        )
        both_vision_agree_high = (
            flat_text is not None
            and doc_text[i1:i2] in flat_text
            and not _flat_agrees_with_span(doc_text, flat_text, i1, i2, new_s)
            and (flat_conf is not None and flat_conf >= 0.90)
        )
        if _is_safe_party_symbol_fix(doc_text, i1, i2, old_s, new_s):
            replace_thresh = 0.58
        elif vision_self_disagree:
            replace_thresh = 0.65
        elif both_vision_agree_high:
            replace_thresh = 0.97
        else:
            replace_thresh = 0.88

        if tag == "replace":
            if min_p >= replace_thresh:
                out.append(new_s)
                changes += 1
            else:
                out.append(old_s)
        elif tag == "insert":
            # Recover characters dropped by Apple Vision (e.g. 'た', '令', '御', '欠', '犯', '「', '懈')
            if new_s.strip() == "":
                out.append(old_s)
            elif len(new_s) <= 3 and (min_p >= 0.90 or (vision_self_disagree and min_p >= 0.65)):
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

    return _postprocess_fused_text("".join(out)), changes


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
    # Expand equal-length multi-char replace opcodes (e.g. '。読' vs '、譲') into single-char ops
    # so punctuation probability never masks a high-confidence adjacent kanji fix.
    expanded_ops: list[tuple[str, int, int, int, int]] = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "replace" and (i2 - i1) == (j2 - j1) and (i2 - i1) > 1:
            for k in range(i2 - i1):
                expanded_ops.append(("replace", i1 + k, i1 + k + 1, j1 + k, j1 + k + 1))
        else:
            expanded_ops.append((tag, i1, i2, j1, j2))

    for tag, i1, i2, j1, j2 in expanded_ops:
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
    from concurrent.futures import ThreadPoolExecutor

    rgb = _to_rgb(img)
    eng = get_ndlocr_engine()

    # Overlap DEIMv2 layout (CPU) with Apple Vision combined dual-request (ANE/GPU)
    deim_future = None
    deim_ex = ThreadPoolExecutor(max_workers=1)
    try:
        deim_future = deim_ex.submit(eng.detect_layout, rgb)
        vis = recognize_page_vision_detailed(img, writing_mode="horizontal")
    except Exception:
        deim_ex.shutdown(wait=False)
        raise

    # Use structured DocRequest lines (2-col reading order intact); fallback to sorted flat lines
    if vis.matched_doc_lines:
        base_entries = vis.matched_doc_lines
    else:
        from .vision_ocr import MatchedDocLine, _sort_lines_reading_order

        sorted_flat = _sort_lines_reading_order(vis.flat_lines, "horizontal")
        base_entries = [MatchedDocLine(line=ln, flat_text=ln.text, flat_confidence=ln.confidence) for ln in sorted_flat]

    # Step 1: Parallel PARSeq cascade — skip pure-ASCII lines where Vision DocReq & TextReq
    # already agree with high confidence (>= 0.85), preserving exact 3-way fusion behavior.
    crops = [_crop_horizontal_line(rgb, m.line.bbox) for m in base_entries]
    need_parseq_indices: list[int] = []
    for idx, m in enumerate(base_entries):
        doc_t = m.line.text.strip()
        flat_t = m.flat_text.strip() if m.flat_text else ""
        skip_ascii = (
            _is_mostly_ascii(doc_t)
            and bool(flat_t)
            and doc_t == flat_t
            and m.flat_confidence >= 0.85
        )
        if not skip_ascii:
            need_parseq_indices.append(idx)

    cascade_res: list[tuple[str, list[float], str]] = [("", [], "skip") for _ in base_entries]
    if need_parseq_indices:
        sub_res = eng.read_crops_cascade(
            [crops[i] for i in need_parseq_indices], max_workers=3, upgrade_thresh=0.88
        )
        for i, r in zip(need_parseq_indices, sub_res):
            cascade_res[i] = r

    # Step 2: Parallel rec100 re-reads ONLY for non-trivial disagreements (ignore whitespace/comma
    # diffs & high-confidence short r30 reads where 499-epoch PARSeq-30 excels).
    upgrade_indices: list[int] = []
    for idx in need_parseq_indices:
        m = base_entries[idx]
        p_txt, p_probs, tag = cascade_res[idx]
        if tag in ("r100", "skip") or not p_txt:
            continue
        doc_t = m.line.text.strip()
        if _is_mostly_ascii(doc_t):
            continue
        norm_p = _normalize_parseq_commas(doc_t, p_txt)
        if "".join(doc_t.split()) == "".join(norm_p.split()) or _is_trivial_punct_diff(doc_t, norm_p):
            continue
        if tag == "r30" and len(p_txt) <= 20 and p_probs and min(p_probs) >= 0.92:
            continue
        upgrade_indices.append(idx)

    if upgrade_indices:
        upg_res = eng.read_crops_rec100_parallel([crops[i] for i in upgrade_indices], max_workers=3)
        for idx, (p_txt100, probs100) in zip(upgrade_indices, upg_res):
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

    # Step 4: Collect overlapped DEIMv2 layout result to recover missed horizontal lines & tables.
    page_xml = ""
    table_regions: list = []
    deim_lines: list[dict] = []
    try:
        if deim_future is not None:
            page_xml, deim_lines, table_regions = deim_future.result()
    except Exception as exc:
        print(f"[HybridOCR] DEIMv2 layout skipped: {exc}", flush=True)
    finally:
        deim_ex.shutdown(wait=False)

    if deim_lines:
        recovered_items: list[OcrLineItem] = []
        for dl in deim_lines:
            if dl.get("is_vertical"):
                continue
            dx0, dy0, dx1, dy1 = dl["bbox"]
            dh = max(1.0, dy1 - dy0)
            dw = max(1.0, dx1 - dx0)
            if dw < 12.0 or dh < 8.0:
                continue
            covered = False
            for fl_item in fused_lines:
                vx0, vy0, vx1, vy1 = fl_item.bbox
                ih = max(0.0, min(dy1, vy1) - max(dy0, vy0))
                iw = max(0.0, min(dx1, vx1) - max(dx0, vx0))
                if (
                    ih / max(1.0, min(dh, vy1 - vy0)) >= 0.45
                    and iw / max(1.0, min(dw, vx1 - vx0)) >= 0.25
                ):
                    covered = True
                    break
            if covered:
                continue
            crop_r = _crop_horizontal_line(rgb, (dx0, dy0, dx1, dy1))
            p_txt_r, probs_r = eng.read_crop_rec100(crop_r)
            p_txt_r = p_txt_r.strip()
            if not p_txt_r:
                continue
            mean_pr = float(np.mean(probs_r)) if probs_r else float(dl.get("conf", 0.5))
            if mean_pr < 0.45:
                continue
            # Cross-check recovered crop with single-line Vision OCR for accurate Japanese/punctuation
            vis_line_txt = ""
            vis_line_conf = 0.0
            try:
                import objc
                import Vision
                from Foundation import NSData

                ok_enc, enc_buf = cv2.imencode(".png", cv2.cvtColor(crop_r, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 1])
                if ok_enc:
                    raw_b = enc_buf.tobytes()
                    with objc.autorelease_pool():
                        ns_data = NSData.dataWithBytes_length_(raw_b, len(raw_b))
                        vreq = Vision.VNRecognizeTextRequest.alloc().init()
                        vreq.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
                        vreq.setRecognitionLanguages_(["ja-JP", "en-US"])
                        vreq.setUsesLanguageCorrection_(True)
                        vh = Vision.VNImageRequestHandler.alloc().initWithData_options_(ns_data, None)
                        ok_v, _ = vh.performRequests_error_([vreq], None)
                        if ok_v and vreq.results():
                            # Join left-to-right if Vision split the crop into segments
                            segs = []
                            confs = []
                            for obs in vreq.results():
                                cands = obs.topCandidates_(1)
                                if cands:
                                    segs.append((float(obs.boundingBox().origin.x), str(cands[0].string() or "").strip()))
                                    confs.append(float(cands[0].confidence()))
                            if segs:
                                segs.sort(key=lambda t: t[0])
                                vis_line_txt = "".join(s for _, s in segs if s)
                                vis_line_conf = float(np.mean(confs)) if confs else 0.0
            except Exception:
                pass

            if vis_line_txt and not _is_mostly_ascii(vis_line_txt):
                rec_text, _ = _fuse_line_3way(
                    doc_text=vis_line_txt,
                    flat_text=vis_line_txt,
                    flat_conf=vis_line_conf,
                    parseq_text=p_txt_r,
                    parseq_probs=probs_r,
                )
                rec_conf = max(mean_pr, vis_line_conf)
            elif vis_line_txt and _is_mostly_ascii(vis_line_txt):
                rec_text = vis_line_txt
                rec_conf = max(mean_pr, vis_line_conf)
            else:
                rec_text = _postprocess_fused_text(_normalize_parseq_commas("、", p_txt_r))
                rec_conf = mean_pr

            if normalize_variants:
                rec_text = normalize_variant_kanji(rec_text)
            recovered_items.append(
                OcrLineItem(
                    text=rec_text,
                    bbox=(float(dx0), float(dy0), float(dx1), float(dy1)),
                    confidence=round(float(rec_conf), 4),
                    is_vertical=False,
                    block_id=int(dl.get("block_id", -1)),
                )
            )

        # Insert each recovered line at its Y-position without scrambling multi-column Vision reading order
        for rec_item in recovered_items:
            ry = 0.5 * (rec_item.bbox[1] + rec_item.bbox[3])
            rx = rec_item.bbox[0]
            ins_idx = len(fused_lines)
            for idx_f, fl_item in enumerate(fused_lines):
                fy = 0.5 * (fl_item.bbox[1] + fl_item.bbox[3])
                if fy > ry + 6.0:
                    ins_idx = idx_f
                    break
                if abs(fy - ry) <= 6.0 and fl_item.bbox[0] > rx:
                    ins_idx = idx_f
                    break
            fused_lines.insert(ins_idx, rec_item)

    # Step 5: Run TableCenterNet on the already-detected table regions with FUSED high-accuracy text
    tables: list[OcrTableItem] = []
    if enable_tables and fused_lines and table_regions and page_xml:
        try:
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
