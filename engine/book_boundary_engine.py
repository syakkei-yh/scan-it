"""Unified Book Boundary & 3D Curvature Engine for Scan It! (macOS).

Solves both single-page and 2-page spread book extraction + dewarping in a single coherent,
physics-grounded pipeline without ad-hoc magic-number trimming:

  1. Column-Adaptive Paper Illumination Model:
     Normalizes per-column brightness/color from the text-erased interior so deep V-shaped
     spine shadows are still cleanly distinguished from dark desk mats (eliminating black
     corner triangles near the gutter).
  2. Hybrid Content Protection Wall (Vision OCR + Connected-Paper Black-Hat Ink):
     Combines Apple Vision OCR boxes with high-contrast printed ink inside the connected
     paper sheet so checkboxes (□), marginalia, and small 3-digit page numbers are NEVER
     clipped, while ignoring clutter/flyers outside the desk mat.
  3. Inside-Out Top-Sheet Outer-Edge Solver & Side-Gutter Bleed Blocker:
     Stops at the first vertically-consistent active top-sheet edge (rejecting thick
     fore-edge page stacks & index tabs) and blocks facing-page bleed on single-page shots.
  4. Inside-Out Reachability-Gated Viterbi DP Arch Tracker:
     Walks outward from the page interior and erects an impassable barrier as soon as the
     active paper sheet terminates (e.g. at a black desk mat), making it physically
     impossible to jump across a desk mat onto bright background objects at y=0 / y=1.
  5. Polygon-Masked Zero-Drift 3D C¹ Line/Rule Dewarping:
     Masks outside the locked 6-point physical boundary with paper tone before extracting
     internal text lines & horizontal rules, solving exact 2-sided 3D spine curvature while
     strictly clamping top/bottom bounds so they never drift into the desk.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from typing import Any, Optional

import cv2
import numpy as np


@dataclass
class BoundaryDetectionResult:
    layout: str  # "single" | "spread"
    six_points_norm: Optional[list[list[float]]] = None  # [TL, TM, TR, BL, BM, BR]
    ten_points_norm: Optional[list[list[float]]] = None  # [TL, TLM, TM, TRM, TR, BL, BLM, BM, BRM, BR]
    left_half_boundary: Optional["BoundaryDetectionResult"] = None
    right_half_boundary: Optional["BoundaryDetectionResult"] = None
    confidence: float = 0.0
    binding_side: str = "auto"  # "left" | "right" | "auto"
    gutter_line_norm: Optional[tuple[float, float]] = None  # (gx_top, gx_bot)
    text_boxes_norm: list[tuple[float, float, float, float]] = field(default_factory=list)
    debug_info: dict[str, Any] = field(default_factory=dict)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Multi-Signal Anchors (Vision OCR + Connected-Paper Ink + Finger Mask)
# ─────────────────────────────────────────────────────────────────────────────


@dataclass
class _SmallWorkCache:
    """Shared precomputed image pyramids / LAB / gradient / stack-stripe maps computed ONCE per spread."""
    small_bgr: np.ndarray
    gray: np.ndarray
    l_bg: np.ndarray
    a_bg: np.ndarray
    b_bg: np.ndarray
    l_norm: np.ndarray
    clahe_l: np.ndarray
    bg_gray_close: np.ndarray
    stripe_norm: np.ndarray
    gx_norm: np.ndarray
    gx_raw: np.ndarray
    gy_raw: np.ndarray
    crease_trough: np.ndarray


def _build_small_work_cache(small_bgr: np.ndarray) -> _SmallWorkCache:
    sh, sw = small_bgr.shape[:2]
    gray_u8 = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY)
    gray = gray_u8.astype(np.float32)

    k_bg = 11 if max(sh, sw) <= 720 else 13
    se_bg = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_bg, k_bg))
    bg_bgr = cv2.morphologyEx(small_bgr, cv2.MORPH_CLOSE, se_bg)
    lab_bg = cv2.cvtColor(bg_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    l_bg = lab_bg[:, :, 0]
    a_bg = lab_bg[:, :, 1] - 128.0
    b_bg = lab_bg[:, :, 2] - 128.0
    sigma = max(14.0, 0.075 * float(min(sh, sw)))
    illum = cv2.GaussianBlur(l_bg, (0, 0), sigmaX=sigma)
    l_norm = np.clip(l_bg / np.maximum(illum, 30.0) * 195.0, 0.0, 255.0)

    lab_raw = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2LAB)
    clahe_l = cv2.createCLAHE(clipLimit=2.8, tileGridSize=(8, 8)).apply(lab_raw[:, :, 0])
    bg_gray_close = cv2.morphologyEx(gray_u8, cv2.MORPH_CLOSE, se_bg)

    bg_v = cv2.morphologyEx(
        gray_u8, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(7, min(11, sh // 45) | 1)))
    ).astype(np.float32)
    illum_v = cv2.GaussianBlur(bg_v, (0, 0), sigmaX=sigma)
    l_norm_v = np.clip(bg_v / np.maximum(illum_v, 30.0) * 195.0, 0.0, 255.0)
    stripe_norm = cv2.GaussianBlur(np.abs(cv2.Sobel(l_norm_v, cv2.CV_32F, 1, 0, ksize=3)), (5, 13), 0)

    gx_norm = cv2.Sobel(l_norm, cv2.CV_32F, 1, 0, ksize=3)
    gx_raw = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy_raw = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    k_hb = max(7, int(round(sw * 0.018)) | 1)
    h_blur = cv2.GaussianBlur(l_norm, (k_hb, 1), 0)
    crease_trough = np.maximum(0.0, h_blur - l_norm)

    return _SmallWorkCache(
        small_bgr=small_bgr,
        gray=gray,
        l_bg=l_bg,
        a_bg=a_bg,
        b_bg=b_bg,
        l_norm=l_norm,
        clahe_l=clahe_l,
        bg_gray_close=bg_gray_close,
        stripe_norm=stripe_norm,
        gx_norm=gx_norm,
        gx_raw=gx_raw,
        gy_raw=gy_raw,
        crease_trough=crease_trough,
    )


def detect_text_boxes_vision(
    bgr: np.ndarray,
    *,
    max_dim: int = 1120,
    enhance_shadows: bool = True,
) -> list[tuple[float, float, float, float]]:
    """Detect readable text boxes via macOS Vision Accurate OCR with optional shadow CLAHE."""
    if sys.platform != "darwin":
        return []
    try:
        import objc
        import Vision
        from Foundation import NSData

        h, w = bgr.shape[:2]
        scale = min(1.0, float(max_dim) / float(max(h, w)))
        small = (
            cv2.resize(
                bgr,
                (max(32, int(round(w * scale))), max(32, int(round(h * scale)))),
                interpolation=cv2.INTER_AREA,
            )
            if scale < 1.0
            else bgr
        )
        if enhance_shadows:
            lab_s = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
            clahe = cv2.createCLAHE(clipLimit=2.8, tileGridSize=(8, 8))
            lab_s[:, :, 0] = clahe.apply(lab_s[:, :, 0])
            small = cv2.cvtColor(lab_s, cv2.COLOR_LAB2BGR)
        ok_enc, enc = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 84])
        if not ok_enc:
            return []
        raw_bytes = enc.tobytes()
        boxes: list[tuple[float, float, float, float]] = []
        with objc.autorelease_pool():
            data = NSData.dataWithBytes_length_(raw_bytes, len(raw_bytes))
            req = Vision.VNRecognizeTextRequest.alloc().init()
            req.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
            req.setRecognitionLanguages_(["ja-JP", "en-US"])
            req.setUsesLanguageCorrection_(False)
            handler = Vision.VNImageRequestHandler.alloc().initWithData_options_(data, None)
            ok, _ = handler.performRequests_error_([req], None)
            if not ok or not req.results():
                return []
            for obs in req.results():
                cands = obs.topCandidates_(1)
                if not cands or float(cands[0].confidence()) < 0.22:
                    continue
                txt = str(cands[0].string() or "").strip()
                if len(txt) < 1:
                    continue
                bb = obs.boundingBox()
                x0 = float(np.clip(bb.origin.x, 0.0, 1.0))
                y0 = float(np.clip(1.0 - (bb.origin.y + bb.size.height), 0.0, 1.0))
                x1 = float(np.clip(bb.origin.x + bb.size.width, 0.0, 1.0))
                y1 = float(np.clip(1.0 - bb.origin.y, 0.0, 1.0))
                if (x1 - x0) >= 0.003 and (y1 - y0) >= 0.003:
                    boxes.append((x0, y0, x1, y1))
        return boxes
    except Exception:
        return []


def _estimate_paper_lab(
    small_bgr: np.ndarray,
    text_boxes_norm: list[tuple[float, float, float, float]],
    x_range: tuple[float, float] = (0.18, 0.82),
    y_range: tuple[float, float] = (0.15, 0.85),
    *,
    cache: Optional[_SmallWorkCache] = None,
) -> tuple[float, float, float, float]:
    """Estimate text-erased paper surface LAB color (L, a-128, b-128) and background L_std."""
    sh, sw = small_bgr.shape[:2]
    if cache is not None:
        l_all, a_all, b_all = cache.l_bg, cache.a_bg, cache.b_bg
    else:
        se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
        bg_bgr = cv2.morphologyEx(small_bgr, cv2.MORPH_CLOSE, se)
        lab = cv2.cvtColor(bg_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        l_all = lab[:, :, 0]
        a_all = lab[:, :, 1] - 128.0
        b_all = lab[:, :, 2] - 128.0

    roi_mask = np.zeros((sh, sw), dtype=bool)
    if len(text_boxes_norm) >= 4:
        for x0, y0, x1, y1 in text_boxes_norm:
            cx = 0.5 * (x0 + x1)
            cy = 0.5 * (y0 + y1)
            if x_range[0] <= cx <= x_range[1] and y_range[0] <= cy <= y_range[1]:
                ix0 = max(0, int(x0 * sw))
                ix1 = min(sw, int(x1 * sw))
                iy0 = max(0, int(y0 * sh))
                iy1 = min(sh, int(y1 * sh))
                roi_mask[iy0:iy1, ix0:ix1] = True

    if int(np.count_nonzero(roi_mask)) < 200:
        ix0, ix1 = int(sw * x_range[0]), int(sw * x_range[1])
        iy0, iy1 = int(sh * y_range[0]), int(sh * y_range[1])
        roi_mask[iy0:iy1, ix0:ix1] = True

    l_vals = l_all[roi_mask]
    a_vals = a_all[roi_mask]
    b_vals = b_all[roi_mask]

    p_lo = float(np.percentile(l_vals, 45))
    bright = l_vals >= p_lo
    if int(np.count_nonzero(bright)) >= 100:
        l_vals = l_vals[bright]
        a_vals = a_vals[bright]
        b_vals = b_vals[bright]

    return (
        float(np.median(l_vals)),
        float(np.median(a_vals)),
        float(np.median(b_vals)),
        float(np.clip(np.std(l_vals), 3.0, 22.0)),
    )


def _build_connected_paper_sheet_mask(
    small_bgr: np.ndarray,
    paper_lab: tuple[float, float, float, float],
    seed_x_range: tuple[float, float] = (0.22, 0.78),
    *,
    cache: Optional[_SmallWorkCache] = None,
) -> np.ndarray:
    """Build a center-seeded connected binary mask of the physical paper sheet.

    Any bright clutter/flyers separated from the book by a dark desk mat or cover border
    are disconnected from the center seed and therefore 100% excluded.
    """
    sh, sw = small_bgr.shape[:2]
    if cache is not None:
        l_ch, a_ch, b_ch = cache.l_bg, cache.a_bg, cache.b_bg
    else:
        se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
        bg_bgr = cv2.morphologyEx(small_bgr, cv2.MORPH_CLOSE, se)
        lab = cv2.cvtColor(bg_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        l_ch = lab[:, :, 0]
        a_ch = lab[:, :, 1] - 128.0
        b_ch = lab[:, :, 2] - 128.0
    lp, ap, bp, _ = paper_lab

    # Tolerate deep spine shadow (L down to lp - 95, min 62) while rejecting black desk mats
    # and warm wood/colored desks (real paper shadow shifts L, not +25 in LAB b*)
    chroma_diff = np.hypot(a_ch - ap, b_ch - bp)
    chroma_ok = np.where(l_ch < (lp - 45.0), chroma_diff <= 14.0, chroma_diff <= 19.0)
    cand = ((l_ch >= max(62.0, lp - 95.0)) & chroma_ok).astype(np.uint8) * 255
    # Gentle opening breaks thin bridges across dark desk seams without eroding page corners
    cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))

    num_l, labels, stats, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
    if num_l <= 1:
        return np.full((sh, sw), 255, dtype=np.uint8)

    sx0, sx1 = int(sw * seed_x_range[0]), int(sw * seed_x_range[1])
    sy0, sy1 = int(sh * 0.22), int(sh * 0.78)
    seed_slice = labels[sy0:sy1, sx0:sx1]
    vals, counts = np.unique(seed_slice[seed_slice > 0], return_counts=True)
    if vals.size == 0:
        best_lbl = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        return np.where(labels == best_lbl, 255, 0).astype(np.uint8)

    # Keep dominant connected paper component(s) overlapping the interior seed
    max_c = int(np.max(counts))
    keep_lbls = vals[counts >= max(20, int(max_c * 0.15))]
    out = np.isin(labels, keep_lbls).astype(np.uint8) * 255
    return out


def _compute_illumination_normalized_lab(
    small_bgr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return text-erased (l_bg, a_bg, b_bg, l_norm) where l_norm flattens cast spine shadows."""
    sh, sw = small_bgr.shape[:2]
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    bg_bgr = cv2.morphologyEx(small_bgr, cv2.MORPH_CLOSE, se)
    lab = cv2.cvtColor(bg_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    l_bg = lab[:, :, 0]
    a_bg = lab[:, :, 1] - 128.0
    b_bg = lab[:, :, 2] - 128.0
    sigma = max(18.0, 0.075 * float(min(sh, sw)))
    illum = cv2.GaussianBlur(l_bg, (0, 0), sigmaX=sigma)
    l_norm = np.clip(l_bg / np.maximum(illum, 30.0) * 195.0, 0.0, 255.0)
    return l_bg, a_bg, b_bg, l_norm


def _predict_uvdoc_spread_halves(
    bgr: np.ndarray,
    gx_top: float,
    gx_bot: float,
) -> tuple[Optional[list[list[float]]], Optional[list[list[float]]]]:
    """Run UVDoc_grid.onnx independently on overlapping left/right spread halves (~12ms each).

    Returns (uv_l6_norm, uv_r6_norm) in full-spread normalized [0, 1] x [0, 1] coordinates,
    or (None, None) when the UVDoc CoreML/ONNX session is unavailable.
    """
    try:
        from .uvdoc_dewarper import (
            UVDOC_IN_H,
            UVDOC_IN_W,
            _fit_asym_6pt_from_uvdoc,
            _six_points_norm_from_px,
            get_uvdoc_session,
        )

        sess, input_name, _ = get_uvdoc_session()
        h, w = bgr.shape[:2]
        gx_mid = 0.5 * (gx_top + gx_bot)
        gx_px = int(round(np.clip(gx_mid, 0.30, 0.70) * float(w)))
        pad = int(round(float(w) * 0.045))

        def _infer_crop(crop: np.ndarray) -> list[list[float]]:
            ch, cw = crop.shape[:2]
            sy = max(1, ch // (UVDOC_IN_H * 2))
            sx = max(1, cw // (UVDOC_IN_W * 2))
            dec = crop[::sy, ::sx] if (sy > 1 or sx > 1) else crop
            uv_sm = cv2.resize(dec, (UVDOC_IN_W, UVDOC_IN_H), interpolation=cv2.INTER_AREA)
            uv_rgb = cv2.cvtColor(uv_sm, cv2.COLOR_BGR2RGB)
            inp = np.transpose(uv_rgb.astype(np.float32) * (1.0 / 255.0), (2, 0, 1))[None, ...]
            grid = sess.run(None, {input_name: inp})[0]
            raw_hw2 = np.transpose(grid[0], (1, 2, 0)).astype(np.float32)
            six_px, _ = _fit_asym_6pt_from_uvdoc(raw_hw2, cw, ch)
            six_norm, _ = _six_points_norm_from_px(six_px, cw, ch)
            return six_norm

        lx1 = min(w, gx_px + pad)
        rx0 = max(0, gx_px - pad)
        if lx1 < 64 or (w - rx0) < 64:
            return None, None

        l_crop = bgr[:, :lx1]
        r_crop = bgr[:, rx0:]
        l6 = _infer_crop(l_crop)
        r6 = _infer_crop(r_crop)

        lw_f = float(lx1) / float(w)
        rx0_f = float(rx0) / float(w)
        rw_f = float(w - rx0) / float(w)
        uv_l6 = [[round(float(pt[0]) * lw_f, 5), round(float(pt[1]), 5)] for pt in l6]
        uv_r6 = [[round(rx0_f + float(pt[0]) * rw_f, 5), round(float(pt[1]), 5)] for pt in r6]
        return uv_l6, uv_r6
    except Exception:
        return None, None


def _filter_ocr_boxes_on_sheet(
    small_bgr: np.ndarray,
    boxes: list[tuple[float, float, float, float]],
    sheet_mask: np.ndarray,
    paper_lab: tuple[float, float, float, float],
    *,
    cache: Optional[_SmallWorkCache] = None,
) -> list[tuple[float, float, float, float]]:
    """Reject OCR false positives read off dark desk mats / embossed book pouches outside the paper sheet."""
    if not boxes:
        return []
    sh, sw = small_bgr.shape[:2]
    if cache is not None:
        bg_l = cache.l_bg
    else:
        se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        bg_l = cv2.cvtColor(cv2.morphologyEx(small_bgr, cv2.MORPH_CLOSE, se), cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)
    l_min = max(62.0, float(paper_lab[0]) - 88.0)
    # Dilate sheet_mask slightly (~1.2%) so borderline characters touching paper edges are always kept
    dil_px = max(5, int(min(sw, sh) * 0.012) | 1)
    safe_sheet = cv2.dilate(sheet_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil_px, dil_px))) > 0
    kept: list[tuple[float, float, float, float]] = []
    for x0, y0, x1, y1 in boxes:
        ix0 = max(0, int(x0 * sw))
        ix1 = min(sw, max(ix0 + 1, int(x1 * sw)))
        iy0 = max(0, int(y0 * sh))
        iy1 = min(sh, max(iy0 + 1, int(y1 * sh)))
        on_sheet = float(np.mean(safe_sheet[iy0:iy1, ix0:ix1])) >= 0.25
        bright_bg = float(np.median(bg_l[iy0:iy1, ix0:ix1])) >= l_min
        if on_sheet and bright_bg:
            kept.append((x0, y0, x1, y1))
    return kept if kept else boxes


def _augment_boxes_with_connected_ink(
    small_bgr: np.ndarray,
    ocr_boxes: list[tuple[float, float, float, float]],
    sheet_mask: np.ndarray,
    x_bounds: tuple[float, float] = (0.0, 1.0),
    *,
    uv_six_norm: Optional[list[list[float]]] = None,
    paper_lab: Optional[tuple[float, float, float, float]] = None,
    cache: Optional[_SmallWorkCache] = None,
) -> list[tuple[float, float, float, float]]:
    """Augment Vision OCR boxes with crisp printed ink blobs (checkboxes □, small 3-digit
    page numbers, vertical text) strictly INSIDE the flat paper interior — never on
    fore-edge paper stacks, wood-grain desks, or protruding index tabs."""
    sh, sw = small_bgr.shape[:2]
    if cache is not None:
        gray_clahe = cache.clahe_l
        stripe_bg = cache.stripe_norm
        bg_gray = cache.bg_gray_close
        a_bg_ch, b_bg_ch = cache.a_bg, cache.b_bg
    else:
        lab_s = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2LAB)
        gray_clahe = cv2.createCLAHE(clipLimit=2.8, tileGridSize=(8, 8)).apply(lab_s[:, :, 0])
        gray = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY)
        bg_close = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 11))).astype(np.float32)
        illum_s = cv2.GaussianBlur(bg_close, (0, 0), sigmaX=max(16.0, 0.07 * float(min(sh, sw))))
        l_norm_bg = np.clip(bg_close / np.maximum(illum_s, 30.0) * 195.0, 0.0, 255.0)
        stripe_bg = cv2.GaussianBlur(np.abs(cv2.Sobel(l_norm_bg, cv2.CV_32F, 1, 0, ksize=3)), (7, 15), 0)
        bg_gray = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
        bg_bgr = cv2.morphologyEx(small_bgr, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
        bg_lab = cv2.cvtColor(bg_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        a_bg_ch = bg_lab[:, :, 1] - 128.0
        b_bg_ch = bg_lab[:, :, 2] - 128.0

    er_px = max(6, int(min(sw, sh) * 0.020))
    safe_sheet = cv2.erode(sheet_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (er_px | 1, er_px | 1)))

    if len(ocr_boxes) >= 5:
        ocr_x0s = [b[0] for b in ocr_boxes]
        ocr_x1s = [b[2] for b in ocr_boxes]
        allow_x0 = max(x_bounds[0] + 0.006, float(np.percentile(ocr_x0s, 2)) - 0.048)
        allow_x1 = min(x_bounds[1] - 0.006, float(np.percentile(ocr_x1s, 98)) + 0.048)
    else:
        allow_x0 = x_bounds[0] + 0.015
        allow_x1 = x_bounds[1] - 0.015

    # Y-bounds prevent off-sheet wood-grain / desk-edge shadows from entering protected ink
    if uv_six_norm is not None and len(uv_six_norm) == 6:
        uv_y0 = min(float(pt[1]) for pt in uv_six_norm[:3])
        uv_y1 = max(float(pt[1]) for pt in uv_six_norm[3:])
        allow_y0 = max(0.005, uv_y0 - 0.035)
        allow_y1 = min(0.995, uv_y1 + 0.035)
    elif len(ocr_boxes) >= 5:
        ocr_y0s = [b[1] for b in ocr_boxes]
        ocr_y1s = [b[3] for b in ocr_boxes]
        allow_y0 = max(0.005, float(np.percentile(ocr_y0s, 2)) - 0.09)
        allow_y1 = min(0.995, float(np.percentile(ocr_y1s, 98)) + 0.09)
    else:
        allow_y0, allow_y1 = 0.01, 0.99

    flat_paper = stripe_bg < 18.0
    if paper_lab is not None:
        _, ap, bp, _ = paper_lab
        flat_paper = flat_paper & (np.hypot(a_bg_ch - ap, b_bg_ch - bp) <= 16.0)
    bh_k = 11 if max(sh, sw) <= 720 else 13
    bh = cv2.morphologyEx(gray_clahe, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (bh_k, bh_k)))
    ink = ((bh > 28) & (safe_sheet > 0) & (bg_gray > 48) & flat_paper).astype(np.uint8) * 255

    k_c = cv2.getStructuringElement(cv2.MORPH_RECT, (max(5, int(sw * 0.010) | 1), max(5, int(sh * 0.010) | 1)))
    blobs = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, k_c)
    num_l, _, stats, _ = cv2.connectedComponentsWithStats(blobs, connectivity=8)

    extra: list[tuple[float, float, float, float]] = []
    min_area = max(14, int(sh * sw * 0.00004))
    max_area = int(sh * sw * 0.45)
    for lbl in range(1, num_l):
        x, y, bw, bh_b, area = stats[lbl]
        if area < min_area or area > max_area:
            continue
        if bh_b > sh * 0.20 and bw < sw * 0.022:
            continue
        # When OCR already found body text, auxiliary ink is only for compact symbols (□) & page numbers,
        # never tall vertical fore-edge step lines or next-chapter side index bars!
        if len(ocr_boxes) >= 5 and bh_b > sh * 0.055 and bh_b > bw * 2.5:
            continue
        x0_n, y0_n = x / float(sw), y / float(sh)
        x1_n, y1_n = (x + bw) / float(sw), (y + bh_b) / float(sh)
        if x0_n >= allow_x0 and x1_n <= allow_x1 and y0_n >= allow_y0 and y1_n <= allow_y1:
            extra.append((x0_n, y0_n, x1_n, y1_n))

    return list(ocr_boxes) + extra


def _detect_finger_mask_small(small_bgr: np.ndarray, paper_lab: tuple[float, float, float]) -> np.ndarray:
    """Fast border-restricted finger/hand mask on the working image (uint8 0/255)."""
    sh, sw = small_bgr.shape[:2]
    lab = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    ycrcb = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2YCrCb)

    skin_ycrcb = cv2.inRange(
        ycrcb,
        np.array([45, 134, 77], dtype=np.uint8),
        np.array([245, 178, 128], dtype=np.uint8),
    )
    a_off = (lab[:, :, 1] - 128.0) - paper_lab[1]
    b_off = (lab[:, :, 2] - 128.0) - paper_lab[2]
    # Reject warm yellow-brown wood desks (b_off >> a_off) while keeping human skin
    skin_lab = (
        (a_off > 7.5)
        & (b_off > 4.5)
        & (b_off <= np.maximum(12.0, a_off * 1.85))
    ).astype(np.uint8) * 255
    mask = cv2.bitwise_and(skin_ycrcb, skin_lab)

    ring = np.zeros((sh, sw), dtype=np.uint8)
    bx = max(8, int(sw * 0.14))
    by = max(8, int(sh * 0.12))
    ring[:, :bx] = 255
    ring[:, sw - bx :] = 255
    ring[:by, :] = 255
    ring[sh - by :, :] = 255
    mask = cv2.bitwise_and(mask, ring)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))

    # Filter out wide horizontal/vertical desk strips that span the photo border
    num_c, lbls_c, stats_c, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_c > 1:
        clean_mask = np.zeros_like(mask)
        for ci in range(1, num_c):
            cx, cy, cbw, cbh, _ = stats_c[ci]
            if (cy < by or (cy + cbh) > (sh - by)) and cbw >= int(sw * 0.45):
                continue
            if cbh >= int(sh * 0.55):
                continue
            clean_mask[lbls_c == ci] = 255
        mask = clean_mask

    mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    return mask


# ─────────────────────────────────────────────────────────────────────────────
# 2. Single-Page Facing-Page Bleed & Side-Gutter Detector
# ─────────────────────────────────────────────────────────────────────────────


def _detect_single_page_side_gutter(
    small_bgr: np.ndarray,
    text_boxes_norm: list[tuple[float, float, float, float]],
    paper_lab: tuple[float, float, float, float],
) -> tuple[Optional[str], Optional[tuple[float, float]], list[tuple[float, float, float, float]]]:
    """Detect if a single-page shot contains a partial facing page across the spine on left/right."""
    sh, sw = small_bgr.shape[:2]
    gray = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, se).astype(np.float32)

    best_side: Optional[str] = None
    best_line: Optional[tuple[float, float]] = None
    best_score = 0.0

    for side, (r0, r1) in (("right", (0.68, 0.96)), ("left", (0.04, 0.32))):
        cx0, cx1 = int(sw * r0), int(sw * r1)
        if cx1 - cx0 < 12:
            continue

        bands = [(0.08, 0.22), (0.22, 0.36), (0.36, 0.50), (0.50, 0.64), (0.64, 0.78), (0.78, 0.92)]
        by_list: list[float] = []
        bx_list: list[float] = []
        bw_list: list[float] = []
        trough_depths: list[float] = []
        rise_in_list: list[float] = []
        rise_out_list: list[float] = []

        for yf0, yf1 in bands:
            y0, y1 = int(sh * yf0), int(sh * yf1)
            prof = np.mean(bg[y0:y1, :], axis=0)
            k_s = max(5, (int(sw * 0.015) | 1))
            prof_s = cv2.GaussianBlur(prof.reshape(1, -1), (k_s, 1), 0).ravel()
            k_w = max(21, (int(sw * 0.16) | 1))
            prof_w = cv2.GaussianBlur(prof_s.reshape(1, -1), (k_w, 1), 0).ravel()

            trough = np.maximum(0.0, prof_w - prof_s)
            sub_t = trough[cx0:cx1]
            idx_local = int(np.argmax(sub_t))
            x_cand = cx0 + idx_local
            depth = float(sub_t[idx_local])

            pad_chk = max(8, int(sw * 0.035))
            if side == "right":
                l_in = float(np.median(prof_s[max(0, x_cand - 3 * pad_chk) : max(1, x_cand - pad_chk // 2)]))
                l_out = float(np.median(prof_s[min(sw - 1, x_cand + pad_chk // 2) : min(sw, x_cand + 3 * pad_chk)]))
            else:
                l_in = float(np.median(prof_s[min(sw - 1, x_cand + pad_chk // 2) : min(sw, x_cand + 3 * pad_chk)]))
                l_out = float(np.median(prof_s[max(0, x_cand - 3 * pad_chk) : max(1, x_cand - pad_chk // 2)]))
            l_seam = float(prof_s[x_cand])

            rise_in = l_in - l_seam
            rise_out = l_out - l_seam
            if rise_in >= 6.0 and (rise_out >= 3.0 or (depth >= 6.0 and l_out >= 60.0)) and l_in >= paper_lab[0] - 65.0:
                by_list.append(0.5 * (yf0 + yf1))
                bx_list.append(float(x_cand) / float(sw - 1))
                bw_list.append(max(4.0, rise_in + max(0.0, rise_out)))
                trough_depths.append(depth)
                rise_in_list.append(rise_in)
                rise_out_list.append(rise_out)

        if len(by_list) < 3:
            continue

        ya = np.asarray(by_list, dtype=np.float64)
        xa = np.asarray(bx_list, dtype=np.float64)
        wa = np.asarray(bw_list, dtype=np.float64)
        da = np.asarray(trough_depths, dtype=np.float64)
        ria = np.asarray(rise_in_list, dtype=np.float64)
        roa = np.asarray(rise_out_list, dtype=np.float64)
        coef = np.polyfit(ya, xa, 1, w=np.sqrt(wa))
        resid = np.abs(xa - np.polyval(coef, ya))
        inl = resid <= 0.035
        if int(np.sum(inl)) < 3:
            continue
        coef = np.polyfit(ya[inl], xa[inl], 1, w=np.sqrt(wa[inl]))
        slope = float(np.clip(coef[0], -0.10, 0.10))
        xm = float(np.median(xa[inl]))
        ym = float(np.median(ya[inl]))
        gx_top = float(np.clip(xm + slope * (0.0 - ym), 0.02, 0.98))
        gx_bot = float(np.clip(xm + slope * (1.0 - ym), 0.02, 0.98))
        med_depth = float(np.median(da[inl]))
        med_rise_in = float(np.median(ria[inl]))
        med_rise_out = float(np.median(roa[inl]))

        x_mid_px = int(round(0.5 * (gx_top + gx_bot) * sw))
        x_mid_n = 0.5 * (gx_top + gx_bot)
        if side == "right":
            outer_list = [
                b
                for b in text_boxes_norm
                if 0.5 * (b[0] + b[2]) > (gx_top * (1.0 - 0.5 * (b[1] + b[3])) + gx_bot * (0.5 * (b[1] + b[3]))) + 0.006
            ]
            reaches_edge = any(b[2] >= 0.93 for b in outer_list)
            outer_bright = float(np.percentile(bg[int(sh * 0.2) : int(sh * 0.8), min(sw - 1, x_mid_px + 6) :], 80))
        else:
            outer_list = [
                b
                for b in text_boxes_norm
                if 0.5 * (b[0] + b[2]) < (gx_top * (1.0 - 0.5 * (b[1] + b[3])) + gx_bot * (0.5 * (b[1] + b[3]))) - 0.006
            ]
            reaches_edge = any(b[0] <= 0.07 for b in outer_list)
            outer_bright = float(np.percentile(bg[int(sh * 0.2) : int(sh * 0.8), : max(1, x_mid_px - 6)], 80))
        outer_boxes = len(outer_list)

        # Count boxes crossing the candidate seam to prefer clean whitespace-band gutters
        cross_boxes = sum(
            1
            for b in text_boxes_norm
            if b[0] + 0.006 < (gx_top * (1.0 - 0.5 * (b[1] + b[3])) + gx_bot * (0.5 * (b[1] + b[3]))) < b[2] - 0.006
        )

        # Strong confirmation: a true facing-page side gutter on single-page shots either has
        # readable facing-page text boxes (outer_boxes >= 2, boosted when reaching the frame edge),
        # OR is genuinely interior (0.12 <= x <= 0.88) with both sides bright paper and a strong
        # symmetric V-valley (never mistaking an outer fore-edge/desk shadow for a spine!).
        has_facing_text = outer_boxes >= 2 and cross_boxes <= max(2, int(outer_boxes * 0.45))
        has_symmetric_valley = (
            0.12 <= x_mid_n <= 0.88
            and med_rise_in >= 12.0
            and med_rise_out >= 12.0
            and outer_bright >= paper_lab[0] - 42.0
            and med_depth >= 12.0
        )
        if not (has_facing_text or has_symmetric_valley):
            continue
        # Heavily prioritize the side that actually contains facing-page text boxes
        edge_bonus = 1.35 if reaches_edge else 1.0
        score = med_depth * edge_bonus * (3.0 + 0.65 * min(16, outer_boxes) if has_facing_text else 0.70)
        if score > best_score:
            best_score = score
            best_side = side
            best_line = (gx_top, gx_bot)

    # Second-chance OCR-gap side-gutter detector: catches tilted/low-contrast facing-page bleed
    # (e.g. bright neighbor page where optical V-valley was subtle) strictly when a clear cluster
    # of outer text boxes reaches the frame edge and is separated from main-page boxes by a gap.
    if text_boxes_norm:
        for side, (r0, r1) in (("right", (0.70, 0.94)), ("left", (0.06, 0.30))):
            if side == "right":
                edge_boxes = [b for b in text_boxes_norm if b[2] >= 0.96 and b[0] >= 0.72]
                if len(edge_boxes) < 4:
                    continue
                gx_cand_pts = [(0.5 * (b[1] + b[3]), b[0] - 0.012) for b in edge_boxes]
            else:
                edge_boxes = [b for b in text_boxes_norm if b[0] <= 0.04 and b[2] <= 0.28]
                if len(edge_boxes) < 4:
                    continue
                gx_cand_pts = [(0.5 * (b[1] + b[3]), b[2] + 0.012) for b in edge_boxes]

            # Ensure edge boxes span vertically and do NOT overlap wide body lines
            ey = np.asarray([p[0] for p in gx_cand_pts], dtype=np.float64)
            ex = np.asarray([p[1] for p in gx_cand_pts], dtype=np.float64)
            if float(np.ptp(ey)) < 0.16:
                continue
            coef_g = np.polyfit(ey, ex, 1)
            slope_g = float(np.clip(coef_g[0], -0.12, 0.12))
            xm_g = float(np.median(ex))
            ym_g = float(np.median(ey))
            gx_t_g = float(np.clip(xm_g + slope_g * (0.0 - ym_g), 0.04, 0.96))
            gx_b_g = float(np.clip(xm_g + slope_g * (1.0 - ym_g), 0.04, 0.96))
            if not (r0 <= 0.5 * (gx_t_g + gx_b_g) <= r1):
                continue

            # Confirm a genuine gap / separation: most main-page boxes stay strictly on the inside
            cross_g = 0
            inside_g = 0
            for b in text_boxes_norm:
                cy_b = 0.5 * (b[1] + b[3])
                gx_y = gx_t_g * (1.0 - cy_b) + gx_b_g * cy_b
                if b[0] + 0.012 < gx_y < b[2] - 0.012:
                    cross_g += 1
                elif (side == "right" and b[2] <= gx_y + 0.012) or (side == "left" and b[0] >= gx_y - 0.012):
                    inside_g += 1
            # Require very few crossing boxes and a real main page on the inside
            if inside_g >= max(6, int(len(text_boxes_norm) * 0.35)) and cross_g <= 2:
                ocr_score = 45.0 + 4.0 * min(20, len(edge_boxes))
                if best_side is None or (best_side != side and ocr_score > best_score):
                    # Verify the existing best_side actually had facing text before replacing
                    if best_side is None or best_score < 60.0:
                        best_side = side
                        best_line = (gx_t_g, gx_b_g)
                        best_score = ocr_score

    if best_side is None or best_line is None:
        return None, None, text_boxes_norm

    gx_t, gx_b = best_line
    filtered: list[tuple[float, float, float, float]] = []
    for box in text_boxes_norm:
        cx = 0.5 * (box[0] + box[2])
        cy = 0.5 * (box[1] + box[3])
        gx_y = gx_t * (1.0 - cy) + gx_b * cy
        if best_side == "right" and cx < gx_y - 0.005:
            filtered.append(box)
        elif best_side == "left" and cx > gx_y + 0.005:
            filtered.append(box)

    if text_boxes_norm and len(filtered) < max(3, int(len(text_boxes_norm) * 0.35)):
        return None, None, text_boxes_norm

    return best_side, best_line, filtered


# ─────────────────────────────────────────────────────────────────────────────
# 3. Inside-Out Top-Sheet Outer-Edge Solver (Immune to Thick Page Stacks & Tabs)
# ─────────────────────────────────────────────────────────────────────────────


def _solve_outer_side_line(
    small_bgr: np.ndarray,
    side: str,  # "left" | "right"
    paper_lab: tuple[float, float, float, float],
    finger_mask: np.ndarray,
    protected_boxes_norm: list[tuple[float, float, float, float]],
    x_search_bounds: tuple[float, float],
    y_active: tuple[float, float] = (0.10, 0.90),
) -> tuple[float, float, float]:
    """Find the FIRST vertically-consistent top-sheet outer edge line x(y) = m*y + b."""
    sh, sw = small_bgr.shape[:2]
    lab = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    gray = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    l_ch = lab[:, :, 0]
    a_ch = lab[:, :, 1] - 128.0
    b_ch = lab[:, :, 2] - 128.0
    lp, ap, bp, l_std = paper_lab

    # Erase thin dark printed characters before measuring fore-edge stack stripes so
    # printed text columns / checkboxes are never mistaken for paper-stack stripes!
    bg_gray = cv2.morphologyEx(gray.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 11))).astype(np.float32)
    gx_bg = cv2.Sobel(bg_gray, cv2.CV_32F, 1, 0, ksize=3)
    gx_raw = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    stripe_energy = cv2.GaussianBlur(np.abs(gx_bg), (7, 15), 0)

    delta_e = np.sqrt((0.7 * (l_ch - lp)) ** 2 + (1.3 * (a_ch - ap)) ** 2 + (1.3 * (b_ch - bp)) ** 2)

    xs_text: list[tuple[float, float]] = []
    for x0, y0, x1, y1 in protected_boxes_norm:
        cy = 0.5 * (y0 + y1)
        if y_active[0] - 0.06 <= cy <= y_active[1] + 0.06:
            xs_text.append((cy, x0 if side == "left" else x1))

    c0, c1 = int(sw * max(x_search_bounds[0], 0.25)), int(sw * min(x_search_bounds[1], 0.75))
    if c1 <= c0 + 8:
        c0, c1 = int(sw * 0.25), int(sw * 0.75)
    base_stripe = float(np.percentile(stripe_energy[int(sh * 0.15) : int(sh * 0.85), c0:c1], 40))
    stripe_thr = max(14.0, base_stripe * 2.4 + 6.0)

    is_bg_color = (delta_e > max(26.0, l_std * 2.5)) | (l_ch < lp - max(36.0, l_std * 3.0))
    is_stack_stripe = (stripe_energy > stripe_thr) & (l_ch < lp - 5.0)
    non_sheet = (is_bg_color | is_stack_stripe).astype(np.float32)
    non_sheet[finger_mask > 0] = 0.0

    step_edge = np.maximum(0.0, gx_raw) if side == "left" else np.maximum(0.0, -gx_raw)
    step_edge[finger_mask > 0] = 0.0

    y0_px = int(sh * y_active[0])
    y1_px = int(sh * y_active[1])
    ys_rows = np.linspace(y0_px, y1_px, 44).astype(int)

    lo_x = max(0, int(round(x_search_bounds[0] * (sw - 1))))
    hi_x = min(sw - 1, int(round(x_search_bounds[1] * (sw - 1))))

    if len(xs_text) >= 2:
        if side == "left":
            text_wall_norm = float(np.percentile([p[1] for p in xs_text], 1)) - 0.010
        else:
            text_wall_norm = float(np.percentile([p[1] for p in xs_text], 99)) + 0.010
    else:
        text_wall_norm = (x_search_bounds[0] + 0.7 * (x_search_bounds[1] - x_search_bounds[0])) if side == "left" else (x_search_bounds[0] + 0.3 * (x_search_bounds[1] - x_search_bounds[0]))

    wall_slope = 0.0
    if len(xs_text) >= 6:
        ty = np.array([p[0] for p in xs_text], dtype=np.float64)
        tx = np.array([p[1] for p in xs_text], dtype=np.float64)
        sel = (tx <= float(np.percentile(tx, 35)) + 0.02) if side == "left" else (tx >= float(np.percentile(tx, 65)) - 0.02)
        if int(np.sum(sel)) >= 4 and float(np.ptp(ty[sel])) > 0.20:
            c_w = np.polyfit(ty[sel], tx[sel], 1)
            wall_slope = float(np.clip(c_w[0], -0.10, 0.10))

    cand_pts: list[tuple[float, float, float]] = []
    win_out = max(4, int(sw * 0.012))
    win_in = max(4, int(sw * 0.012))

    for y in ys_rows:
        yn = float(y) / float(sh - 1)
        if np.mean(finger_mask[max(0, y - 3) : min(sh, y + 4), lo_x : hi_x + 1] > 0) > 0.35:
            continue

        row_ns = np.mean(non_sheet[max(0, y - 2) : min(sh, y + 3), :], axis=0)
        row_st = np.mean(step_edge[max(0, y - 2) : min(sh, y + 3), :], axis=0)
        row_l = np.mean(l_ch[max(0, y - 2) : min(sh, y + 3), :], axis=0)
        row_a = np.mean(a_ch[max(0, y - 2) : min(sh, y + 3), :], axis=0)
        row_b = np.mean(b_ch[max(0, y - 2) : min(sh, y + 3), :], axis=0)
        wall_x = int(round(np.clip(text_wall_norm + wall_slope * (yn - 0.5), 0.01, 0.99) * (sw - 1)))

        if side == "left":
            start_x = min(hi_x, wall_x)
            for x in range(start_x, max(lo_x, 2), -1):
                out_ns = float(np.mean(row_ns[max(0, x - win_out) : x]))
                in_ns = float(np.mean(row_ns[x : min(sw, x + win_in)]))
                edge_val = float(np.max(row_st[max(0, x - 2) : min(sw, x + 3)]))
                # Local [in vs out] LAB step contrast detects page outer edges even on pale/white desks
                in_l = float(np.mean(row_l[x : min(sw, x + win_in)]))
                out_l = float(np.mean(row_l[max(0, x - win_out) : x]))
                in_a = float(np.mean(row_a[x : min(sw, x + win_in)]))
                out_a = float(np.mean(row_a[max(0, x - win_out) : x]))
                in_b = float(np.mean(row_b[x : min(sw, x + win_in)]))
                out_b = float(np.mean(row_b[max(0, x - win_out) : x]))
                local_l_drop = in_l - out_l
                local_de = float(np.sqrt((0.8 * local_l_drop) ** 2 + (1.4 * (in_a - out_a)) ** 2 + (1.4 * (in_b - out_b)) ** 2))
                global_hit = out_ns >= 0.55 and in_ns <= 0.35 and (edge_val >= 14.0 or out_ns >= 0.80)
                local_hit = (
                    in_l >= max(110.0, lp - 48.0)
                    and edge_val >= 12.0
                    and (local_l_drop >= 14.0 or local_de >= 14.0)
                    and float(np.mean(finger_mask[max(0, y - 2) : min(sh, y + 3), max(0, x - win_out) : x] > 0)) < 0.25
                )
                if global_hit or local_hit:
                    s0, s1 = max(0, x - 3), min(sw, x + 4)
                    best_local = s0 + int(np.argmax(row_st[s0:s1]))
                    w_pt = min(3.0, 0.6 + edge_val / 35.0 + (out_ns if global_hit else min(1.0, local_de / 22.0)))
                    cand_pts.append((yn, float(best_local) / float(sw - 1), w_pt))
                    break
        else:
            start_x = max(lo_x, wall_x)
            for x in range(start_x, min(hi_x, sw - 2)):
                out_ns = float(np.mean(row_ns[x + 1 : min(sw, x + 1 + win_out)]))
                in_ns = float(np.mean(row_ns[max(0, x - win_in) : x + 1]))
                edge_val = float(np.max(row_st[max(0, x - 2) : min(sw, x + 3)]))
                in_l = float(np.mean(row_l[max(0, x - win_in) : x + 1]))
                out_l = float(np.mean(row_l[x + 1 : min(sw, x + 1 + win_out)]))
                in_a = float(np.mean(row_a[max(0, x - win_in) : x + 1]))
                out_a = float(np.mean(row_a[x + 1 : min(sw, x + 1 + win_out)]))
                in_b = float(np.mean(row_b[max(0, x - win_in) : x + 1]))
                out_b = float(np.mean(row_b[x + 1 : min(sw, x + 1 + win_out)]))
                local_l_drop = in_l - out_l
                local_de = float(np.sqrt((0.8 * local_l_drop) ** 2 + (1.4 * (in_a - out_a)) ** 2 + (1.4 * (in_b - out_b)) ** 2))
                global_hit = out_ns >= 0.55 and in_ns <= 0.35 and (edge_val >= 14.0 or out_ns >= 0.80)
                local_hit = (
                    in_l >= max(110.0, lp - 48.0)
                    and edge_val >= 12.0
                    and (local_l_drop >= 14.0 or local_de >= 14.0)
                    and float(np.mean(finger_mask[max(0, y - 2) : min(sh, y + 3), x + 1 : min(sw, x + 1 + win_out)] > 0)) < 0.25
                )
                if global_hit or local_hit:
                    s0, s1 = max(0, x - 3), min(sw, x + 4)
                    best_local = s0 + int(np.argmax(row_st[s0:s1]))
                    w_pt = min(3.0, 0.6 + edge_val / 35.0 + (out_ns if global_hit else min(1.0, local_de / 22.0)))
                    cand_pts.append((yn, float(best_local) / float(sw - 1), w_pt))
                    break

    if len(cand_pts) < 6:
        # Full-bleed paper fallback (e.g. synthetic test pages with no desk margin)
        x_def = float(np.clip(x_search_bounds[0] if side == "left" else x_search_bounds[1], 0.0, 1.0))
        return x_def, x_def, 0.35

    ya = np.array([p[0] for p in cand_pts], dtype=np.float64)
    xa = np.array([p[1] for p in cand_pts], dtype=np.float64)
    wa = np.array([p[2] for p in cand_pts], dtype=np.float64)

    n_p = len(ya)
    best_inliers = np.zeros(n_p, dtype=bool)
    best_score_r = -1.0
    tol = 0.012

    step_i = max(1, n_p // 18)
    for i in range(0, n_p, step_i):
        for j in range(i + 2, n_p, step_i):
            if abs(ya[j] - ya[i]) < 0.18:
                continue
            m = (xa[j] - xa[i]) / (ya[j] - ya[i])
            if abs(m) > 0.12:
                continue
            b = xa[i] - m * ya[i]
            resid = np.abs(xa - (m * ya + b))
            inl = resid <= tol
            slope_pen = 1.0 - min(0.35, abs(m - wall_slope) * 2.5)
            x_mid_cand = m * 0.5 + b
            inward_bonus = 1.0 + (0.08 * x_mid_cand if side == "left" else 0.08 * (1.0 - x_mid_cand))
            sc = float(np.sum(wa[inl])) * slope_pen * inward_bonus
            if sc > best_score_r:
                best_score_r = sc
                best_inliers = inl

    if int(np.sum(best_inliers)) >= 5:
        coef = np.polyfit(ya[best_inliers], xa[best_inliers], 1, w=np.sqrt(wa[best_inliers]))
    else:
        coef = np.polyfit(ya, xa, 1, w=np.sqrt(wa))

    slope = float(np.clip(coef[0], -0.12, 0.12))
    xm = float(np.median(xa[best_inliers])) if int(np.sum(best_inliers)) >= 5 else float(np.median(xa))
    ym = float(np.median(ya[best_inliers])) if int(np.sum(best_inliers)) >= 5 else float(np.median(ya))
    x_top = float(np.clip(xm + slope * (0.0 - ym), x_search_bounds[0], x_search_bounds[1]))
    x_bot = float(np.clip(xm + slope * (1.0 - ym), x_search_bounds[0], x_search_bounds[1]))

    # Hard protection wall: guarantee at least 1.0% margin outside ALL protected boxes (incl. □ and page numbers)
    margin_pad = 0.010
    if xs_text:
        for ty_b, tx_b in xs_text:
            x_line_at_y = x_top * (1.0 - ty_b) + x_bot * ty_b
            if side == "left" and x_line_at_y > tx_b - margin_pad:
                shift = (tx_b - margin_pad) - x_line_at_y
                x_top = max(0.0, x_top + shift)
                x_bot = max(0.0, x_bot + shift)
            elif side == "right" and x_line_at_y < tx_b + margin_pad:
                shift = (tx_b + margin_pad) - x_line_at_y
                x_top = min(1.0, x_top + shift)
                x_bot = min(1.0, x_bot + shift)

    inlier_ratio = float(np.sum(best_inliers)) / float(len(ys_rows))
    conf = float(np.clip(0.35 + 0.65 * inlier_ratio, 0.30, 0.98))
    return x_top, x_bot, conf


def _solve_outer_side_line_guided(
    small_bgr: np.ndarray,
    side: str,  # "left" | "right"
    paper_lab: tuple[float, float, float, float],
    finger_mask: np.ndarray,
    protected_boxes_norm: list[tuple[float, float, float, float]],
    x_search_bounds: tuple[float, float],
    *,
    uv_outer_line: Optional[tuple[float, float]] = None,
    gutter_line: Optional[tuple[float, float]] = None,
    y_active: tuple[float, float] = (0.10, 0.90),
    target_width_prior: Optional[float] = None,
    cache: Optional[_SmallWorkCache] = None,
) -> tuple[float, float, float]:
    """Global 2D line-energy optimizer for active top-sheet outer edge detection.

    Combines UVDoc outer corridor bounds with shadow-invariant illumination-normalized
    edge/crease/stack-stripe maps and local LAB contrast so thick fore-edge page stacks (小口),
    red/coral tabs, pale desks, and cast shadows never produce diagonal -0.09 slants or clip text.
    """
    sh, sw = small_bgr.shape[:2]
    if cache is not None:
        l_bg, a_bg, b_bg = cache.l_bg, cache.a_bg, cache.b_bg
        gx_norm, gx_raw = cache.gx_norm, cache.gx_raw
        crease_trough, stripe_norm = cache.crease_trough, cache.stripe_norm
    else:
        l_bg, a_bg, b_bg, l_norm = _compute_illumination_normalized_lab(small_bgr)
        gray = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gx_norm = cv2.Sobel(l_norm, cv2.CV_32F, 1, 0, ksize=3)
        k_hb = max(7, int(round(sw * 0.018)) | 1)
        h_blur = cv2.GaussianBlur(l_norm, (k_hb, 1), 0)
        crease_trough = np.maximum(0.0, h_blur - l_norm)
        gx_raw = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        bg_v = cv2.morphologyEx(gray.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 11))).astype(np.float32)
        illum_v = cv2.GaussianBlur(bg_v, (0, 0), sigmaX=max(18.0, 0.075 * float(min(sh, sw))))
        l_norm_v = np.clip(bg_v / np.maximum(illum_v, 30.0) * 195.0, 0.0, 255.0)
        stripe_norm = cv2.GaussianBlur(np.abs(cv2.Sobel(l_norm_v, cv2.CV_32F, 1, 0, ksize=3)), (5, 15), 0)

    _, ap, bp, _ = paper_lab
    fin_bool = finger_mask > 0
    step_norm = np.maximum(0.0, gx_norm) if side == "left" else np.maximum(0.0, -gx_norm)
    step_raw = np.maximum(0.0, gx_raw) if side == "left" else np.maximum(0.0, -gx_raw)

    seam_edge = (
        0.55 * np.clip(step_norm / 38.0, 0.0, 1.5)
        + 0.45 * np.clip(crease_trough / 18.0, 0.0, 1.5)
        + 0.35 * np.clip(step_raw / 45.0, 0.0, 1.2)
    )
    seam_edge[fin_bool] = 0.0
    seam_edge = cv2.GaussianBlur(seam_edge, (3, 5), 0)

    c0 = int(sw * max(x_search_bounds[0], 0.20))
    c1 = int(sw * min(x_search_bounds[1], 0.80))
    if c1 <= c0 + 8:
        c0, c1 = int(sw * 0.25), int(sw * 0.75)
    base_stripe = float(np.percentile(stripe_norm[int(sh * 0.15) : int(sh * 0.85), c0:c1], 40))
    stripe_thr = max(14.0, base_stripe * 2.4 + 6.0)
    is_stack_stripe = ((stripe_norm > stripe_thr) & (l_bg >= 48.0) & (~fin_bool)).astype(np.float32)

    is_dark_desk = (l_bg < 58.0).astype(np.float32)
    chroma_diff = np.hypot(a_bg - ap, b_bg - bp)
    is_colored_tab = ((chroma_diff > 20.0) & (~fin_bool)).astype(np.float32)
    is_stack_or_tab = np.clip(np.maximum(is_stack_stripe, is_colored_tab), 0.0, 1.0)
    is_non_sheet = np.clip(np.maximum(is_dark_desk, np.maximum(is_colored_tab, is_stack_stripe)), 0.0, 1.0)

    # Fast prefix-sum strip integrals along X for O(1) inside/outside band queries
    pad_out = max(4, int(round(sw * 0.018)))
    pad_in_d = max(4, int(round(sw * 0.022)))
    pad_in_s = max(4, int(round(sw * 0.020)))
    cs_ns = np.concatenate([np.zeros((sh, 1), dtype=np.float32), np.cumsum(is_non_sheet, axis=1)], axis=1)
    cs_dk = np.concatenate([np.zeros((sh, 1), dtype=np.float32), np.cumsum(is_dark_desk, axis=1)], axis=1)
    cs_st = np.concatenate([np.zeros((sh, 1), dtype=np.float32), np.cumsum(is_stack_or_tab, axis=1)], axis=1)
    cs_l = np.concatenate([np.zeros((sh, 1), dtype=np.float32), np.cumsum(l_bg, axis=1)], axis=1)
    cs_a = np.concatenate([np.zeros((sh, 1), dtype=np.float32), np.cumsum(a_bg, axis=1)], axis=1)
    cs_b = np.concatenate([np.zeros((sh, 1), dtype=np.float32), np.cumsum(b_bg, axis=1)], axis=1)

    # Collect protected outer text wall points
    xs_text: list[tuple[float, float]] = []
    for x0, y0, x1, y1 in protected_boxes_norm:
        cy = 0.5 * (y0 + y1)
        if y_active[0] - 0.05 <= cy <= y_active[1] + 0.05:
            xs_text.append((cy, x0 if side == "left" else x1))

    # Reference perspective slope blending outer text-column tilt and UVDoc outer edge.
    # Printed outer text columns are physically parallel to the active sheet edge, so when
    # UVDoc's outer edge slants away from the text column (e.g. desk-corner drift on IMG_5680),
    # trust the text-column tilt strongly.
    wall_slope_val: Optional[float] = None
    if len(xs_text) >= 6:
        ty = np.array([p[0] for p in xs_text], dtype=np.float64)
        tx = np.array([p[1] for p in xs_text], dtype=np.float64)
        sel = (tx <= float(np.percentile(tx, 35)) + 0.02) if side == "left" else (tx >= float(np.percentile(tx, 65)) - 0.02)
        if int(np.sum(sel)) >= 4 and float(np.ptp(ty[sel])) > 0.20:
            c_w = np.polyfit(ty[sel], tx[sel], 1)
            wall_slope_val = float(np.clip(c_w[0], -0.08, 0.08))
    uv_mid: Optional[float] = None
    uv_slope_val: Optional[float] = None
    if uv_outer_line is not None:
        uv_slope_val = float(np.clip(uv_outer_line[1] - uv_outer_line[0], -0.08, 0.08))
        uv_mid = 0.5 * (uv_outer_line[0] + uv_outer_line[1])
    if wall_slope_val is not None and uv_slope_val is not None:
        if abs(uv_slope_val - wall_slope_val) > 0.035:
            ref_slope = 0.80 * wall_slope_val + 0.20 * uv_slope_val
        else:
            ref_slope = 0.55 * wall_slope_val + 0.45 * uv_slope_val
    elif wall_slope_val is not None:
        ref_slope = wall_slope_val
    elif uv_slope_val is not None:
        ref_slope = uv_slope_val
    else:
        ref_slope = 0.0
    ref_slope = float(np.clip(ref_slope, -0.08, 0.08))

    # Build bounded corridor for x_mid (strictly protects text; prevents jumping past UVDoc onto desk)
    lo_b, hi_b = float(x_search_bounds[0]), float(x_search_bounds[1])
    if xs_text:
        if side == "left":
            wall_x_mid = float(min(tx_b - ref_slope * (ty_b - 0.5) for ty_b, tx_b in xs_text)) - 0.010
            corr_hi = float(np.clip(wall_x_mid, lo_b, hi_b))
            corr_lo = max(lo_b, (uv_mid - 0.012) if uv_mid is not None else lo_b)
            corr_lo = min(corr_lo, corr_hi)
            if (corr_hi - corr_lo) < 0.008:
                corr_lo = max(lo_b, corr_hi - 0.025)
        else:
            wall_x_mid = float(max(tx_b - ref_slope * (ty_b - 0.5) for ty_b, tx_b in xs_text)) + 0.010
            corr_lo = float(np.clip(wall_x_mid, lo_b, hi_b))
            corr_hi = min(hi_b, (uv_mid + 0.012) if uv_mid is not None else hi_b)
            corr_hi = max(corr_hi, corr_lo)
            if (corr_hi - corr_lo) < 0.008:
                corr_hi = min(hi_b, corr_lo + 0.025)
    else:
        if uv_mid is not None:
            if side == "left":
                corr_lo = max(lo_b, uv_mid - 0.012)
                corr_hi = min(hi_b, uv_mid + 0.095)
            else:
                corr_lo = max(lo_b, uv_mid - 0.095)
                corr_hi = min(hi_b, uv_mid + 0.012)
        else:
            corr_lo, corr_hi = lo_b, hi_b
        if corr_hi < corr_lo:
            corr_lo, corr_hi = min(lo_b, hi_b), max(lo_b, hi_b)

    n_x = int(np.clip(round((corr_hi - corr_lo) / 0.0038) + 1, 9, 64))
    x_mids = np.linspace(corr_lo, corr_hi, n_x, dtype=np.float32)
    slopes = np.clip(np.linspace(ref_slope - 0.05, ref_slope + 0.05, 11), -0.10, 0.10).astype(np.float32)
    ys_norm = np.linspace(float(y_active[0]), float(y_active[1]), 36, dtype=np.float32)
    ys_px = np.clip(np.round(ys_norm * float(sh - 1)).astype(np.int32), 0, sh - 1)

    gx_mid_val = 0.5 * (gutter_line[0] + gutter_line[1]) if gutter_line is not None else 0.5
    ty_arr = np.array([p[0] for p in xs_text], dtype=np.float32) if xs_text else np.empty(0, dtype=np.float32)
    tx_arr = np.array([p[1] for p in xs_text], dtype=np.float32) if xs_text else np.empty(0, dtype=np.float32)

    # Vectorize across all (x_mid, m) candidates: shape (N_cand, N_rows)
    XM, SL = np.meshgrid(x_mids, slopes, indexing="ij")
    xm_flat = XM.ravel()
    sl_flat = SL.ravel()
    x_lines = xm_flat[:, None] + sl_flat[:, None] * (ys_norm[None, :] - 0.5)  # (C, R)
    xs_px = np.clip(np.round(x_lines * float(sw - 1)).astype(np.int32), 0, sw - 1)
    y_idx = ys_px[None, :]  # (1, R)

    # Exclude finger-masked samples per row/col
    valid_mask = (~fin_bool[y_idx, xs_px]).astype(np.float32)
    valid_denom = np.maximum(1.0, np.sum(valid_mask, axis=1))

    seam_s = np.sum(seam_edge[y_idx, xs_px] * valid_mask, axis=1) / valid_denom

    if side == "left":
        out0 = np.clip(xs_px - pad_out, 0, sw)
        out1 = np.clip(xs_px, 0, sw)
        in_d0 = np.clip(xs_px, 0, sw)
        in_d1 = np.clip(xs_px + pad_in_d, 0, sw)
        in_s0 = np.clip(xs_px, 0, sw)
        in_s1 = np.clip(xs_px + pad_in_s, 0, sw)
    else:
        out0 = np.clip(xs_px + 1, 0, sw)
        out1 = np.clip(xs_px + 1 + pad_out, 0, sw)
        in_d0 = np.clip(xs_px + 1 - pad_in_d, 0, sw)
        in_d1 = np.clip(xs_px + 1, 0, sw)
        in_s0 = np.clip(xs_px + 1 - pad_in_s, 0, sw)
        in_s1 = np.clip(xs_px + 1, 0, sw)

    out_w = np.maximum(1.0, (out1 - out0).astype(np.float32))
    in_dw = np.maximum(1.0, (in_d1 - in_d0).astype(np.float32))
    in_sw = np.maximum(1.0, (in_s1 - in_s0).astype(np.float32))

    out_ns = (cs_ns[y_idx, out1] - cs_ns[y_idx, out0]) / out_w
    in_dk = (cs_dk[y_idx, in_d1] - cs_dk[y_idx, in_d0]) / in_dw
    in_st = (cs_st[y_idx, in_s1] - cs_st[y_idx, in_s0]) / in_sw

    out_l = (cs_l[y_idx, out1] - cs_l[y_idx, out0]) / out_w
    in_l = (cs_l[y_idx, in_s1] - cs_l[y_idx, in_s0]) / in_sw
    out_a = (cs_a[y_idx, out1] - cs_a[y_idx, out0]) / out_w
    in_a = (cs_a[y_idx, in_s1] - cs_a[y_idx, in_s0]) / in_sw
    out_b = (cs_b[y_idx, out1] - cs_b[y_idx, out0]) / out_w
    in_b = (cs_b[y_idx, in_s1] - cs_b[y_idx, in_s0]) / in_sw
    local_de = np.sqrt((0.8 * np.maximum(0.0, in_l - out_l)) ** 2 + (1.4 * (in_a - out_a)) ** 2 + (1.4 * (in_b - out_b)) ** 2)
    local_step_ev = np.clip((local_de - 8.0) / 18.0, 0.0, 1.0) * (in_l >= 70.0).astype(np.float32)

    out_ev = np.sum(np.maximum(out_ns, local_step_ev * 0.85) * valid_mask, axis=1) / valid_denom
    in_dk_m = np.sum(in_dk * valid_mask, axis=1) / valid_denom
    in_st_m = np.sum(in_st * valid_mask, axis=1) / valid_denom

    # Full-span interior stack & dark-desk barrier: integrate dark desk and stack/tab pixels
    # across the ENTIRE corridor between the protected text wall and the candidate outer line.
    # This stops a smooth white inner cover flap (袖) sitting OUTSIDE a fore-edge stack from
    # pulling the boundary past the stack onto the pitch-black desk edge!
    norm_unit = max(3.0, 0.006 * float(sw))
    if xs_text:
        wall_row_x = wall_x_mid + ref_slope * (ys_norm - 0.5)
        wall_row_px = np.clip(np.round(wall_row_x * float(sw - 1)).astype(np.int32), 0, sw - 1)[None, :]
        if side == "left":
            sp0 = np.minimum(xs_px, wall_row_px)
            sp1 = np.maximum(xs_px, wall_row_px)
        else:
            sp0 = np.minimum(wall_row_px, xs_px + 1)
            sp1 = np.maximum(wall_row_px, xs_px + 1)
        sp0 = np.clip(sp0, 0, sw)
        sp1 = np.clip(sp1, 0, sw)
        span_dk_px = np.clip((cs_dk[y_idx, sp1] - cs_dk[y_idx, sp0]) / norm_unit, 0.0, 4.0)
        span_st_px = np.clip((cs_st[y_idx, sp1] - cs_st[y_idx, sp0]) / norm_unit, 0.0, 4.0)
        span_dk_m = np.sum(span_dk_px * valid_mask, axis=1) / valid_denom
        span_st_m = np.sum(span_st_px * valid_mask, axis=1) / valid_denom
    else:
        span_dk_m = np.zeros_like(in_dk_m)
        span_st_m = np.zeros_like(in_st_m)

    scores = (
        1.40 * seam_s
        + 1.50 * out_ev
        - 3.20 * in_dk_m
        - 2.60 * in_st_m
        - 1.15 * span_dk_m
        - 0.85 * span_st_m
        - 0.60 * (((sl_flat - ref_slope) / 0.05) ** 2)
    )

    if target_width_prior is not None and target_width_prior > 0.15:
        w_cand = (gx_mid_val - xm_flat) if side == "left" else (xm_flat - gx_mid_val)
        scores = scores - 0.45 * (((w_cand - float(target_width_prior)) / 0.06) ** 2)

    # Hard protection constraint: reject any candidate line crossing protected OCR/ink boxes
    if ty_arr.size > 0:
        x_at_txt = xm_flat[:, None] + sl_flat[:, None] * (ty_arr[None, :] - 0.5)
        if side == "left":
            viol = np.any(x_at_txt > tx_arr[None, :] - 0.008, axis=1)
        else:
            viol = np.any(x_at_txt < tx_arr[None, :] + 0.008, axis=1)
        if not np.all(viol):
            scores = np.where(viol, -1e9, scores)

    best_idx = int(np.argmax(scores))
    best_xm = float(xm_flat[best_idx])
    best_sl = float(sl_flat[best_idx])
    best_seam = float(seam_s[best_idx])
    best_out = float(out_ev[best_idx])
    best_dk = float(in_dk_m[best_idx])

    # Local +-3px ridge refinement
    shifts: list[int] = []
    for y_n, y_p in zip(ys_norm, ys_px):
        xp = int(np.clip(round((best_xm + best_sl * (float(y_n) - 0.5)) * float(sw - 1)), 0, sw - 1))
        if fin_bool[y_p, xp]:
            continue
        s0, s1 = max(0, xp - 3), min(sw, xp + 4)
        if s1 > s0:
            pk = s0 + int(np.argmax(seam_edge[y_p, s0:s1]))
            if float(seam_edge[y_p, pk]) >= 0.25:
                shifts.append(pk - xp)
    if len(shifts) >= 5:
        med_shift = float(np.median(shifts)) / float(max(1, sw - 1))
        best_xm = float(np.clip(best_xm + med_shift, corr_lo, corr_hi))

    x_top = float(np.clip(best_xm - 0.5 * best_sl, lo_b, hi_b))
    x_bot = float(np.clip(best_xm + 0.5 * best_sl, lo_b, hi_b))

    # Final hard text-protection wall (guarantee >= 0.8% margin outside ALL protected boxes)
    margin_pad = 0.008
    if xs_text:
        for ty_b, tx_b in xs_text:
            xl_at = x_top * (1.0 - ty_b) + x_bot * ty_b
            if side == "left" and xl_at > tx_b - margin_pad:
                sh_x = (tx_b - margin_pad) - xl_at
                x_top = max(0.0, x_top + sh_x)
                x_bot = max(0.0, x_bot + sh_x)
            elif side == "right" and xl_at < tx_b + margin_pad:
                sh_x = (tx_b + margin_pad) - xl_at
                x_top = min(1.0, x_top + sh_x)
                x_bot = min(1.0, x_bot + sh_x)

    conf = float(np.clip(0.35 + 0.35 * min(1.0, best_seam) + 0.35 * best_out - 0.40 * best_dk, 0.30, 0.98))
    return x_top, x_bot, conf


# ─────────────────────────────────────────────────────────────────────────────
# 4. Column-Adaptive, Reachability-Gated Viterbi DP Top / Bottom Arch Tracker
# ─────────────────────────────────────────────────────────────────────────────


def _track_arch_curve_viterbi(
    small_bgr: np.ndarray,
    edge: str,  # "top" | "bottom"
    x_left_line: tuple[float, float],
    x_right_line: tuple[float, float],
    paper_lab: tuple[float, float, float, float],
    finger_mask: np.ndarray,
    protected_boxes_norm: list[tuple[float, float, float, float]],
    n_cols: int = 48,
    *,
    prior_y_curve: Optional[np.ndarray] = None,
    prior_band_frac: float = 0.048,
    cache: Optional[_SmallWorkCache] = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Vectorized Column-Adaptive Viterbi DP top/bottom curved paper edge tracker
    with shadow-invariant luminance and optional UVDoc prior search-band guidance."""
    sh, sw = small_bgr.shape[:2]
    if cache is not None:
        l_bg, a_bg, b_bg, l_norm = cache.l_bg, cache.a_bg, cache.b_bg, cache.l_norm
        gy = cache.gy_raw
    else:
        l_bg, a_bg, b_bg, l_norm = _compute_illumination_normalized_lab(small_bgr)
        gray = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)

    step_y = np.maximum(0.0, gy) if edge == "top" else np.maximum(0.0, -gy)

    if edge == "top":
        y_lo, y_hi = 0, int(sh * 0.34)
    else:
        y_lo, y_hi = int(sh * 0.66), sh - 1
    n_y = max(16, y_hi - y_lo + 1)

    y_ref = 0.08 if edge == "top" else 0.92
    xl = x_left_line[0] * (1.0 - y_ref) + x_left_line[1] * y_ref
    xr = x_right_line[0] * (1.0 - y_ref) + x_right_line[1] * y_ref
    pad_x = max(0.006, (xr - xl) * 0.018)
    xs_norm = np.linspace(xl + pad_x, xr - pad_x, n_cols, dtype=np.float64)

    # Vectorized per-column text protection limit
    text_limit_y = np.full(n_cols, y_hi if edge == "top" else y_lo, dtype=np.int32)
    for x0, y0, x1, y1 in protected_boxes_norm:
        cx = 0.5 * (x0 + x1)
        if cx < xl - 0.01 or cx > xr + 0.01:
            continue
        hit_cols = (xs_norm >= x0 - 0.025) & (xs_norm <= x1 + 0.025)
        if np.any(hit_cols):
            if edge == "top":
                lim_v = max(y_lo, int(y0 * sh) - 4)
                text_limit_y[hit_cols] = np.minimum(text_limit_y[hit_cols], lim_v)
            else:
                lim_v = min(y_hi, int(y1 * sh) + 4)
                text_limit_y[hit_cols] = np.maximum(text_limit_y[hit_cols], lim_v)

    band_px = max(12.0, float(sh) * float(prior_band_frac))
    prior_ys_px: Optional[np.ndarray] = None
    if prior_y_curve is not None and len(prior_y_curve) == n_cols:
        prior_ys_px = np.clip(np.asarray(prior_y_curve, dtype=np.float64) * float(sh - 1), 0.0, float(sh - 1))

    # 5-column horizontal box averages computed once, then sampled across all n_cols in O(1)
    ixs = np.clip(np.round(xs_norm * float(sw - 1)).astype(np.int32), 2, sw - 3)
    fin_f = (finger_mask > 0).astype(np.float32)
    cols_l = cv2.boxFilter(l_bg, -1, (5, 1), normalize=True)[:, ixs].T          # (C, sh)
    cols_ln = cv2.boxFilter(l_norm, -1, (5, 1), normalize=True)[:, ixs].T       # (C, sh)
    cols_a = cv2.boxFilter(a_bg, -1, (5, 1), normalize=True)[:, ixs].T          # (C, sh)
    cols_b = cv2.boxFilter(b_bg, -1, (5, 1), normalize=True)[:, ixs].T          # (C, sh)
    cols_step = cv2.boxFilter(step_y, -1, (5, 1), normalize=True)[:, ixs].T     # (C, sh)
    cols_fin = cv2.boxFilter(fin_f, -1, (5, 1), normalize=True)[:, ixs].T       # (C, sh)

    mid_y0, mid_y1 = int(sh * 0.25), int(sh * 0.75)
    ref_l = np.maximum(70.0, np.percentile(cols_l[:, mid_y0:mid_y1], 65, axis=1))[:, None]
    ref_a = np.median(cols_a[:, mid_y0:mid_y1], axis=1)[:, None]
    ref_b = np.median(cols_b[:, mid_y0:mid_y1], axis=1)[:, None]

    l_drop = np.maximum(0.0, ref_l - cols_l)
    c_shift = np.hypot(cols_a - ref_a, cols_b - ref_b)
    dist_col = np.sqrt((0.85 * l_drop) ** 2 + (1.35 * c_shift) ** 2)
    tol_col = np.maximum(24.0, ref_l * 0.24)
    col_pap = np.clip(1.0 - dist_col / tol_col, 0.0, 1.0)
    shadowed_paper = (cols_l >= 52.0) & (cols_ln >= 158.0) & (c_shift <= 22.0)
    col_pap = np.where(shadowed_paper, np.maximum(col_pap, 0.78), col_pap)
    col_pap = np.where(cols_l < 48.0, 0.0, col_pap).astype(np.float32)
    col_bg = (1.0 - col_pap).astype(np.float32)

    # Prefix sums along Y across ALL columns simultaneously
    win_v = max(5, int(sh * 0.018))
    cs_pap = np.concatenate([np.zeros((n_cols, 1), dtype=np.float32), np.cumsum(col_pap, axis=1)], axis=1)
    cs_bg = np.concatenate([np.zeros((n_cols, 1), dtype=np.float32), np.cumsum(col_bg, axis=1)], axis=1)

    ys_arr = np.arange(y_lo, y_hi + 1, dtype=np.int32)
    ya0 = np.maximum(0, ys_arr - win_v)
    ya1 = ys_arr
    yb0 = ys_arr + 1
    yb1 = np.minimum(sh, ys_arr + 1 + win_v)
    wa = np.maximum(1, ya1 - ya0).astype(np.float32)[None, :]
    wb = np.maximum(1, yb1 - yb0).astype(np.float32)[None, :]

    if edge == "top":
        out_bg = np.where((ya1 > ya0)[None, :], (cs_bg[:, ya1] - cs_bg[:, ya0]) / wa, 0.12)
        in_pap = np.where((yb1 > yb0)[None, :], (cs_pap[:, yb1] - cs_pap[:, yb0]) / wb, 0.0)
    else:
        in_pap = np.where((ya1 > ya0)[None, :], (cs_pap[:, ya1] - cs_pap[:, ya0]) / wa, 0.0)
        out_bg = np.where((yb1 > yb0)[None, :], (cs_bg[:, yb1] - cs_bg[:, yb0]) / wb, 0.12)

    edge_term = np.minimum(1.5, cols_step[:, ys_arr] / 40.0)
    unary = (1.35 * (out_bg * in_pap) + 0.85 * edge_term).astype(np.float32)

    # Gentle bias away from landing inside pitch-black desk rim (locks curve onto white paper edge)
    unary = np.where(cols_l[:, ys_arr] < 55.0, unary - 0.35, unary)

    # Shadow-safe reachability barrier per column (tiny 1D scan along n_cols=36)
    dark_mat_thr = (np.minimum(52.0, ref_l[:, 0] * 0.32) if prior_ys_px is not None else np.minimum(58.0, ref_l[:, 0] * 0.34))
    barrier_y = np.full(n_cols, 0 if edge == "top" else (sh - 1), dtype=np.int32)
    for ci in range(n_cols):
        thr_c = float(dark_mat_thr[ci])
        is_dark_walk = (cols_fin[ci] <= 0.3) & (cols_l[ci] < thr_c)
        streak = 0
        if edge == "top":
            start_walk = min(int(sh * 0.22), int(text_limit_y[ci]))
            if prior_ys_px is not None:
                start_walk = min(start_walk, int(max(0.0, prior_ys_px[ci] - 0.5 * band_px)))
            for yw in range(start_walk, -1, -1):
                if is_dark_walk[yw]:
                    streak += 1
                    if streak >= 6:
                        barrier_y[ci] = min(start_walk, yw + 5)
                        break
                else:
                    streak = 0
        else:
            start_walk = max(int(sh * 0.78), int(text_limit_y[ci]))
            if prior_ys_px is not None:
                start_walk = max(start_walk, int(min(float(sh - 1), prior_ys_px[ci] + 0.5 * band_px)))
            for yw in range(start_walk, sh):
                if is_dark_walk[yw]:
                    streak += 1
                    if streak >= 6:
                        barrier_y[ci] = max(start_walk, yw - 5)
                        break
                else:
                    streak = 0

    ys_2d = ys_arr[None, :]  # (1, n_y)
    # Apply finger neutral override
    unary = np.where(cols_fin[:, ys_arr] > 0.3, 0.0, unary)
    # Apply text-protection wall & reachability barrier
    if edge == "top":
        unary = np.where(ys_2d > text_limit_y[:, None], unary - 8.0, unary)
        unary = np.where(ys_2d < (barrier_y[:, None] - 2), unary - 10.0, unary)
    else:
        unary = np.where(ys_2d < text_limit_y[:, None], unary - 8.0, unary)
        unary = np.where(ys_2d > (barrier_y[:, None] + 2), unary - 10.0, unary)

    if prior_ys_px is not None:
        py_col = prior_ys_px[:, None].astype(np.float32)
        unary = unary - 0.45 * (((ys_2d.astype(np.float32) - py_col) / max(8.0, float(band_px))) ** 2)
        band_lo = np.maximum(y_lo, np.floor(prior_ys_px - band_px)).astype(np.int32)
        band_hi = np.minimum(y_hi, np.ceil(prior_ys_px + band_px)).astype(np.int32)
        if edge == "top":
            band_lo = np.minimum(band_lo, text_limit_y)
        else:
            band_hi = np.maximum(band_hi, text_limit_y)
        out_of_band = (ys_2d < band_lo[:, None]) | (ys_2d > band_hi[:, None])
        unary = np.where(out_of_band, -12.0, unary)

    # Vectorized Viterbi forward pass via sliding_window_view (zero inner Python loop!)
    max_step = max(3, int(sh * 0.015))
    dp = np.full((n_cols, n_y), -1e9, dtype=np.float32)
    back = np.zeros((n_cols, n_y), dtype=np.int32)
    dp[0] = unary[0]

    offsets = np.arange(-max_step, max_step + 1, dtype=np.float32)
    trans_pen = (0.055 * (offsets ** 2)).astype(np.float32)[None, :]
    y_arange = np.arange(n_y, dtype=np.int32)

    for ci in range(1, n_cols):
        padded = np.pad(dp[ci - 1], max_step, mode="constant", constant_values=-1e9)
        windows = np.lib.stride_tricks.sliding_window_view(padded, 2 * max_step + 1)
        cand = windows - trans_pen
        bi = np.argmax(cand, axis=1)
        dp[ci] = cand[y_arange, bi] + unary[ci]
        back[ci] = np.clip(y_arange - max_step + bi, 0, n_y - 1)

    path_yi = np.zeros(n_cols, dtype=np.int32)
    path_yi[-1] = int(np.argmax(dp[-1]))
    for ci in range(n_cols - 2, -1, -1):
        path_yi[ci] = back[ci + 1, path_yi[ci + 1]]

    ys_px = (y_lo + path_yi).astype(np.float64)
    ys_norm = ys_px / float(max(1, sh - 1))

    ys_pad = np.pad(ys_norm, 2, mode="edge")
    ys_smooth = np.median(np.stack([ys_pad[i : i + n_cols] for i in range(5)], axis=0), axis=0)

    mean_u = float(np.mean(np.maximum(0.0, unary[np.arange(n_cols), path_yi])))
    conf = float(np.clip(mean_u / 1.35, 0.25, 0.98))
    return xs_norm, ys_smooth, conf


def _fit_six_points_from_arch_curves(
    x_left: tuple[float, float],
    x_right: tuple[float, float],
    top_xs: np.ndarray,
    top_ys: np.ndarray,
    bot_xs: np.ndarray,
    bot_ys: np.ndarray,
) -> list[list[float]]:
    """Convert tracked top/bottom DP curves + left/right lines into 6 C¹ asymmetric control points
    [TL, TM, TR, BL, BM, BR] WITHOUT symmetric quadratic overshoot at the spine corners."""

    def _fit_one_arch(xs: np.ndarray, ys: np.ndarray, xl_line: tuple[float, float], xr_line: tuple[float, float], is_top: bool):
        # Anchor endpoints directly to the tracked DP curve's outer 4 samples (no quadratic overshoot into black desk!)
        y0_emp = float(np.median(ys[:4]))
        y2_emp = float(np.median(ys[-4:]))
        if is_top:
            y0 = float(np.clip(y0_emp, 0.0, 0.46))
            y2 = float(np.clip(y2_emp, 0.0, 0.46))
        else:
            y0 = float(np.clip(y0_emp, 0.54, 1.0))
            y2 = float(np.clip(y2_emp, 0.54, 1.0))

        x0 = float(np.clip(xl_line[0] * (1.0 - y0) + xl_line[1] * y0, 0.0, 0.96))
        x2 = float(np.clip(xr_line[0] * (1.0 - y2) + xr_line[1] * y2, x0 + 0.12, 1.0))

        # Place midpoint handle at the true peak chord deviation along [16%, 84%]
        u_grid = np.linspace(0.16, 0.84, 35)
        x_grid = (1.0 - u_grid) * x0 + u_grid * x2
        y_chord = (1.0 - u_grid) * y0 + u_grid * y2
        y_curve = np.interp(x_grid, xs, ys)
        # Light Gaussian-like moving average over y_curve
        k_avg = np.array([0.15, 0.25, 0.20, 0.25, 0.15])
        y_pad = np.pad(y_curve, 2, mode="edge")
        y_smooth = np.convolve(y_pad, k_avg, mode="valid")

        dev = np.abs(y_smooth - y_chord)
        bi = int(np.argmax(dev))
        xm = float(x_grid[bi])
        sag = float(np.clip(float(y_smooth[bi] - y_chord[bi]), -0.11, 0.11))
        ym = float(np.clip(float(y_chord[bi]) + sag, 0.0, 1.0))
        return [round(x0, 5), round(y0, 5)], [round(xm, 5), round(ym, 5)], [round(x2, 5), round(y2, 5)]

    tl, tm, tr = _fit_one_arch(top_xs, top_ys, x_left, x_right, is_top=True)
    bl, bm, br = _fit_one_arch(bot_xs, bot_ys, x_left, x_right, is_top=False)
    return [tl, tm, tr, bl, bm, br]


def _apply_text_containment_guard(
    six_pts: list[list[float]],
    protected_boxes_norm: list[tuple[float, float, float, float]],
    pad_y: float = 0.010,
    pad_x: float = 0.008,
    binding_side: str = "auto",
) -> list[list[float]]:
    """Ensure every protected text/ink box lies safely inside the 6-point curved polygon
    in both Y (top/bottom arches) and X (non-spine outer margin)."""
    if not protected_boxes_norm:
        return six_pts
    pts = [list(p) for p in six_pts]
    tl, tm, tr, bl, bm, br = pts
    bs = (binding_side or "auto").lower().strip()

    # Non-spine outer X-edge containment guard (prevents clipping narrow margin symbols/text)
    max_left_push = 0.0
    max_right_push = 0.0
    for x0, y0, x1, y1 in protected_boxes_norm:
        cy = 0.5 * (y0 + y1)
        xl_at = tl[0] * (1.0 - cy) + bl[0] * cy
        xr_at = tr[0] * (1.0 - cy) + br[0] * cy
        if bs != "left" and x0 >= 0.0 and x0 - pad_x < xl_at:
            max_left_push = max(max_left_push, xl_at - (x0 - pad_x))
        if bs != "right" and x1 <= 1.0 and x1 + pad_x > xr_at:
            max_right_push = max(max_right_push, (x1 + pad_x) - xr_at)

    if max_left_push > 0.0:
        push_l = min(0.06, max_left_push)
        pts[0][0] = round(max(0.0, pts[0][0] - push_l), 5)
        pts[3][0] = round(max(0.0, pts[3][0] - push_l), 5)
    if max_right_push > 0.0:
        push_r = min(0.06, max_right_push)
        pts[2][0] = round(min(1.0, pts[2][0] + push_r), 5)
        pts[5][0] = round(min(1.0, pts[5][0] + push_r), 5)

    tl, tm, tr, bl, bm, br = pts
    x_min = min(tl[0], bl[0])
    x_max = max(tr[0], br[0])

    # Keep midpoint X strictly inside [left, right] after any X expansion
    pts[1][0] = round(float(np.clip(pts[1][0], pts[0][0] + 0.12 * max(0.05, pts[2][0] - pts[0][0]), pts[2][0] - 0.12 * max(0.05, pts[2][0] - pts[0][0]))), 5)
    pts[4][0] = round(float(np.clip(pts[4][0], pts[3][0] + 0.12 * max(0.05, pts[5][0] - pts[3][0]), pts[5][0] - 0.12 * max(0.05, pts[5][0] - pts[3][0]))), 5)

    def _eval_y_piecewise(p0: list[float], pm: list[float], p2: list[float], x: float) -> float:
        if x <= pm[0]:
            t = float(np.clip((x - p0[0]) / max(1e-5, pm[0] - p0[0]), 0.0, 1.0))
            return p0[1] * (1.0 - t) + pm[1] * t
        t = float(np.clip((x - pm[0]) / max(1e-5, p2[0] - pm[0]), 0.0, 1.0))
        return pm[1] * (1.0 - t) + p2[1] * t

    max_top_push = 0.0
    max_bot_push = 0.0
    for x0, y0, x1, y1 in protected_boxes_norm:
        cx = 0.5 * (x0 + x1)
        if cx < x_min - 0.005 or cx > x_max + 0.005:
            continue
        yt_at = _eval_y_piecewise(tl, tm, tr, cx)
        yb_at = _eval_y_piecewise(bl, bm, br, cx)
        if y0 - pad_y < yt_at:
            max_top_push = max(max_top_push, yt_at - (y0 - pad_y))
        if y1 + pad_y > yb_at:
            max_bot_push = max(max_bot_push, (y1 + pad_y) - yb_at)

    if max_top_push > 0.0:
        push = min(0.055, max_top_push)
        for idx in (0, 1, 2):
            pts[idx][1] = round(max(0.0, pts[idx][1] - push), 5)
    if max_bot_push > 0.0:
        push = min(0.055, max_bot_push)
        for idx in (3, 4, 5):
            pts[idx][1] = round(min(1.0, pts[idx][1] + push), 5)
    return pts


# ─────────────────────────────────────────────────────────────────────────────
# 5. Public Entrypoints: Unified Single-Page & Spread Boundary Detectors
# ─────────────────────────────────────────────────────────────────────────────


def detect_single_page_six_points(
    bgr: np.ndarray,
    *,
    binding_side: str = "auto",
    text_boxes_norm: Optional[list[tuple[float, float, float, float]]] = None,
    work_max_dim: int = 960,
) -> BoundaryDetectionResult:
    """Detect accurate 6-point curved physical boundaries for a single book page.

    Uses a true Deep-Learning + Physics hybrid:
      1. Stage 1 (DL Global Prior): UVDoc_grid.onnx on CoreML/ANE (~12ms) predicts a stable
         global 6-point page surface immune to bright/wood desks and complex lighting.
      2. Stage 2a (Strict Side-Gutter Lock): detects partial facing-page bleed (requiring
         facing OCR text or symmetric spine valley) and tightens the spine edge strictly
         to the true gutter seam so facing-page text never leaks in.
      3. Stage 2b (OCR Text-Containment Guard): guarantees all active-page OCR text boxes
         (including bottom page numbers like '- 4 -' or '100') stay safely inside the 6-pt boundary.
    """
    from .uvdoc_dewarper import (
        UVDOC_IN_H,
        UVDOC_IN_W,
        _fit_asym_6pt_from_uvdoc,
        _six_points_norm_from_px,
        get_uvdoc_session,
    )

    h, w = bgr.shape[:2]
    scale = min(1.0, float(work_max_dim) / float(max(h, w)))
    small = (
        cv2.resize(bgr, (max(32, int(round(w * scale))), max(32, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
        if scale < 1.0
        else bgr
    )

    ocr_boxes = text_boxes_norm if text_boxes_norm is not None else detect_text_boxes_vision(bgr)
    paper_lab = _estimate_paper_lab(small, ocr_boxes)

    # Step 1: Strict side-gutter detection (blocks facing-page bleed without mistaking bright desk for spine)
    detected_bs, side_gutter, main_ocr_boxes = _detect_single_page_side_gutter(small, ocr_boxes, paper_lab)
    eff_bs = detected_bs if detected_bs is not None else binding_side

    # Step 2: Run UVDoc_grid.onnx (~12ms on CoreML) for globally stable 6-point paper prior
    uv_six_norm: Optional[list[list[float]]] = None
    try:
        sess, input_name, _ = get_uvdoc_session()
        stride_y = max(1, h // (UVDOC_IN_H * 2))
        stride_x = max(1, w // (UVDOC_IN_W * 2))
        dec = bgr[::stride_y, ::stride_x] if (stride_y > 1 or stride_x > 1) else bgr
        uv_small = cv2.resize(dec, (UVDOC_IN_W, UVDOC_IN_H), interpolation=cv2.INTER_AREA)
        uv_rgb = cv2.cvtColor(uv_small, cv2.COLOR_BGR2RGB)
        inp = np.transpose(uv_rgb.astype(np.float32) * (1.0 / 255.0), (2, 0, 1))[None, ...]
        grid = sess.run(None, {input_name: inp})[0]
        raw_hw2 = np.transpose(grid[0], (1, 2, 0)).astype(np.float32)
        six_px, _ = _fit_asym_6pt_from_uvdoc(raw_hw2, w, h)
        uv_six_norm, _ = _six_points_norm_from_px(six_px, w, h)
    except Exception:
        uv_six_norm = None

    if uv_six_norm is not None:
        pts = [list(p) for p in uv_six_norm]

        # Tighten the spine edge strictly to the detected side-gutter seam so facing-page text never bleeds in
        if detected_bs == "right" and side_gutter is not None:
            gx_t, gx_b = side_gutter
            yt, yb = pts[2][1], pts[5][1]
            gx_at_top = gx_t * (1.0 - yt) + gx_b * yt
            gx_at_bot = gx_t * (1.0 - yb) + gx_b * yb
            # Only tighten inward (or snap within ±12% of UVDoc right edge)
            if abs(pts[2][0] - gx_at_top) <= 0.16 or pts[2][0] > gx_at_top:
                pts[2][0] = round(float(np.clip(gx_at_top - 0.004, pts[0][0] + 0.35, 0.99)), 5)
            if abs(pts[5][0] - gx_at_bot) <= 0.16 or pts[5][0] > gx_at_bot:
                pts[5][0] = round(float(np.clip(gx_at_bot - 0.004, pts[3][0] + 0.35, 0.99)), 5)
            pts[1][0] = round(float(np.clip(pts[1][0], pts[0][0] + 0.15 * (pts[2][0] - pts[0][0]), pts[2][0] - 0.15 * (pts[2][0] - pts[0][0]))), 5)
            pts[4][0] = round(float(np.clip(pts[4][0], pts[3][0] + 0.15 * (pts[5][0] - pts[3][0]), pts[5][0] - 0.15 * (pts[5][0] - pts[3][0]))), 5)
        elif detected_bs == "left" and side_gutter is not None:
            gx_t, gx_b = side_gutter
            yt, yb = pts[0][1], pts[3][1]
            gx_at_top = gx_t * (1.0 - yt) + gx_b * yt
            gx_at_bot = gx_t * (1.0 - yb) + gx_b * yb
            if abs(pts[0][0] - gx_at_top) <= 0.16 or pts[0][0] < gx_at_top:
                pts[0][0] = round(float(np.clip(gx_at_top + 0.004, 0.01, pts[2][0] - 0.35)), 5)
            if abs(pts[3][0] - gx_at_bot) <= 0.16 or pts[3][0] < gx_at_bot:
                pts[3][0] = round(float(np.clip(gx_at_bot + 0.004, 0.01, pts[5][0] - 0.35)), 5)
            pts[1][0] = round(float(np.clip(pts[1][0], pts[0][0] + 0.15 * (pts[2][0] - pts[0][0]), pts[2][0] - 0.15 * (pts[2][0] - pts[0][0]))), 5)
            pts[4][0] = round(float(np.clip(pts[4][0], pts[3][0] + 0.15 * (pts[5][0] - pts[3][0]), pts[5][0] - 0.15 * (pts[5][0] - pts[3][0]))), 5)

        # If side_gutter was not explicitly locked, check whether UVDoc itself cleanly excluded
        # partial facing-page bleed touching the left/right frame edge. That identifies the true
        # binding_side and prevents facing-page OCR boxes from inflating the X containment guard.
        if detected_bs is None and main_ocr_boxes:
            right_edge_outside = [
                b for b in main_ocr_boxes
                if b[0] >= max(pts[2][0], pts[5][0]) - 0.002 and b[2] >= 0.94
            ]
            left_edge_outside = [
                b for b in main_ocr_boxes
                if b[2] <= min(pts[0][0], pts[3][0]) + 0.002 and b[0] <= 0.06
            ]
            if len(right_edge_outside) >= 4 and len(right_edge_outside) > len(left_edge_outside):
                eff_bs = "right"
                main_ocr_boxes = [b for b in main_ocr_boxes if b not in right_edge_outside]
                side_gutter = (pts[2][0], pts[5][0])
            elif len(left_edge_outside) >= 4:
                eff_bs = "left"
                main_ocr_boxes = [b for b in main_ocr_boxes if b not in left_edge_outside]
                side_gutter = (pts[0][0], pts[3][0])

        # Reject embossed desk-pouch / dark-mat OCR false positives before applying containment guard
        single_sheet = _build_connected_paper_sheet_mask(small, paper_lab)
        main_ocr_boxes = _filter_ocr_boxes_on_sheet(small, main_ocr_boxes, single_sheet, paper_lab)

        # Guarantee all active-page OCR boxes (incl. bottom page numbers & outer margins) stay safely inside the boundary
        pts = _apply_text_containment_guard(pts, main_ocr_boxes, pad_y=0.014, pad_x=0.008, binding_side=eff_bs)
        conf = 0.90 if side_gutter is not None else 0.86
        return BoundaryDetectionResult(
            layout="single",
            six_points_norm=pts,
            confidence=conf,
            binding_side=eff_bs,
            gutter_line_norm=side_gutter,
            text_boxes_norm=main_ocr_boxes,
            debug_info={
                "backend": "uvdoc_hybrid",
                "side_gutter": side_gutter,
                "detected_binding_side": detected_bs,
                "main_boxes_count": len(main_ocr_boxes),
                "all_boxes_count": len(ocr_boxes),
            },
        )

    # Pure classical fallback only if UVDoc session is unavailable
    finger_mask = _detect_finger_mask_small(small, (paper_lab[0], paper_lab[1], paper_lab[2]))
    x_active = (0.0, 1.0)
    xr_cal = (0.20, 0.80)
    if side_gutter is not None:
        gx_m = 0.5 * (side_gutter[0] + side_gutter[1])
        if detected_bs == "right":
            x_active = (0.0, gx_m - 0.004)
            xr_cal = (0.12, max(0.30, gx_m - 0.05))
        else:
            x_active = (gx_m + 0.004, 1.0)
            xr_cal = (min(0.70, gx_m + 0.05), 0.88)
        paper_lab = _estimate_paper_lab(small, main_ocr_boxes, x_range=xr_cal)

    sheet_mask = _build_connected_paper_sheet_mask(small, paper_lab, seed_x_range=xr_cal)
    protected_boxes = _augment_boxes_with_connected_ink(
        small, main_ocr_boxes, sheet_mask, x_bounds=x_active, paper_lab=paper_lab
    )

    if detected_bs == "left" and side_gutter is not None:
        x_left, c_left = side_gutter, 0.92
    else:
        max_l = (0.5 * (side_gutter[0] + side_gutter[1]) - 0.20) if (detected_bs == "right" and side_gutter) else 0.45
        xl_t, xl_b, c_left = _solve_outer_side_line(small, "left", paper_lab, finger_mask, protected_boxes, (0.0, max(0.25, max_l)))
        x_left = (xl_t, xl_b)

    if detected_bs == "right" and side_gutter is not None:
        x_right, c_right = side_gutter, 0.92
    else:
        min_r = (0.5 * (side_gutter[0] + side_gutter[1]) + 0.20) if (detected_bs == "left" and side_gutter) else 0.55
        xr_t, xr_b, c_right = _solve_outer_side_line(small, "right", paper_lab, finger_mask, protected_boxes, (min(0.75, min_r), 1.0))
        x_right = (xr_t, xr_b)

    tx, ty, c_top = _track_arch_curve_viterbi(small, "top", x_left, x_right, paper_lab, finger_mask, protected_boxes)
    bx, by, c_bot = _track_arch_curve_viterbi(small, "bottom", x_left, x_right, paper_lab, finger_mask, protected_boxes)
    six_pts = _apply_text_containment_guard(_fit_six_points_from_arch_curves(x_left, x_right, tx, ty, bx, by), protected_boxes)
    conf = float(np.clip(0.25 * c_left + 0.25 * c_right + 0.25 * c_top + 0.25 * c_bot, 0.0, 1.0))

    return BoundaryDetectionResult(
        layout="single",
        six_points_norm=six_pts,
        confidence=round(conf, 4),
        binding_side=eff_bs,
        gutter_line_norm=side_gutter,
        text_boxes_norm=main_ocr_boxes,
        debug_info={
            "backend": "classical_fallback",
            "c_left": round(c_left, 3),
            "c_right": round(c_right, 3),
            "c_top": round(c_top, 3),
            "c_bot": round(c_bot, 3),
            "side_gutter": side_gutter,
            "detected_binding_side": detected_bs,
        },
    )


def detect_spread_ten_points_v2(
    bgr: np.ndarray,
    *,
    book_prior: Optional[dict[str, Any]] = None,
    text_boxes_norm: Optional[list[tuple[float, float, float, float]]] = None,
    work_max_dim: int = 640,
) -> BoundaryDetectionResult:
    """Detect accurate 10-point curved boundaries AND ready-to-dewarp left/right half boundaries
    in ONE pass on the uncorrupted upright 2-page spread image."""
    from concurrent.futures import ThreadPoolExecutor
    from .aglaia_plugins.physical_paper_detector import detect_spread_gutter_line

    h, w = bgr.shape[:2]
    scale = min(1.0, float(work_max_dim) / float(max(h, w)))
    small = (
        cv2.resize(bgr, (max(32, int(round(w * scale))), max(32, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
        if scale < 1.0
        else bgr
    )

    # Overlap Vision OCR (ANE on macOS) with shared CPU feature-cache construction
    if text_boxes_norm is None:
        if sys.platform == "darwin":
            with ThreadPoolExecutor(max_workers=1) as ex:
                ocr_fut = ex.submit(detect_text_boxes_vision, bgr, max_dim=1120)
                work_cache = _build_small_work_cache(small)
                ocr_boxes = ocr_fut.result()
        else:
            work_cache = _build_small_work_cache(small)
            ocr_boxes = []
    else:
        work_cache = _build_small_work_cache(small)
        ocr_boxes = text_boxes_norm

    gx_top, gx_bot, g_conf = detect_spread_gutter_line(bgr, ocr_boxes_norm=ocr_boxes)

    # Regularize gutter early with book_prior if gutter confidence is weak
    if isinstance(book_prior, dict) and book_prior:
        p_gt = book_prior.get("gutter_x_top")
        p_gb = book_prior.get("gutter_x_bot")
        if isinstance(p_gt, (int, float)) and isinstance(p_gb, (int, float)) and g_conf < 0.65:
            pull_g = float(np.clip(0.50 - 0.40 * g_conf, 0.10, 0.50))
            if abs(gx_top - float(p_gt)) > 0.08:
                gx_top = float(np.clip((1.0 - pull_g) * gx_top + pull_g * float(p_gt), 0.35, 0.65))
                gx_bot = float(np.clip((1.0 - pull_g) * gx_bot + pull_g * float(p_gb), 0.35, 0.65))

    gutter_line = (gx_top, gx_bot)
    gx_mid = 0.5 * (gx_top + gx_bot)

    # Stage 1 (DL Global Prior): Run UVDoc_grid.onnx on overlapping left/right spread halves (~12ms each)
    uv_l6, uv_r6 = _predict_uvdoc_spread_halves(bgr, gx_top, gx_bot)

    left_ocr = [
        b for b in ocr_boxes if 0.5 * (b[0] + b[2]) < (gx_top * (1.0 - 0.5 * (b[1] + b[3])) + gx_bot * (0.5 * (b[1] + b[3])))
    ]
    right_ocr = [
        b for b in ocr_boxes if 0.5 * (b[0] + b[2]) >= (gx_top * (1.0 - 0.5 * (b[1] + b[3])) + gx_bot * (0.5 * (b[1] + b[3])))
    ]

    xr_l_seed = (0.12, max(0.25, gx_mid - 0.05))
    xr_r_seed = (min(0.75, gx_mid + 0.05), 0.88)
    paper_lab_l = _estimate_paper_lab(small, left_ocr, x_range=xr_l_seed, cache=work_cache)
    paper_lab_r = _estimate_paper_lab(small, right_ocr, x_range=xr_r_seed, cache=work_cache)
    paper_lab_avg = tuple(0.5 * (paper_lab_l[i] + paper_lab_r[i]) for i in range(4))
    finger_mask = _detect_finger_mask_small(small, (paper_lab_avg[0], paper_lab_avg[1], paper_lab_avg[2]))

    # Augment left & right protected boxes with shadow-invariant connected-paper ink (protects □ & page numbers!)
    # First strip any OCR false positives read off dark desk mats / embossed book pouches outside the paper sheet.
    sheet_l = _build_connected_paper_sheet_mask(small, paper_lab_l, seed_x_range=xr_l_seed, cache=work_cache)
    sheet_r = _build_connected_paper_sheet_mask(small, paper_lab_r, seed_x_range=xr_r_seed, cache=work_cache)
    left_ocr = _filter_ocr_boxes_on_sheet(small, left_ocr, sheet_l, paper_lab_l, cache=work_cache)
    right_ocr = _filter_ocr_boxes_on_sheet(small, right_ocr, sheet_r, paper_lab_r, cache=work_cache)
    left_prot = _augment_boxes_with_connected_ink(
        small, left_ocr, sheet_l, x_bounds=(0.0, gx_mid - 0.004), uv_six_norm=uv_l6, paper_lab=paper_lab_l, cache=work_cache
    )
    right_prot = _augment_boxes_with_connected_ink(
        small, right_ocr, sheet_r, x_bounds=(gx_mid + 0.004, 1.0), uv_six_norm=uv_r6, paper_lab=paper_lab_r, cache=work_cache
    )

    prior_half_w: Optional[float] = None
    if isinstance(book_prior, dict) and isinstance(book_prior.get("half_width_med"), (int, float)):
        pw_val = float(book_prior["half_width_med"])
        if 0.22 <= pw_val <= 0.48:
            prior_half_w = pw_val

    uv_l_outer = (float(uv_l6[0][0]), float(uv_l6[3][0])) if uv_l6 is not None else None
    uv_r_outer = (float(uv_r6[2][0]), float(uv_r6[5][0])) if uv_r6 is not None else None
    y_act_l = (
        (float(np.clip(min(uv_l6[0][1], uv_l6[2][1]) + 0.04, 0.06, 0.25)), float(np.clip(max(uv_l6[3][1], uv_l6[5][1]) - 0.04, 0.75, 0.94)))
        if uv_l6 is not None
        else (0.10, 0.90)
    )
    y_act_r = (
        (float(np.clip(min(uv_r6[0][1], uv_r6[2][1]) + 0.04, 0.06, 0.25)), float(np.clip(max(uv_r6[3][1], uv_r6[5][1]) - 0.04, 0.75, 0.94)))
        if uv_r6 is not None
        else (0.10, 0.90)
    )

    xl_t, xl_b, c_left = _solve_outer_side_line_guided(
        small, "left", paper_lab_l, finger_mask, left_prot, (0.0, max(0.20, gx_mid - 0.14)),
        uv_outer_line=uv_l_outer, gutter_line=gutter_line, y_active=y_act_l, target_width_prior=prior_half_w,
        cache=work_cache,
    )
    xr_t, xr_b, c_right = _solve_outer_side_line_guided(
        small, "right", paper_lab_r, finger_mask, right_prot, (min(0.80, gx_mid + 0.14), 1.0),
        uv_outer_line=uv_r_outer, gutter_line=gutter_line, y_active=y_act_r, target_width_prior=prior_half_w,
        cache=work_cache,
    )

    # Sibling half-width regularization: if one half grabbed a white cover flap (袖) or clamped
    # on a pale desk while its sibling cleanly locked the active sheet, re-solve with sibling width prior.
    w_left = max(0.18, gx_mid - 0.5 * (xl_t + xl_b))
    w_right = max(0.18, 0.5 * (xr_t + xr_b) - gx_mid)
    if abs(w_left - w_right) > 0.045:
        if w_left > w_right and c_right >= 0.50:
            xl_t2, xl_b2, c_l2 = _solve_outer_side_line_guided(
                small, "left", paper_lab_l, finger_mask, left_prot, (0.0, max(0.20, gx_mid - 0.14)),
                uv_outer_line=uv_l_outer, gutter_line=gutter_line, y_active=y_act_l, target_width_prior=w_right,
                cache=work_cache,
            )
            if abs((gx_mid - 0.5 * (xl_t2 + xl_b2)) - w_right) < abs(w_left - w_right):
                xl_t, xl_b, c_left = xl_t2, xl_b2, max(c_left, c_l2)
        elif w_right > w_left and c_left >= 0.50:
            xr_t2, xr_b2, c_r2 = _solve_outer_side_line_guided(
                small, "right", paper_lab_r, finger_mask, right_prot, (min(0.80, gx_mid + 0.14), 1.0),
                uv_outer_line=uv_r_outer, gutter_line=gutter_line, y_active=y_act_r, target_width_prior=w_left,
                cache=work_cache,
            )
            if abs((0.5 * (xr_t2 + xr_b2) - gx_mid) - w_left) < abs(w_right - w_left):
                xr_t, xr_b, c_right = xr_t2, xr_b2, max(c_right, c_r2)

    x_left = (xl_t, xl_b)
    x_right = (xr_t, xr_b)

    # Evaluate UVDoc C¹ top/bottom prior curves at DP column positions
    def _uv_prior_y(uv6: Optional[list[list[float]]], xl_l: tuple[float, float], xr_l: tuple[float, float], is_top: bool, n_cols: int = 36) -> Optional[np.ndarray]:
        if uv6 is None:
            return None
        from .page_pipeline import _eval_asym_curve_arclen
        p0, pm, p2 = (uv6[0], uv6[1], uv6[2]) if is_top else (uv6[3], uv6[4], uv6[5])
        c_xy, _ = _eval_asym_curve_arclen(np.asarray(p0, dtype=np.float64), np.asarray(pm, dtype=np.float64), np.asarray(p2, dtype=np.float64), 48)
        y_ref = 0.08 if is_top else 0.92
        x0_dp = xl_l[0] * (1.0 - y_ref) + xl_l[1] * y_ref
        x1_dp = xr_l[0] * (1.0 - y_ref) + xr_l[1] * y_ref
        pad_x = max(0.006, (x1_dp - x0_dp) * 0.018)
        xs_dp = np.linspace(x0_dp + pad_x, x1_dp - pad_x, n_cols, dtype=np.float64)
        return np.interp(xs_dp, c_xy[:, 0], c_xy[:, 1])

    p_lt = _uv_prior_y(uv_l6, x_left, gutter_line, True, 36)
    p_lb = _uv_prior_y(uv_l6, x_left, gutter_line, False, 36)
    p_rt = _uv_prior_y(uv_r6, gutter_line, x_right, True, 36)
    p_rb = _uv_prior_y(uv_r6, gutter_line, x_right, False, 36)

    ltx, lty, c_lt = _track_arch_curve_viterbi(small, "top", x_left, gutter_line, paper_lab_l, finger_mask, left_prot, n_cols=36, prior_y_curve=p_lt, cache=work_cache)
    lbx, lby, c_lb = _track_arch_curve_viterbi(small, "bottom", x_left, gutter_line, paper_lab_l, finger_mask, left_prot, n_cols=36, prior_y_curve=p_lb, cache=work_cache)
    rtx, rty, c_rt = _track_arch_curve_viterbi(small, "top", gutter_line, x_right, paper_lab_r, finger_mask, right_prot, n_cols=36, prior_y_curve=p_rt, cache=work_cache)
    rbx, rby, c_rb = _track_arch_curve_viterbi(small, "bottom", gutter_line, x_right, paper_lab_r, finger_mask, right_prot, n_cols=36, prior_y_curve=p_rb, cache=work_cache)

    l_six = _fit_six_points_from_arch_curves(x_left, gutter_line, ltx, lty, lbx, lby)
    r_six = _fit_six_points_from_arch_curves(gutter_line, x_right, rtx, rty, rbx, rby)

    # Spread sibling arch regularization: when one half's top/bottom arch tracker loses confidence
    # or curves strongly inward opposite its healthy sibling, mirror the sibling's relative sag.
    def _arch_sag(s6: list[list[float]], is_top: bool) -> float:
        i0, im, i2 = (0, 1, 2) if is_top else (3, 4, 5)
        u = float(np.clip((s6[im][0] - s6[i0][0]) / max(1e-5, s6[i2][0] - s6[i0][0]), 0.1, 0.9))
        chord_y = s6[i0][1] * (1.0 - u) + s6[i2][1] * u
        return s6[im][1] - chord_y

    def _apply_sibling_arch(bad_s6: list[list[float]], good_s6: list[list[float]], is_top: bool, bad_is_left: bool) -> None:
        i0, im, i2 = (0, 1, 2) if is_top else (3, 4, 5)
        g_sag = _arch_sag(good_s6, is_top)
        u_g = float(np.clip((good_s6[im][0] - good_s6[i0][0]) / max(1e-5, good_s6[i2][0] - good_s6[i0][0]), 0.16, 0.84))
        u_b = 1.0 - u_g
        bad_s6[im][0] = round(bad_s6[i0][0] * (1.0 - u_b) + bad_s6[i2][0] * u_b, 5)
        chord_b = bad_s6[i0][1] * (1.0 - u_b) + bad_s6[i2][1] * u_b
        bad_s6[im][1] = round(float(np.clip(chord_b + g_sag, 0.0, 1.0)), 5)

    def _apply_uvdoc_arch_fallback(
        bad_s6: list[list[float]],
        uv6: list[list[float]],
        xl_line: tuple[float, float],
        xr_line: tuple[float, float],
        is_top: bool,
    ) -> None:
        i0, im, i2 = (0, 1, 2) if is_top else (3, 4, 5)
        y0 = float(np.clip(uv6[i0][1], 0.0, 0.46 if is_top else 1.0))
        ym = float(np.clip(uv6[im][1], 0.0, 0.46 if is_top else 1.0))
        y2 = float(np.clip(uv6[i2][1], 0.0, 0.46 if is_top else 1.0))
        if not is_top:
            y0, ym, y2 = max(0.54, y0), max(0.54, ym), max(0.54, y2)
        x0 = float(np.clip(xl_line[0] * (1.0 - y0) + xl_line[1] * y0, 0.0, 0.96))
        x2 = float(np.clip(xr_line[0] * (1.0 - y2) + xr_line[1] * y2, x0 + 0.12, 1.0))
        u_uv = float(np.clip((uv6[im][0] - uv6[i0][0]) / max(1e-5, uv6[i2][0] - uv6[i0][0]), 0.16, 0.84))
        xm = x0 * (1.0 - u_uv) + x2 * u_uv
        bad_s6[i0] = [round(x0, 5), round(y0, 5)]
        bad_s6[im] = [round(xm, 5), round(ym, 5)]
        bad_s6[i2] = [round(x2, 5), round(y2, 5)]

    lt_sag, rt_sag = _arch_sag(l_six, True), _arch_sag(r_six, True)
    lb_sag, rb_sag = _arch_sag(l_six, False), _arch_sag(r_six, False)
    lt_rescued = rt_rescued = lb_rescued = rb_rescued = False
    if c_lt < 0.48 and c_rt >= 0.65:
        _apply_sibling_arch(l_six, r_six, True, True)
        lt_rescued = True
    elif c_rt < 0.48 and c_lt >= 0.65:
        _apply_sibling_arch(r_six, l_six, True, False)
        rt_rescued = True
    if (c_lb < 0.48 or (lb_sag < -0.015 and rb_sag > 0.010)) and c_rb >= 0.65:
        _apply_sibling_arch(l_six, r_six, False, True)
        lb_rescued = True
    elif (c_rb < 0.48 or (rb_sag < -0.015 and lb_sag > 0.010)) and c_lb >= 0.65:
        _apply_sibling_arch(r_six, l_six, False, False)
        rb_rescued = True

    # UVDoc fallback when Viterbi confidence collapses on an arch (including when BOTH halves fail)
    if (not lt_rescued) and c_lt < 0.42 and uv_l6 is not None:
        _apply_uvdoc_arch_fallback(l_six, uv_l6, x_left, gutter_line, True)
    if (not rt_rescued) and c_rt < 0.42 and uv_r6 is not None:
        _apply_uvdoc_arch_fallback(r_six, uv_r6, gutter_line, x_right, True)
    if (not lb_rescued) and c_lb < 0.42 and uv_l6 is not None:
        _apply_uvdoc_arch_fallback(l_six, uv_l6, x_left, gutter_line, False)
    if (not rb_rescued) and c_rb < 0.42 and uv_r6 is not None:
        _apply_uvdoc_arch_fallback(r_six, uv_r6, gutter_line, x_right, False)

    l_six = _apply_text_containment_guard(l_six, left_prot, binding_side="right")
    r_six = _apply_text_containment_guard(r_six, right_prot, binding_side="left")

    # Safe spine V-notch fusion: only snap max(top)/min(bot) when both halves agree within 3.0%;
    # otherwise trust the half closest to the UVDoc spine estimate (or higher arch confidence)
    # so a shadowed half can NEVER drag and shear its healthy sibling.
    tm_x = round(0.5 * (l_six[2][0] + r_six[0][0]), 5)
    bm_x = round(0.5 * (l_six[5][0] + r_six[3][0]), 5)
    if abs(l_six[2][1] - r_six[0][1]) <= 0.030:
        tm_y = round(max(l_six[2][1], r_six[0][1]), 5)
    elif uv_l6 is not None and uv_r6 is not None:
        uv_tmy = 0.5 * (uv_l6[2][1] + uv_r6[0][1])
        tm_y = round(l_six[2][1] if abs(l_six[2][1] - uv_tmy) <= abs(r_six[0][1] - uv_tmy) else r_six[0][1], 5)
    else:
        tm_y = round(l_six[2][1] if c_lt >= c_rt else r_six[0][1], 5)

    if abs(l_six[5][1] - r_six[3][1]) <= 0.030:
        bm_y = round(min(l_six[5][1], r_six[3][1]), 5)
    elif uv_l6 is not None and uv_r6 is not None:
        uv_bmy = 0.5 * (uv_l6[5][1] + uv_r6[3][1])
        bm_y = round(l_six[5][1] if abs(l_six[5][1] - uv_bmy) <= abs(r_six[3][1] - uv_bmy) else r_six[3][1], 5)
    else:
        bm_y = round(l_six[5][1] if c_lb >= c_rb else r_six[3][1], 5)

    crease_pad = 0.0035
    l_max_txt = max((b[2] for b in left_ocr), default=0.0) + 0.004
    r_min_txt = min((b[0] for b in right_ocr), default=1.0) - 0.004
    l_six[2] = [round(max(l_max_txt, tm_x - crease_pad), 5), tm_y]
    l_six[5] = [round(max(l_max_txt, bm_x - crease_pad), 5), bm_y]
    r_six[0] = [round(min(r_min_txt, tm_x + crease_pad), 5), tm_y]
    r_six[3] = [round(min(r_min_txt, bm_x + crease_pad), 5), bm_y]

    # Re-apply containment guard AFTER spine fusion so zero OCR boxes can ever be clipped
    l_six = _apply_text_containment_guard(l_six, left_prot, binding_side="right")
    r_six = _apply_text_containment_guard(r_six, right_prot, binding_side="left")
    tm_y = round(min(l_six[2][1], r_six[0][1]), 5) if abs(l_six[2][1] - r_six[0][1]) <= 0.025 else tm_y
    bm_y = round(max(l_six[5][1], r_six[3][1]), 5) if abs(l_six[5][1] - r_six[3][1]) <= 0.025 else bm_y

    ten_pts = [
        [float(l_six[0][0]), float(l_six[0][1])],  # 0: TL
        [float(l_six[1][0]), float(l_six[1][1])],  # 1: TLM
        [float(tm_x), float(tm_y)],                # 2: TM (shared spine V-notch top)
        [float(r_six[1][0]), float(r_six[1][1])],  # 3: TRM
        [float(r_six[2][0]), float(r_six[2][1])],  # 4: TR
        [float(l_six[3][0]), float(l_six[3][1])],  # 5: BL
        [float(l_six[4][0]), float(l_six[4][1])],  # 6: BLM
        [float(bm_x), float(bm_y)],                # 7: BM (shared spine V-notch bottom)
        [float(r_six[4][0]), float(r_six[4][1])],  # 8: BRM
        [float(r_six[5][0]), float(r_six[5][1])],  # 9: BR
    ]

    conf_l = float(np.clip(0.30 * g_conf + 0.30 * c_left + 0.40 * (0.5 * (c_lt + c_lb)), 0.0, 1.0))
    conf_r = float(np.clip(0.30 * g_conf + 0.30 * c_right + 0.40 * (0.5 * (c_rt + c_rb)), 0.0, 1.0))
    conf = 0.5 * (conf_l + conf_r)

    left_b = BoundaryDetectionResult(
        layout="single",
        six_points_norm=l_six,
        confidence=round(conf_l, 4),
        binding_side="right",
        gutter_line_norm=gutter_line,
        text_boxes_norm=left_ocr,
    )
    right_b = BoundaryDetectionResult(
        layout="single",
        six_points_norm=r_six,
        confidence=round(conf_r, 4),
        binding_side="left",
        gutter_line_norm=gutter_line,
        text_boxes_norm=right_ocr,
    )

    return BoundaryDetectionResult(
        layout="spread",
        ten_points_norm=ten_pts,
        left_half_boundary=left_b,
        right_half_boundary=right_b,
        confidence=round(conf, 4),
        gutter_line_norm=gutter_line,
        text_boxes_norm=ocr_boxes,
        debug_info={
            "g_conf": round(g_conf, 3),
            "c_left": round(c_left, 3),
            "c_right": round(c_right, 3),
            "c_lt": round(c_lt, 3),
            "c_lb": round(c_lb, 3),
            "c_rt": round(c_rt, 3),
            "c_rb": round(c_rb, 3),
            "left_boxes": len(left_ocr),
            "right_boxes": len(right_ocr),
        },
    )


# ─────────────────────────────────────────────────────────────────────────────
# 6. Polygon-Masked, Zero-Drift 3D C¹ Line/Rule Dewarper (Single & Spread Halves)
# ─────────────────────────────────────────────────────────────────────────────


def dewarp_single_page_from_boundary(
    src_bgr: np.ndarray,
    boundary: BoundaryDetectionResult,
    *,
    writing_mode: str = "horizontal",
    target_canvas_px: Optional[tuple[int, int]] = None,
) -> tuple[np.ndarray, list[list[float]], float]:
    """Dewarp a single page (or one half of an unsplit spread) from its locked physical 6-point
    boundary, refining internal 3D spine curvature using polygon-masked text lines & horizontal
    rules WITHOUT ever drifting outside the physical top/bottom paper edges into the desk."""
    from .page_pipeline import _eval_asym_curve_arclen
    from .uvdoc_dewarper import (
        UVDOC_IN_H,
        UVDOC_IN_W,
        _build_ruled_grid_from_6pt,
        _build_ruled_grid_twosided,
        _eval_twosided_curve_3d,
        _extract_horizontal_text_lines,
        _phi_lr,
        _refine_ruled_grid_with_lines,
        _six_points_norm_from_px,
        _solve_direct_6pt_horizontal,
    )

    full_h, full_w = src_bgr.shape[:2]
    six_norm = boundary.six_points_norm
    if not six_norm or len(six_norm) != 6:
        raise ValueError("boundary.six_points_norm must have 6 points")

    six_full_px = np.asarray(six_norm, dtype=np.float64).reshape(6, 2)
    six_full_px = np.column_stack([six_full_px[:, 0] * float(full_w - 1), six_full_px[:, 1] * float(full_h - 1)])

    # Crop tight working window around this page's physical 6 points so even a half-spread gets
    # full (496x720) preview resolution, and mask outside the 6-point curved polygon with clean
    # paper tone so desk edges & facing-page lines can NEVER pollute text-line curvature!
    pad_px = max(12, int(min(full_w, full_h) * 0.015))
    rx0 = max(0, int(np.floor(np.min(six_full_px[:, 0]))) - pad_px)
    rx1 = min(full_w, int(np.ceil(np.max(six_full_px[:, 0]))) + pad_px)
    ry0 = 0
    ry1 = full_h
    roi_bgr = src_bgr[ry0:ry1, rx0:rx1]
    h, w = roi_bgr.shape[:2]
    six0_px = six_full_px.copy()
    six0_px[:, 0] -= float(rx0)
    six0_px[:, 1] -= float(ry0)

    gh, gw = 45, 31
    k_depth = 2.2 if writing_mode == "horizontal" else 1.8
    base_grid, w_arc_base = _build_ruled_grid_from_6pt(six0_px, gh, gw, w, h, k_depth=k_depth)

    # Build polygon-masked preview so external desk & facing page are invisible to line extractor
    small_bgr = cv2.resize(roi_bgr, (UVDOC_IN_W, UVDOC_IN_H), interpolation=cv2.INTER_AREA)
    sx_sc = float(UVDOC_IN_W - 1) / float(max(1, w - 1))
    sy_sc = float(UVDOC_IN_H - 1) / float(max(1, h - 1))
    six_sm = np.column_stack([six0_px[:, 0] * sx_sc, six0_px[:, 1] * sy_sc])
    t_poly, _ = _eval_asym_curve_arclen(six_sm[0], six_sm[1], six_sm[2], 32)
    b_poly, _ = _eval_asym_curve_arclen(six_sm[3], six_sm[4], six_sm[5], 32)
    page_poly = np.vstack([t_poly, b_poly[::-1]]).astype(np.int32).reshape(-1, 1, 2)
    poly_mask = np.zeros((UVDOC_IN_H, UVDOC_IN_W), dtype=np.uint8)
    cv2.fillPoly(poly_mask, [page_poly], 255)
    inner_px = small_bgr[int(UVDOC_IN_H * 0.25) : int(UVDOC_IN_H * 0.75), int(UVDOC_IN_W * 0.25) : int(UVDOC_IN_W * 0.75)]
    paper_fill = tuple(int(v) for v in np.percentile(inner_px.reshape(-1, 3), 70, axis=0))
    masked_small = small_bgr.copy()
    masked_small[poly_mask == 0] = paper_fill

    def _warp_prev(g_norm: np.ndarray) -> np.ndarray:
        pmx = cv2.resize(
            ((g_norm[:, :, 0] + 1.0) * 0.5 * float(UVDOC_IN_W - 1)).astype(np.float32),
            (UVDOC_IN_W, UVDOC_IN_H),
            interpolation=cv2.INTER_LINEAR,
        )
        pmy = cv2.resize(
            ((g_norm[:, :, 1] + 1.0) * 0.5 * float(UVDOC_IN_H - 1)).astype(np.float32),
            (UVDOC_IN_W, UVDOC_IN_H),
            interpolation=cv2.INTER_LINEAR,
        )
        return cv2.remap(masked_small, pmx, pmy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=paper_fill)

    def _line_straightness_err(prev_bgr: np.ndarray) -> float:
        lines = _extract_horizontal_text_lines(prev_bgr, min_span_frac=0.22, border_mask_x=0.015)
        if len(lines) < 3:
            return 999.0
        devs = []
        for xs, ys in lines:
            if len(xs) >= 8:
                c = np.polyfit(xs, ys, 1)
                curve_err = float(np.percentile(np.abs(ys - np.polyval(c, xs)), 95))
                tilt_err = 0.60 * abs(float(c[0])) * float(xs.max() - xs.min())
                devs.append(curve_err + tilt_err)
        return float(np.median(devs)) if devs else 999.0

    grid_final = base_grid
    w_arc_3d = w_arc_base
    twosided_params: Optional[tuple[float, ...]] = None
    six_out_roi = six0_px

    if writing_mode == "horizontal":
        err_before = _line_straightness_err(_warp_prev(base_grid))
        _, ts_params, _ = _solve_direct_6pt_horizontal(
            base_grid, six0_px, masked_small, w, h, binding_side=boundary.binding_side, lock_x_bounds=True
        )
        if ts_params is not None:
            xTL_l, xTR_l, xBL_l, xBR_l = float(six0_px[0, 0]), float(six0_px[2, 0]), float(six0_px[3, 0]), float(six0_px[5, 0])
            _, _, _, hTL, hTR, sT, _, _, _, hBL, hBR, sB = ts_params

            # ZERO-DRIFT PHYSICAL ANCHOR: align the refined 2-sided curve height strictly to
            # Stage 2's verified physical top/bottom DP curves, and NEVER allow endpoints or peaks
            # to step outward past the physical paper edge into the dark desk or clip OCR text!
            u_chk = np.linspace(0.0, 1.0, 65, dtype=np.float64)
            phys_top_xy, _ = _eval_asym_curve_arclen(six0_px[0], six0_px[1], six0_px[2], 65)
            phys_bot_xy, _ = _eval_asym_curve_arclen(six0_px[3], six0_px[4], six0_px[5], 65)

            pTL_u, pTR_u = _phi_lr(u_chk, sT)
            pBL_u, pBR_u = _phi_lr(u_chk, sB)
            shape_top = hTL * pTL_u + hTR * pTR_u
            shape_bot = hBL * pBL_u + hBR * pBR_u

            # Match median vertical position to physical edge, then guard against outward desk excursion
            yTp_anc = float(np.median(phys_top_xy[:, 1] - shape_top))
            yBp_anc = float(np.median(phys_bot_xy[:, 1] - shape_bot))

            # Prevent top/bottom curve from stepping outward past physical edge by more than 0.25%
            max_out_px = 0.0025 * float(h)
            top_over = float(np.max((phys_top_xy[:, 1] - max_out_px) - (yTp_anc + shape_top)))
            if top_over > 0.0:
                yTp_anc += top_over
            bot_over = float(np.max((yBp_anc + shape_bot) - (phys_bot_xy[:, 1] + max_out_px)))
            if bot_over > 0.0:
                yBp_anc -= bot_over

            # Hard OCR text containment guard in ROI pixels (never let anchor shift clip active text!)
            pad_txt_px = 0.008 * float(h)
            for bx0, by0, bx1, by1 in (boundary.text_boxes_norm or []):
                bcx_roi = 0.5 * (bx0 + bx1) * float(full_w - 1) - float(rx0)
                if bcx_roi < min(xTL_l, xBL_l) - 10.0 or bcx_roi > max(xTR_l, xBR_l) + 10.0:
                    continue
                u_t = float(np.clip((bcx_roi - xTL_l) / max(1.0, xTR_l - xTL_l), 0.0, 1.0))
                u_b = float(np.clip((bcx_roi - xBL_l) / max(1.0, xBR_l - xBL_l), 0.0, 1.0))
                ptl_t, ptr_t = _phi_lr(np.array([u_t]), sT)
                pbl_b, pbr_b = _phi_lr(np.array([u_b]), sB)
                yt_at = yTp_anc + float(hTL * ptl_t[0] + hTR * ptr_t[0])
                yb_at = yBp_anc + float(hBL * pbl_b[0] + hBR * pbr_b[0])
                by0_px = by0 * float(full_h - 1) - float(ry0)
                by1_px = by1 * float(full_h - 1) - float(ry0)
                if by0_px - pad_txt_px < yt_at:
                    yTp_anc -= (yt_at - (by0_px - pad_txt_px))
                if by1_px + pad_txt_px > yb_at:
                    yBp_anc += ((by1_px + pad_txt_px) - yb_at)

            locked_params = (xTL_l, xTR_l, yTp_anc, hTL, hTR, sT, xBL_l, xBR_l, yBp_anc, hBL, hBR, sB)
            cand_grid, w_arc_cand = _build_ruled_grid_twosided(locked_params, gh, gw, w, h, k_depth=2.2)
            err_after = _line_straightness_err(_warp_prev(cand_grid))
            if err_after <= err_before * 0.99 or err_after < 0.0028:
                grid_final = cand_grid
                w_arc_3d = w_arc_cand
                twosided_params = locked_params
                six_out_roi = np.array(
                    [
                        [xTL_l, yTp_anc + hTL],
                        [(1.0 - sT) * xTL_l + sT * xTR_l, yTp_anc],
                        [xTR_l, yTp_anc + hTR],
                        [xBL_l, yBp_anc + hBL],
                        [(1.0 - sB) * xBL_l + sB * xBR_l, yBp_anc],
                        [xBR_l, yBp_anc + hBR],
                    ],
                    dtype=np.float64,
                )

        # Optional smooth residual tilt/curve refinement when horizontal lines still exceed 2.4‰
        prev_cur = _warp_prev(grid_final)
        err_cur = _line_straightness_err(prev_cur)
        if err_cur > 0.0024 and err_cur < 900.0:
            grid_ref = _refine_ruled_grid_with_lines(grid_final, prev_cur, w, h, writing_mode="horizontal")
            if grid_ref is not grid_final:
                gx_r = (grid_ref[:, :, 0].astype(np.float64) + 1.0) * 0.5 * float(w - 1)
                gy_r = (grid_ref[:, :, 1].astype(np.float64) + 1.0) * 0.5 * float(h - 1)
                phys_top_xy, _ = _eval_asym_curve_arclen(six0_px[0], six0_px[1], six0_px[2], gw)
                phys_bot_xy, _ = _eval_asym_curve_arclen(six0_px[3], six0_px[4], six0_px[5], gw)
                max_drift = 0.012 * float(h)
                top_drift = float(np.max(phys_top_xy[:, 1] - gy_r[0, :]))
                bot_drift = float(np.max(gy_r[-1, :] - phys_bot_xy[:, 1]))
                clips_text = False
                for bx0, by0, bx1, by1 in (boundary.text_boxes_norm or []):
                    bcx_roi = 0.5 * (bx0 + bx1) * float(full_w - 1) - float(rx0)
                    if bcx_roi < min(gx_r[0, 0], gx_r[-1, 0]) - 8.0 or bcx_roi > max(gx_r[0, -1], gx_r[-1, -1]) + 8.0:
                        continue
                    yt_r = float(np.interp(bcx_roi, gx_r[0, :], gy_r[0, :]))
                    yb_r = float(np.interp(bcx_roi, gx_r[-1, :], gy_r[-1, :]))
                    if by0 * float(full_h - 1) - float(ry0) - 0.004 * float(h) < yt_r:
                        clips_text = True
                        break
                    if by1 * float(full_h - 1) - float(ry0) + 0.004 * float(h) > yb_r:
                        clips_text = True
                        break
                if (not clips_text) and top_drift <= max_drift and bot_drift <= max_drift:
                    err_ref = _line_straightness_err(_warp_prev(grid_ref))
                    if err_ref <= err_cur * 0.90:
                        grid_final = grid_ref
                        twosided_params = None
    else:
        prev_v = _warp_prev(base_grid)
        grid_ref = _refine_ruled_grid_with_lines(base_grid, prev_v, w, h, writing_mode="vertical")
        if grid_ref is not base_grid:
            grid_final = grid_ref

    gx = (grid_final[:, :, 0].astype(np.float64) + 1.0) * 0.5 * float(w - 1)
    gy = (grid_final[:, :, 1].astype(np.float64) + 1.0) * 0.5 * float(h - 1)
    h_arc = float(np.median(np.sum(np.hypot(np.diff(gx, axis=0), np.diff(gy, axis=0)), axis=0)))
    nat_h = max(64, int(round(h_arc)))
    nat_w = int(np.clip(round(nat_h * (w_arc_3d / max(1.0, h_arc))), int(nat_h * 0.42), int(nat_h * 0.96)))

    # Remap directly to target 300 DPI canvas interior when supplied (single INTER_CUBIC pass:
    # sharper text, ~3.4x fewer pixels through dewarp/finger/tone/clean, ~150MB less RAM!).
    if target_canvas_px is not None and target_canvas_px[0] >= 128 and target_canvas_px[1] >= 128:
        max_tw = float(target_canvas_px[0]) * 0.96
        max_th = float(target_canvas_px[1]) * 0.96
        fit_sc = min(1.0, max_tw / float(max(1, nat_w)), max_th / float(max(1, nat_h)))
        out_w = max(64, int(round(float(nat_w) * fit_sc)))
        out_h = max(64, int(round(float(nat_h) * fit_sc)))
    else:
        out_w, out_h = nat_w, nat_h

    v_lin_full = np.linspace(0.0, 1.0, out_h, dtype=np.float32)[:, None]
    if twosided_params is not None:
        xTL, xTR, yTp, hTL, hTR, sT, xBL, xBR, yBp, hBL, hBR, sB = twosided_params
        top_xy, l_top = _eval_twosided_curve_3d(xTL, xTR, yTp, hTL, hTR, sT, out_w, k_depth=2.2)
        bot_xy, l_bot = _eval_twosided_curve_3d(xBL, xBR, yBp, hBL, hBR, sB, out_w, k_depth=2.2)
        alpha_full = np.float32(np.clip(l_bot / max(1.0, l_top), 0.78, 1.28))
        v_proj_full = v_lin_full / (v_lin_full + (np.float32(1.0) - v_lin_full) * alpha_full)
        one_m_v = np.float32(1.0) - v_proj_full
        tx_f = (top_xy[:, 0] + float(rx0)).astype(np.float32)[None, :]
        ty_f = (top_xy[:, 1] + float(ry0)).astype(np.float32)[None, :]
        bx_f = (bot_xy[:, 0] + float(rx0)).astype(np.float32)[None, :]
        by_f = (bot_xy[:, 1] + float(ry0)).astype(np.float32)[None, :]
        map_x = one_m_v * tx_f + v_proj_full * bx_f
        map_y = one_m_v * ty_f + v_proj_full * by_f
    else:
        c_src = np.arange(gw, dtype=np.float64)
        c_dst = np.linspace(0.0, float(gw - 1), out_w, dtype=np.float64)
        top_x = np.interp(c_dst, c_src, gx[0, :])
        top_y = np.interp(c_dst, c_src, gy[0, :])
        bot_x = np.interp(c_dst, c_src, gx[-1, :])
        bot_y = np.interp(c_dst, c_src, gy[-1, :])
        l_top = float(np.sum(np.hypot(np.diff(top_x), np.diff(top_y))))
        l_bot = float(np.sum(np.hypot(bot_x[1:] - bot_x[:-1], bot_y[1:] - bot_y[:-1])))
        alpha_full = np.float32(np.clip(l_bot / max(1.0, l_top), 0.78, 1.28))
        v_proj_full = v_lin_full / (v_lin_full + (np.float32(1.0) - v_lin_full) * alpha_full)
        one_m_v = np.float32(1.0) - v_proj_full
        tx_f = (top_x + float(rx0)).astype(np.float32)[None, :]
        ty_f = (top_y + float(ry0)).astype(np.float32)[None, :]
        bx_f = (bot_x + float(rx0)).astype(np.float32)[None, :]
        by_f = (bot_y + float(ry0)).astype(np.float32)[None, :]
        map_x = one_m_v * tx_f + v_proj_full * bx_f
        map_y = one_m_v * ty_f + v_proj_full * by_f

    warped = cv2.remap(
        src_bgr,
        map_x,
        map_y,
        interpolation=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )
    six_out_full = six_out_roi.copy()
    six_out_full[:, 0] += float(rx0)
    six_out_full[:, 1] += float(ry0)
    six_pts_out, curvature = _six_points_norm_from_px(six_out_full, full_w, full_h)
    return warped, six_pts_out, curvature
