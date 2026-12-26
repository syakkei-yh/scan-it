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


def detect_text_boxes_vision(
    bgr: np.ndarray,
    *,
    max_dim: int = 960,
) -> list[tuple[float, float, float, float]]:
    """Detect readable text boxes via macOS Vision Accurate OCR at optimal 960px scale (~400ms)."""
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
        ok_enc, enc = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 82])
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
) -> tuple[float, float, float, float]:
    """Estimate text-erased paper surface LAB color (L, a-128, b-128) and background L_std."""
    sh, sw = small_bgr.shape[:2]
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    bg_bgr = cv2.morphologyEx(small_bgr, cv2.MORPH_CLOSE, se)
    lab = cv2.cvtColor(bg_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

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

    l_vals = lab[:, :, 0][roi_mask]
    a_vals = lab[:, :, 1][roi_mask] - 128.0
    b_vals = lab[:, :, 2][roi_mask] - 128.0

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
) -> np.ndarray:
    """Build a center-seeded connected binary mask of the physical paper sheet.

    Any bright clutter/flyers separated from the book by a dark desk mat or cover border
    are disconnected from the center seed and therefore 100% excluded.
    """
    sh, sw = small_bgr.shape[:2]
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    bg_bgr = cv2.morphologyEx(small_bgr, cv2.MORPH_CLOSE, se)
    lab = cv2.cvtColor(bg_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    l_ch = lab[:, :, 0]
    a_ch = lab[:, :, 1] - 128.0
    b_ch = lab[:, :, 2] - 128.0
    lp, ap, bp, _ = paper_lab

    # Tolerate deep spine shadow (L down to lp - 95, min 65) while rejecting black desk mats (< 58)
    # and highly saturated colored backgrounds
    chroma_diff = np.hypot(a_ch - ap, b_ch - bp)
    cand = ((l_ch >= max(62.0, lp - 95.0)) & (chroma_diff <= 34.0)).astype(np.uint8) * 255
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


def _augment_boxes_with_connected_ink(
    small_bgr: np.ndarray,
    ocr_boxes: list[tuple[float, float, float, float]],
    sheet_mask: np.ndarray,
    x_bounds: tuple[float, float] = (0.0, 1.0),
) -> list[tuple[float, float, float, float]]:
    """Augment Vision OCR boxes with crisp printed ink blobs (checkboxes □, small 3-digit
    page numbers, vertical text) strictly INSIDE the flat paper interior — never on
    fore-edge paper stacks or protruding index tabs."""
    sh, sw = small_bgr.shape[:2]
    gray = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY)
    er_px = max(8, int(min(sw, sh) * 0.020))
    safe_sheet = cv2.erode(sheet_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (er_px | 1, er_px | 1)))

    # When Vision OCR already located the body text block, restrict auxiliary ink blobs
    # (checkboxes □, marginalia, bottom page numbers) to within ±4.8% outside the OCR X-span
    # so outer fore-edge stacks and protruding index tabs can NEVER enter protected_boxes!
    if len(ocr_boxes) >= 5:
        ocr_x0s = [b[0] for b in ocr_boxes]
        ocr_x1s = [b[2] for b in ocr_boxes]
        allow_x0 = max(x_bounds[0] + 0.006, float(np.percentile(ocr_x0s, 2)) - 0.048)
        allow_x1 = min(x_bounds[1] - 0.006, float(np.percentile(ocr_x1s, 98)) + 0.048)
    else:
        allow_x0 = x_bounds[0] + 0.015
        allow_x1 = x_bounds[1] - 0.015

    # Reject regions with vertical stack-stripe background texture
    bg_close = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 11)))
    stripe_bg = cv2.GaussianBlur(np.abs(cv2.Sobel(bg_close.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)), (7, 15), 0)
    flat_paper = stripe_bg < 18.0

    bh = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (13, 13)))
    bg_gray = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
    ink = ((bh > 30) & (safe_sheet > 0) & (bg_gray > 125) & flat_paper).astype(np.uint8) * 255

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
        if x0_n >= allow_x0 and x1_n <= allow_x1:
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
    skin_lab = ((a_off > 7.5) & (b_off > 4.5)).astype(np.uint8) * 255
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
            if rise_in >= 8.0 and (rise_out >= 5.0 or (depth >= 8.0 and l_out >= 65.0)) and l_in >= paper_lab[0] - 60.0:
                by_list.append(0.5 * (yf0 + yf1))
                bx_list.append(float(x_cand) / float(sw - 1))
                bw_list.append(max(4.0, rise_in + max(0.0, rise_out)))
                trough_depths.append(depth)

        if len(by_list) < 3:
            continue

        ya = np.asarray(by_list, dtype=np.float64)
        xa = np.asarray(bx_list, dtype=np.float64)
        wa = np.asarray(bw_list, dtype=np.float64)
        coef = np.polyfit(ya, xa, 1, w=np.sqrt(wa))
        resid = np.abs(xa - np.polyval(coef, ya))
        inl = resid <= 0.030
        if int(np.sum(inl)) < 3:
            continue
        coef = np.polyfit(ya[inl], xa[inl], 1, w=np.sqrt(wa[inl]))
        slope = float(np.clip(coef[0], -0.10, 0.10))
        xm = float(np.median(xa[inl]))
        ym = float(np.median(ya[inl]))
        gx_top = float(np.clip(xm + slope * (0.0 - ym), 0.02, 0.98))
        gx_bot = float(np.clip(xm + slope * (1.0 - ym), 0.02, 0.98))

        x_mid_px = int(round(0.5 * (gx_top + gx_bot) * sw))
        if side == "right":
            outer_boxes = sum(
                1
                for b in text_boxes_norm
                if 0.5 * (b[0] + b[2]) > (gx_top * (1.0 - 0.5 * (b[1] + b[3])) + gx_bot * (0.5 * (b[1] + b[3]))) + 0.008
            )
            outer_bright = float(np.percentile(bg[int(sh * 0.2) : int(sh * 0.8), min(sw - 1, x_mid_px + 6) :], 80))
        else:
            outer_boxes = sum(
                1
                for b in text_boxes_norm
                if 0.5 * (b[0] + b[2]) < (gx_top * (1.0 - 0.5 * (b[1] + b[3])) + gx_bot * (0.5 * (b[1] + b[3]))) - 0.008
            )
            outer_bright = float(np.percentile(bg[int(sh * 0.2) : int(sh * 0.8), : max(1, x_mid_px - 6)], 80))

        # Strong confirmation: a true facing-page side gutter on single-page shots MUST have
        # readable facing-page text boxes (outer_boxes >= 2), OR both sides must be bright
        # paper with a genuine symmetric V-valley (rise_in >= 12 AND rise_out >= 12) so a
        # bright wood/white desk outside a fore-edge shadow is NEVER mistaken for a spine!
        has_facing_text = outer_boxes >= 2
        has_symmetric_valley = (
            rise_in >= 12.0
            and rise_out >= 12.0
            and outer_bright >= paper_lab[0] - 42.0
            and float(np.median(trough_depths)) >= 12.0
        )
        if not (has_facing_text or has_symmetric_valley):
            continue
        # Heavily prioritize the side that actually contains facing-page text boxes
        score = float(np.median(trough_depths)) * (3.0 + 0.5 * min(12, outer_boxes) if has_facing_text else 0.75)
        if score > best_score:
            best_score = score
            best_side = side
            best_line = (gx_top, gx_bot)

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
        wall_x = int(round(np.clip(text_wall_norm + wall_slope * (yn - 0.5), 0.01, 0.99) * (sw - 1)))

        if side == "left":
            start_x = min(hi_x, wall_x)
            for x in range(start_x, max(lo_x, 2), -1):
                out_ns = float(np.mean(row_ns[max(0, x - win_out) : x]))
                in_ns = float(np.mean(row_ns[x : min(sw, x + win_in)]))
                edge_val = float(np.max(row_st[max(0, x - 2) : min(sw, x + 3)]))
                if out_ns >= 0.55 and in_ns <= 0.35 and (edge_val >= 14.0 or out_ns >= 0.80):
                    s0, s1 = max(0, x - 3), min(sw, x + 4)
                    best_local = s0 + int(np.argmax(row_st[s0:s1]))
                    cand_pts.append((yn, float(best_local) / float(sw - 1), min(3.0, 0.6 + edge_val / 35.0 + out_ns)))
                    break
        else:
            start_x = max(lo_x, wall_x)
            for x in range(start_x, min(hi_x, sw - 2)):
                out_ns = float(np.mean(row_ns[x + 1 : min(sw, x + 1 + win_out)]))
                in_ns = float(np.mean(row_ns[max(0, x - win_in) : x + 1]))
                edge_val = float(np.max(row_st[max(0, x - 2) : min(sw, x + 3)]))
                if out_ns >= 0.55 and in_ns <= 0.35 and (edge_val >= 14.0 or out_ns >= 0.80):
                    s0, s1 = max(0, x - 3), min(sw, x + 4)
                    best_local = s0 + int(np.argmax(row_st[s0:s1]))
                    cand_pts.append((yn, float(best_local) / float(sw - 1), min(3.0, 0.6 + edge_val / 35.0 + out_ns)))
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
) -> tuple[np.ndarray, np.ndarray, float]:
    """Track physical top/bottom curved paper edge via Column-Adaptive Viterbi DP
    with an Inside-Out Reachability Barrier that can NEVER jump across a dark desk mat."""
    sh, sw = small_bgr.shape[:2]
    se_bg = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    bg_bgr = cv2.morphologyEx(small_bgr, cv2.MORPH_CLOSE, se_bg)
    lab_bg = cv2.cvtColor(bg_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    gray = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)

    l_bg = lab_bg[:, :, 0]
    a_bg = lab_bg[:, :, 1] - 128.0
    b_bg = lab_bg[:, :, 2] - 128.0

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

    # Per-column text protection limit
    text_limit_y = np.full(n_cols, y_hi if edge == "top" else y_lo, dtype=np.int32)
    for x0, y0, x1, y1 in protected_boxes_norm:
        cx = 0.5 * (x0 + x1)
        if cx < xl - 0.01 or cx > xr + 0.01:
            continue
        for ci, xn in enumerate(xs_norm):
            if (x0 - 0.025) <= xn <= (x1 + 0.025):
                if edge == "top":
                    text_limit_y[ci] = min(text_limit_y[ci], max(y_lo, int(y0 * sh) - 4))
                else:
                    text_limit_y[ci] = max(text_limit_y[ci], min(y_hi, int(y1 * sh) + 4))

    unary = np.zeros((n_cols, n_y), dtype=np.float32)
    win_v = max(5, int(sh * 0.018))
    mid_y0, mid_y1 = int(sh * 0.25), int(sh * 0.75)

    for ci, xn in enumerate(xs_norm):
        ix = int(np.clip(round(xn * (sw - 1)), 2, sw - 3))
        col_l = np.mean(l_bg[:, ix - 2 : ix + 3], axis=1)
        col_a = np.mean(a_bg[:, ix - 2 : ix + 3], axis=1)
        col_b = np.mean(b_bg[:, ix - 2 : ix + 3], axis=1)
        col_step = np.mean(step_y[:, ix - 2 : ix + 3], axis=1)
        col_fin = np.mean(finger_mask[:, ix - 2 : ix + 3] > 0, axis=1)

        # Column-Adaptive paper reference: adapts automatically to dark spine shadow columns!
        ref_l = max(75.0, float(np.percentile(col_l[mid_y0:mid_y1], 60)))
        ref_a = float(np.median(col_a[mid_y0:mid_y1]))
        ref_b = float(np.median(col_b[mid_y0:mid_y1]))

        # Asymmetric drop distance: darker than column paper reference OR large chroma shift = non-paper
        l_drop = np.maximum(0.0, ref_l - col_l)
        c_shift = np.hypot(col_a - ref_a, col_b - ref_b)
        dist_col = np.sqrt((0.85 * l_drop) ** 2 + (1.35 * c_shift) ** 2)
        tol_col = max(24.0, ref_l * 0.22)
        col_pap = np.clip(1.0 - dist_col / tol_col, 0.0, 1.0)
        col_bg = 1.0 - col_pap

        # Inside-Out Reachability Barrier: ONLY trigger on genuinely DARK desk/mat bands
        # (col_l < min(82, ref_l * 0.46) sustained for >=5px strictly outside all protected text!),
        # so colored/gray callout boxes inside the page can NEVER prematurely halt the bottom edge!
        dark_mat_thr = min(82.0, ref_l * 0.46)
        barrier_y = 0 if edge == "top" else (sh - 1)
        streak = 0
        if edge == "top":
            start_walk = min(int(sh * 0.22), int(text_limit_y[ci]))
            for yw in range(start_walk, -1, -1):
                if col_fin[yw] <= 0.3 and col_l[yw] < dark_mat_thr:
                    streak += 1
                    if streak >= 5:
                        barrier_y = min(start_walk, yw + 4)
                        break
                else:
                    streak = 0
        else:
            start_walk = max(int(sh * 0.78), int(text_limit_y[ci]))
            for yw in range(start_walk, sh):
                if col_fin[yw] <= 0.3 and col_l[yw] < dark_mat_thr:
                    streak += 1
                    if streak >= 5:
                        barrier_y = max(start_walk, yw - 4)
                        break
                else:
                    streak = 0

        cs_pap = np.concatenate(([0.0], np.cumsum(col_pap)))
        cs_bg = np.concatenate(([0.0], np.cumsum(col_bg)))

        for yi in range(n_y):
            y = y_lo + yi
            if col_fin[y] > 0.3:
                unary[ci, yi] = 0.0
                continue

            if edge == "top":
                ya0, ya1 = max(0, y - win_v), y
                yb0, yb1 = y + 1, min(sh, y + 1 + win_v)
                out_bg = (cs_bg[ya1] - cs_bg[ya0]) / max(1, ya1 - ya0) if ya1 > ya0 else 0.12
                in_pap = (cs_pap[yb1] - cs_pap[yb0]) / max(1, yb1 - yb0) if yb1 > yb0 else 0.0
            else:
                ya0, ya1 = max(0, y - win_v), y
                yb0, yb1 = y + 1, min(sh, y + 1 + win_v)
                in_pap = (cs_pap[ya1] - cs_pap[ya0]) / max(1, ya1 - ya0) if ya1 > ya0 else 0.0
                out_bg = (cs_bg[yb1] - cs_bg[yb0]) / max(1, yb1 - yb0) if yb1 > yb0 else 0.12

            edge_term = min(1.5, float(col_step[y]) / 40.0)
            sc = 1.35 * (out_bg * in_pap) + 0.85 * edge_term

            # Hard text-protection wall (cannot cut inside text)
            if edge == "top" and y > text_limit_y[ci]:
                sc -= 8.0
            elif edge == "bottom" and y < text_limit_y[ci]:
                sc -= 8.0

            # Impassable Reachability Barrier (cannot jump across dark desk mat onto y=0 flyers!)
            if edge == "top" and y < barrier_y - 2:
                sc -= 10.0
            elif edge == "bottom" and y > barrier_y + 2:
                sc -= 10.0

            unary[ci, yi] = sc

    max_step = max(3, int(sh * 0.015))
    dp = np.full((n_cols, n_y), -1e9, dtype=np.float32)
    back = np.zeros((n_cols, n_y), dtype=np.int32)
    dp[0] = unary[0]

    offsets = np.arange(-max_step, max_step + 1, dtype=np.int32)
    trans_pen = (0.055 * (offsets.astype(np.float32) ** 2)).astype(np.float32)

    for ci in range(1, n_cols):
        prev = dp[ci - 1]
        for yi in range(n_y):
            p_lo = max(0, yi - max_step)
            p_hi = min(n_y, yi + max_step + 1)
            pen_slice = trans_pen[(p_lo - yi + max_step) : (p_hi - yi + max_step)]
            cand = prev[p_lo:p_hi] - pen_slice
            bi = int(np.argmax(cand))
            dp[ci, yi] = float(cand[bi]) + float(unary[ci, yi])
            back[ci, yi] = p_lo + bi

    path_yi = np.zeros(n_cols, dtype=np.int32)
    path_yi[-1] = int(np.argmax(dp[-1]))
    for ci in range(n_cols - 2, -1, -1):
        path_yi[ci] = back[ci + 1, path_yi[ci + 1]]

    ys_px = (y_lo + path_yi).astype(np.float64)
    ys_norm = ys_px / float(max(1, sh - 1))

    # Median filter (window=5) removes 1-2px staircase quantization while preserving asymmetric spine drop
    ys_pad = np.pad(ys_norm, 2, mode="edge")
    ys_smooth = np.median(np.stack([ys_pad[i : i + n_cols] for i in range(5)], axis=0), axis=0)

    mean_u = float(np.mean([max(0.0, float(unary[ci, path_yi[ci]])) for ci in range(n_cols)]))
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
) -> list[list[float]]:
    """Ensure every protected text/ink box lies safely inside the 6-point curved polygon."""
    if not protected_boxes_norm:
        return six_pts
    pts = [list(p) for p in six_pts]
    tl, tm, tr, bl, bm, br = pts
    x_min = min(tl[0], bl[0])
    x_max = max(tr[0], br[0])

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
        push = min(0.045, max_top_push)
        for idx in (0, 1, 2):
            pts[idx][1] = round(max(0.0, pts[idx][1] - push), 5)
    if max_bot_push > 0.0:
        push = min(0.045, max_bot_push)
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

        # Guarantee all active-page OCR boxes (incl. bottom page numbers) stay safely inside the boundary
        pts = _apply_text_containment_guard(pts, main_ocr_boxes, pad_y=0.014)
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
    protected_boxes = _augment_boxes_with_connected_ink(small, main_ocr_boxes, sheet_mask, x_bounds=x_active)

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
    work_max_dim: int = 960,
) -> BoundaryDetectionResult:
    """Detect accurate 10-point curved boundaries AND ready-to-dewarp left/right half boundaries
    in ONE pass on the uncorrupted upright 2-page spread image."""
    from .aglaia_plugins.physical_paper_detector import detect_spread_gutter_line

    h, w = bgr.shape[:2]
    scale = min(1.0, float(work_max_dim) / float(max(h, w)))
    small = (
        cv2.resize(bgr, (max(32, int(round(w * scale))), max(32, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
        if scale < 1.0
        else bgr
    )

    ocr_boxes = text_boxes_norm if text_boxes_norm is not None else detect_text_boxes_vision(bgr)
    gx_top, gx_bot, g_conf = detect_spread_gutter_line(bgr)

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

    left_ocr = [
        b for b in ocr_boxes if 0.5 * (b[0] + b[2]) < (gx_top * (1.0 - 0.5 * (b[1] + b[3])) + gx_bot * (0.5 * (b[1] + b[3])))
    ]
    right_ocr = [
        b for b in ocr_boxes if 0.5 * (b[0] + b[2]) >= (gx_top * (1.0 - 0.5 * (b[1] + b[3])) + gx_bot * (0.5 * (b[1] + b[3])))
    ]

    xr_l_seed = (0.12, max(0.25, gx_mid - 0.05))
    xr_r_seed = (min(0.75, gx_mid + 0.05), 0.88)
    paper_lab_l = _estimate_paper_lab(small, left_ocr, x_range=xr_l_seed)
    paper_lab_r = _estimate_paper_lab(small, right_ocr, x_range=xr_r_seed)
    paper_lab_avg = tuple(0.5 * (paper_lab_l[i] + paper_lab_r[i]) for i in range(4))
    finger_mask = _detect_finger_mask_small(small, (paper_lab_avg[0], paper_lab_avg[1], paper_lab_avg[2]))

    # Augment left & right protected boxes with connected-paper high-contrast ink (protects □ & page numbers!)
    sheet_l = _build_connected_paper_sheet_mask(small, paper_lab_l, seed_x_range=xr_l_seed)
    sheet_r = _build_connected_paper_sheet_mask(small, paper_lab_r, seed_x_range=xr_r_seed)
    left_prot = _augment_boxes_with_connected_ink(small, left_ocr, sheet_l, x_bounds=(0.0, gx_mid - 0.004))
    right_prot = _augment_boxes_with_connected_ink(small, right_ocr, sheet_r, x_bounds=(gx_mid + 0.004, 1.0))

    xl_t, xl_b, c_left = _solve_outer_side_line(
        small, "left", paper_lab_l, finger_mask, left_prot, (0.0, max(0.20, gx_mid - 0.14))
    )
    xr_t, xr_b, c_right = _solve_outer_side_line(
        small, "right", paper_lab_r, finger_mask, right_prot, (min(0.80, gx_mid + 0.14), 1.0)
    )
    x_left = (xl_t, xl_b)
    x_right = (xr_t, xr_b)

    ltx, lty, c_lt = _track_arch_curve_viterbi(small, "top", x_left, gutter_line, paper_lab_l, finger_mask, left_prot, n_cols=36)
    lbx, lby, c_lb = _track_arch_curve_viterbi(small, "bottom", x_left, gutter_line, paper_lab_l, finger_mask, left_prot, n_cols=36)
    rtx, rty, c_rt = _track_arch_curve_viterbi(small, "top", gutter_line, x_right, paper_lab_r, finger_mask, right_prot, n_cols=36)
    rbx, rby, c_rb = _track_arch_curve_viterbi(small, "bottom", gutter_line, x_right, paper_lab_r, finger_mask, right_prot, n_cols=36)

    l_six = _apply_text_containment_guard(_fit_six_points_from_arch_curves(x_left, gutter_line, ltx, lty, lbx, lby), left_prot)
    r_six = _apply_text_containment_guard(_fit_six_points_from_arch_curves(gutter_line, x_right, rtx, rty, rbx, rby), right_prot)

    # Shared spine endpoints: use max(top_y) / min(bot_y) at the V-notch so neither half captures
    # black desk above/below the spine V-dip, and step 0.35% away from the pitch-black binding crease
    # (guarded by OCR boxes) so no dark spine hairline triggers border-residue false alarms.
    tm_x = round(0.5 * (l_six[2][0] + r_six[0][0]), 5)
    tm_y = round(max(l_six[2][1], r_six[0][1]), 5)
    bm_x = round(0.5 * (l_six[5][0] + r_six[3][0]), 5)
    bm_y = round(min(l_six[5][1], r_six[3][1]), 5)

    crease_pad = 0.0035
    l_max_txt = max((b[2] for b in left_ocr), default=0.0) + 0.004
    r_min_txt = min((b[0] for b in right_ocr), default=1.0) - 0.004
    l_six[2] = [round(max(l_max_txt, tm_x - crease_pad), 5), tm_y]
    l_six[5] = [round(max(l_max_txt, bm_x - crease_pad), 5), bm_y]
    r_six[0] = [round(min(r_min_txt, tm_x + crease_pad), 5), tm_y]
    r_six[3] = [round(min(r_min_txt, bm_x + crease_pad), 5), bm_y]

    ten_pts = [
        l_six[0],       # 0: TL
        l_six[1],       # 1: TLM
        [tm_x, tm_y],   # 2: TM (shared spine V-notch top)
        r_six[1],       # 3: TRM
        r_six[2],       # 4: TR
        l_six[3],       # 5: BL
        l_six[4],       # 6: BLM
        [bm_x, bm_y],   # 7: BM (shared spine V-notch bottom)
        r_six[4],       # 8: BRM
        r_six[5],       # 9: BR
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
                devs.append(float(np.percentile(np.abs(ys - np.polyval(c, xs)), 95)))
        return float(np.median(devs)) if devs else 999.0

    grid_final = base_grid
    w_arc_3d = w_arc_base
    twosided_params: Optional[tuple[float, ...]] = None
    six_out_roi = six0_px

    if writing_mode == "horizontal":
        err_before = _line_straightness_err(_warp_prev(base_grid))
        _, ts_params, _ = _solve_direct_6pt_horizontal(
            base_grid, six0_px, masked_small, w, h, binding_side=boundary.binding_side
        )
        if ts_params is not None:
            xTL_l, xTR_l, xBL_l, xBR_l = float(six0_px[0, 0]), float(six0_px[2, 0]), float(six0_px[3, 0]), float(six0_px[5, 0])
            _, _, _, hTL, hTR, sT, _, _, _, hBL, hBR, sB = ts_params

            # ZERO-DRIFT PHYSICAL ANCHOR: align the refined 2-sided curve height strictly to
            # Stage 2's verified physical top/bottom DP curves, and NEVER allow endpoints or peaks
            # to step outward past the physical paper edge into the dark desk!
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

            # Prevent top curve from rising above physical top edge by more than 0.6% of height
            max_out_px = 0.006 * float(h)
            top_over = float(np.max((phys_top_xy[:, 1] - max_out_px) - (yTp_anc + shape_top)))
            if top_over > 0.0:
                yTp_anc += top_over
            # Prevent bottom curve from dropping below physical bottom edge by more than 0.6% of height
            bot_over = float(np.max((yBp_anc + shape_bot) - (phys_bot_xy[:, 1] + max_out_px)))
            if bot_over > 0.0:
                yBp_anc -= bot_over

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
    else:
        prev_v = _warp_prev(base_grid)
        grid_ref = _refine_ruled_grid_with_lines(base_grid, prev_v, w, h, writing_mode="vertical")
        if grid_ref is not base_grid:
            grid_final = grid_ref

    gx = (grid_final[:, :, 0].astype(np.float64) + 1.0) * 0.5 * float(w - 1)
    gy = (grid_final[:, :, 1].astype(np.float64) + 1.0) * 0.5 * float(h - 1)
    h_arc = float(np.median(np.sum(np.hypot(np.diff(gx, axis=0), np.diff(gy, axis=0)), axis=0)))
    out_h = max(64, int(round(h_arc)))
    out_w = int(np.clip(round(out_h * (w_arc_3d / max(1.0, h_arc))), int(out_h * 0.42), int(out_h * 0.96)))

    v_lin_full = np.linspace(0.0, 1.0, out_h, dtype=np.float64)[:, None]
    if twosided_params is not None:
        xTL, xTR, yTp, hTL, hTR, sT, xBL, xBR, yBp, hBL, hBR, sB = twosided_params
        top_xy, l_top = _eval_twosided_curve_3d(xTL, xTR, yTp, hTL, hTR, sT, out_w, k_depth=2.2)
        bot_xy, l_bot = _eval_twosided_curve_3d(xBL, xBR, yBp, hBL, hBR, sB, out_w, k_depth=2.2)
        alpha_full = float(np.clip(l_bot / max(1.0, l_top), 0.78, 1.28))
        v_proj_full = v_lin_full / (v_lin_full + (1.0 - v_lin_full) * alpha_full)
        map_x = ((1.0 - v_proj_full) * top_xy[None, :, 0] + v_proj_full * bot_xy[None, :, 0] + float(rx0)).astype(np.float32)
        map_y = ((1.0 - v_proj_full) * top_xy[None, :, 1] + v_proj_full * bot_xy[None, :, 1] + float(ry0)).astype(np.float32)
    else:
        c_src = np.arange(gw, dtype=np.float64)
        c_dst = np.linspace(0.0, float(gw - 1), out_w, dtype=np.float64)
        top_x = np.interp(c_dst, c_src, gx[0, :])
        top_y = np.interp(c_dst, c_src, gy[0, :])
        bot_x = np.interp(c_dst, c_src, gx[-1, :])
        bot_y = np.interp(c_dst, c_src, gy[-1, :])
        l_top = float(np.sum(np.hypot(np.diff(top_x), np.diff(top_y))))
        l_bot = float(np.sum(np.hypot(bot_x[1:] - bot_x[:-1], bot_y[1:] - bot_y[:-1])))
        alpha_full = float(np.clip(l_bot / max(1.0, l_top), 0.78, 1.28))
        v_proj_full = v_lin_full / (v_lin_full + (1.0 - v_lin_full) * alpha_full)
        map_x = ((1.0 - v_proj_full) * top_x[None, :] + v_proj_full * bot_x[None, :] + float(rx0)).astype(np.float32)
        map_y = ((1.0 - v_proj_full) * top_y[None, :] + v_proj_full * bot_y[None, :] + float(ry0)).astype(np.float32)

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
