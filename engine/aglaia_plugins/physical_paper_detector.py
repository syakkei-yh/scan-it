"""Stage A: Physical paper boundary, top/bottom curved edges, spread gutter, and finger/clip masking.

Implements Aglaia's AbstractImageProcessor contract (ReplayTrait.COORDINATE) so upstream
paper-quad & edge geometry composes seamlessly with downstream 3D cubic-sheet dewarping
in Aglaia's single-pass Smart Replay.
"""
from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Any, ClassVar, Optional

import cv2
import numpy as np
from PIL import Image

def _to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


try:
    from aglaia.plugin_api import (
        AbstractImageProcessor,
        AbstractProcessorOption,
        ImageBuffer,
        ImageType,
        ReplayTrait,
        add_erase,
        option_bool,
        option_enum,
        option_float,
        to_gray,
    )
    from aglaia.processors.replay_transform import AffineTransform

    _HAS_AGLAIA = True
except ImportError:
    _HAS_AGLAIA = False
    to_gray = _to_gray  # type: ignore[assignment]

try:
    from aglaia.meta_schema import MetaKind, declare_meta

    declare_meta("paper_quad", MetaKind.OPAQUE)
    declare_meta("paper_top_poly", MetaKind.OPAQUE)
    declare_meta("paper_bot_poly", MetaKind.OPAQUE)
    declare_meta("paper_confidence", MetaKind.SCALAR)
    declare_meta("finger_detected", MetaKind.SCALAR)
    declare_meta("gutter_x_norm", MetaKind.SCALAR)
except Exception:
    pass


def detect_document_quad_vision(bgr: np.ndarray) -> Optional[np.ndarray]:
    """Use macOS Vision VNDetectDocumentSegmentationRequest to locate the physical paper sheet."""
    try:
        import objc
        import Vision
        from Foundation import NSData

        h, w = bgr.shape[:2]
        scale = min(1.0, 1024.0 / float(max(h, w)))
        small = (
            cv2.resize(bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
            if scale < 1.0
            else bgr
        )
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        buf = io.BytesIO()
        Image.fromarray(rgb).save(buf, format="JPEG", quality=88)

        with objc.autorelease_pool():
            data = NSData.dataWithBytes_length_(buf.getvalue(), len(buf.getvalue()))
            req = Vision.VNDetectDocumentSegmentationRequest.alloc().init()
            handler = Vision.VNImageRequestHandler.alloc().initWithData_options_(data, None)
            ok, _ = handler.performRequests_error_([req], None)
            if not ok or not req.results():
                return None
            obs = req.results()[0]
            if float(obs.confidence()) < 0.35:
                return None
            # Vision normalized coords have bottom-left origin; flip Y to top-left image coords.
            pts = np.array(
                [
                    [obs.topLeft().x * w, (1.0 - obs.topLeft().y) * h],
                    [obs.topRight().x * w, (1.0 - obs.topRight().y) * h],
                    [obs.bottomRight().x * w, (1.0 - obs.bottomRight().y) * h],
                    [obs.bottomLeft().x * w, (1.0 - obs.bottomLeft().y) * h],
                ],
                dtype=np.float64,
            )
            return order_quad_points(pts)
    except Exception:
        return None


def order_quad_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 points as [TL, TR, BR, BL]."""
    pts = np.asarray(pts, dtype=np.float64).reshape(4, 2)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    return np.array(
        [
            pts[np.argmin(s)],
            pts[np.argmin(d)],
            pts[np.argmax(s)],
            pts[np.argmax(d)],
        ],
        dtype=np.float64,
    )


def detect_paper_mask_opencv(bgr: np.ndarray) -> tuple[np.ndarray, float]:
    """Fallback paper-sheet binary mask using LAB brightness & low-saturation paper prior."""
    h, w = bgr.shape[:2]
    scale = min(1.0, 640.0 / float(max(h, w)))
    small = (
        cv2.resize(bgr, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
        if scale < 1.0
        else bgr
    )
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
    l_ch = lab[:, :, 0]
    blur = cv2.GaussianBlur(l_ch, (9, 9), 0)
    # Otsu separates bright paper from darker desk/background.
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    closed = cv2.morphologyEx(closed, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))

    cnts, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return np.full((h, w), 255, dtype=np.uint8), 0.0

    largest = max(cnts, key=cv2.contourArea)
    area_ratio = float(cv2.contourArea(largest)) / float(small.shape[0] * small.shape[1])
    if area_ratio < 0.25 or area_ratio > 0.99:
        return np.full((h, w), 255, dtype=np.uint8), 0.2

    mask_small = np.zeros(small.shape[:2], dtype=np.uint8)
    cv2.drawContours(mask_small, [largest], -1, 255, thickness=cv2.FILLED)
    mask = cv2.resize(mask_small, (w, h), interpolation=cv2.INTER_NEAREST)
    return mask, float(np.clip(area_ratio, 0.3, 0.95))


def extract_paper_top_bottom_curves(
    bgr: np.ndarray,
    quad: Optional[np.ndarray] = None,
    n_samples: int = 24,
) -> tuple[list[float], list[float], float]:
    """Fit cubic polynomials y_top(x_norm), y_bot(x_norm) along the physical paper's top & bottom arch.

    x_norm is in [0, 1] across image width; y is in [0, 1] fraction of image height.
    Returns (top_coeffs, bot_coeffs, confidence).
    """
    h, w = bgr.shape[:2]
    mask, conf = detect_paper_mask_opencv(bgr)

    if quad is not None:
        x_min = max(0, int(min(quad[0, 0], quad[3, 0])))
        x_max = min(w - 1, int(max(quad[1, 0], quad[2, 0])))
    else:
        x_min, x_max = int(w * 0.04), int(w * 0.96)

    if x_max - x_min < max(40, int(w * 0.2)):
        return [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], 0.0

    xs_sample = np.linspace(x_min, x_max, n_samples).astype(int)
    top_pts: list[tuple[float, float]] = []
    bot_pts: list[tuple[float, float]] = []
    for x in xs_sample:
        col = np.flatnonzero(mask[:, x] > 127)
        if col.size < max(20, int(h * 0.25)):
            continue
        top_pts.append((float(x) / float(w), float(col[0]) / float(h)))
        bot_pts.append((float(x) / float(w), float(col[-1]) / float(h)))

    if len(top_pts) < 6:
        if quad is not None:
            # Linear fallback from Vision quad
            t_x = np.array([quad[0, 0] / w, quad[1, 0] / w])
            t_y = np.array([quad[0, 1] / h, quad[1, 1] / h])
            b_x = np.array([quad[3, 0] / w, quad[2, 0] / w])
            b_y = np.array([quad[3, 1] / h, quad[2, 1] / h])
            t_lin = np.polyfit(t_x, t_y, 1)
            b_lin = np.polyfit(b_x, b_y, 1)
            return [0.0, 0.0, float(t_lin[0]), float(t_lin[1])], [0.0, 0.0, float(b_lin[0]), float(b_lin[1])], 0.5
        return [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], 0.0

    tx = np.array([p[0] for p in top_pts], dtype=np.float64)
    ty = np.array([p[1] for p in top_pts], dtype=np.float64)
    bx = np.array([p[0] for p in bot_pts], dtype=np.float64)
    by = np.array([p[1] for p in bot_pts], dtype=np.float64)

    # Robust 2-pass cubic fit (reject outliers from fingers/clips on the edge)
    def _robust_cubic(x_arr: np.ndarray, y_arr: np.ndarray) -> list[float]:
        deg = min(3, len(x_arr) - 1)
        c = np.polyfit(x_arr, y_arr, deg)
        resid = np.abs(y_arr - np.polyval(c, x_arr))
        med = float(np.median(resid)) + 1e-4
        inliers = resid <= max(0.025, 2.5 * med)
        if int(np.sum(inliers)) >= 5:
            c = np.polyfit(x_arr[inliers], y_arr[inliers], min(3, int(np.sum(inliers)) - 1))
        padded = np.zeros(4, dtype=np.float64)
        padded[4 - len(c) :] = c
        return [float(v) for v in padded]

    return _robust_cubic(tx, ty), _robust_cubic(bx, by), max(conf, 0.65)


def detect_spread_gutter_line(
    bgr: np.ndarray,
    *,
    ocr_boxes_norm: Optional[list[tuple[float, float, float, float]]] = None,
) -> tuple[float, float, float]:
    """Detect the central binding gutter line x(y) in a 2-page spread.

    Combines four complementary physical cues so dense heading/checkbox columns near the
    spine or asymmetric cast shadows can never fool the seam detector:
      1. Illumination-normalized top & bottom physical paper-edge V-notches.
      2. Text-erased illumination valley (morphological closing removes printed ink before
         measuring the shadow trough, so dark bold text never mimics a gutter).
      3. Text-free column score (morphological blackhat penalizes columns containing printed
         characters/checkboxes).
      4. OCR inter-page whitespace gap (when `ocr_boxes_norm` is supplied).

    Returns (gx_top_norm, gx_bot_norm, confidence) with x coords in [0.35, 0.65].
    """
    gray = to_gray(bgr)
    h, w = gray.shape[:2]
    scale = min(1.0, 800.0 / float(max(h, w)))
    small = cv2.resize(
        gray, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA
    )
    sh, sw = small.shape[:2]

    x0, x1 = int(sw * 0.35), int(sw * 0.65)
    if x1 - x0 < 12 or sh < 24:
        return 0.5, 0.5, 0.0

    n_cols = x1 - x0

    # Cue 1: Top & bottom physical V-notch detection on the paper silhouette
    v_top_x: Optional[float] = None
    v_top_w: float = 0.0
    v_bot_x: Optional[float] = None
    v_bot_w: float = 0.0
    try:
        sigma_sil = max(16.0, float(min(sw, sh)) * 0.08)
        bg_sil = cv2.GaussianBlur(small.astype(np.float32), (0, 0), sigmaX=sigma_sil)
        l_norm_sil = np.clip(small.astype(np.float32) / np.maximum(bg_sil, 30.0) * 195.0, 0.0, 255.0)
        sil_blend = np.clip(0.5 * small.astype(np.float32) + 0.5 * l_norm_sil, 0.0, 255.0).astype(np.uint8)
        blur_m = cv2.GaussianBlur(sil_blend, (7, 7), 0)
        _, mask_m = cv2.threshold(blur_m, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        mask_m = cv2.morphologyEx(mask_m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
        mask_m = cv2.morphologyEx(mask_m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        cnts_m, _ = cv2.findContours(mask_m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts_m:
            largest_m = max(cnts_m, key=cv2.contourArea)
            sil = np.zeros_like(mask_m)
            cv2.drawContours(sil, [largest_m], -1, 255, thickness=cv2.FILLED)

            vx0, vx1 = int(sw * 0.38), int(sw * 0.62)
            y_tops = np.full(vx1 - vx0, np.nan, dtype=np.float32)
            y_bots = np.full(vx1 - vx0, np.nan, dtype=np.float32)
            for idx_c, xx in enumerate(range(vx0, vx1)):
                ys = np.flatnonzero(sil[:, xx] > 0)
                if ys.size >= int(sh * 0.35):
                    y_tops[idx_c] = float(ys[0])
                    y_bots[idx_c] = float(ys[-1])

            if np.count_nonzero(np.isfinite(y_tops)) >= max(10, int((vx1 - vx0) * 0.6)):
                # Fill any isolated NaNs via linear interp and smooth gently
                valid_i = np.flatnonzero(np.isfinite(y_tops))
                all_i = np.arange(vx1 - vx0)
                yt = np.interp(all_i, valid_i, y_tops[valid_i]).astype(np.float32)
                yb = np.interp(all_i, valid_i, y_bots[valid_i]).astype(np.float32)
                k_v = max(5, (int((vx1 - vx0) * 0.05) | 1))
                yt_s = cv2.GaussianBlur(yt.reshape(1, -1), (k_v, 1), 0).ravel()
                yb_s = cv2.GaussianBlur(yb.reshape(1, -1), (k_v, 1), 0).ravel()

                # Top V-notch: local maximum of y_top (dipping downward into the spine)
                ti = int(np.argmax(yt_s))
                wing = max(6, int((vx1 - vx0) * 0.22))
                l_ref_t = float(np.min(yt_s[max(0, ti - wing) : max(1, ti)])) if ti > 2 else float(yt_s[ti])
                r_ref_t = float(np.min(yt_s[min(len(yt_s) - 1, ti + 1) : min(len(yt_s), ti + wing + 1)])) if ti < len(yt_s) - 3 else float(yt_s[ti])
                depth_t = float(yt_s[ti]) - 0.5 * (l_ref_t + r_ref_t)
                if depth_t >= max(4.0, sh * 0.010) and 2 <= ti <= len(yt_s) - 3 and float(yt_s[ti]) < sh * 0.28:
                    v_top_x = float(vx0 + ti) / float(sw)
                    v_top_w = float(np.clip(depth_t / (sh * 0.025), 0.6, 2.2))

                # Bottom inverted V-notch: local minimum of y_bot (dipping upward into the spine)
                bi = int(np.argmin(yb_s))
                l_ref_b = float(np.max(yb_s[max(0, bi - wing) : max(1, bi)])) if bi > 2 else float(yb_s[bi])
                r_ref_b = float(np.max(yb_s[min(len(yb_s) - 1, bi + 1) : min(len(yb_s), bi + wing + 1)])) if bi < len(yb_s) - 3 else float(yb_s[bi])
                depth_b = 0.5 * (l_ref_b + r_ref_b) - float(yb_s[bi])
                if depth_b >= max(4.0, sh * 0.010) and 2 <= bi <= len(yb_s) - 3 and float(yb_s[bi]) > sh * 0.72:
                    v_bot_x = float(vx0 + bi) / float(sw)
                    v_bot_w = float(np.clip(depth_b / (sh * 0.025), 0.6, 2.2))
    except Exception:
        pass

    # Cue 2: Text-erased background luminance (prevents bold text columns from mimicking spine shadow)
    se_text = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    bg_small = cv2.morphologyEx(small, cv2.MORPH_CLOSE, se_text).astype(np.float32)

    # Cue 3: High-frequency printed ink map (spine seam sits in a text-free gap between pages)
    bh_small = cv2.morphologyEx(small, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)))
    ink_bin = (bh_small > 22).astype(np.float32)

    band_ranges = [
        (0.10, 0.28),
        (0.24, 0.44),
        (0.40, 0.60),
        (0.56, 0.76),
        (0.72, 0.90),
    ]
    xs_norm_cols = (np.arange(x0, x1, dtype=np.float32) / float(sw))
    center_prior = 1.0 - np.abs(np.linspace(-1.0, 1.0, n_cols, dtype=np.float32)) * 0.20

    band_ys: list[float] = []
    band_xs: list[float] = []
    band_ws: list[float] = []
    band_confs: list[float] = []

    # When both physical V-notches are cleanly detected and geometrically consistent
    # (|v_top_x - v_bot_x| <= 0.06), the spine axis is physically locked: restrict band
    # search strictly to ±2.5% around the V-notch line so broad hand shadows or colored
    # appendix pages can NEVER pull the seam away from the real book spine.
    both_v_locked = (
        v_top_x is not None
        and v_bot_x is not None
        and abs(v_top_x - v_bot_x) <= 0.065
    )

    for yf0, yf1 in band_ranges:
        by0 = max(0, int(round(sh * yf0)))
        by1 = min(sh, max(by0 + 8, int(round(sh * yf1))))
        ymid = 0.5 * (yf0 + yf1)

        bg_band = bg_small[by0:by1, x0:x1]
        col_bg = np.mean(bg_band, axis=0)
        k_mean = max(5, (int(n_cols * 0.05) | 1))
        col_bg_s = cv2.GaussianBlur(col_bg.reshape(1, -1), (k_mean, 1), 0).ravel()

        ink_band = ink_bin[by0:by1, x0:x1]
        col_ink = np.mean(ink_band, axis=0)
        k_ink = max(5, (int(n_cols * 0.04) | 1))
        col_ink_s = cv2.GaussianBlur(col_ink.reshape(1, -1), (k_ink, 1), 0).ravel()

        # Local valley depth relative to wide neighborhood resists broad cast shadows on one page
        k_wide = max(15, (int(n_cols * 0.30) | 1))
        col_bg_wide = cv2.GaussianBlur(col_bg_s.reshape(1, -1), (k_wide, 1), 0).ravel()
        local_trough = np.maximum(0.0, col_bg_wide - col_bg_s)
        local_dark = local_trough / (float(np.max(local_trough)) + 1e-5)
        global_dark = (np.max(col_bg_s) - col_bg_s) / (float(np.ptp(col_bg_s)) + 1e-5)
        dark_score = 0.65 * local_dark + 0.35 * global_dark
        # Strong penalty wherever printed text/checkboxes exist
        text_free_score = np.clip(1.0 - col_ink_s / max(0.035, float(np.percentile(col_ink_s, 90)) + 1e-4), 0.0, 1.0)

        # Cue 4: OCR inter-page whitespace gap (boosts clean gap between left & right page blocks)
        ocr_adj = np.zeros(n_cols, dtype=np.float32)
        if ocr_boxes_norm and len(ocr_boxes_norm) >= 6:
            band_boxes = [b for b in ocr_boxes_norm if b[3] >= yf0 and b[1] <= yf1]
            if band_boxes:
                b_x0 = np.asarray([b[0] for b in band_boxes], dtype=np.float32)
                b_x1 = np.asarray([b[2] for b in band_boxes], dtype=np.float32)
                b_cx = 0.5 * (b_x0 + b_x1)
                # Vectorized across candidate columns xs_norm_cols: shape (n_boxes, n_cols)
                xs_row = xs_norm_cols[None, :]
                crosses = (b_x0[:, None] + 0.005 < xs_row) & (xs_row < b_x1[:, None] - 0.005)
                cross_frac = np.mean(crosses, axis=0).astype(np.float32)
                has_left = np.any(b_cx[:, None] < xs_row, axis=0)
                has_right = np.any(b_cx[:, None] > xs_row, axis=0)
                both_sides = has_left & has_right
                ocr_gap_score = np.where(both_sides, np.clip(1.0 - cross_frac * 2.5, 0.0, 1.0), 0.0).astype(np.float32)
                ocr_adj = 0.22 * ocr_gap_score - 0.45 * cross_frac

        # Optional Gaussian guide from detected physical V-notches
        if both_v_locked:
            x_v_pred = float(v_top_x) * (1.0 - ymid) + float(v_bot_x) * ymid
            v_prior = np.exp(-0.5 * ((xs_norm_cols - x_v_pred) / 0.015) ** 2).astype(np.float32)
            score = 0.30 * dark_score + 0.35 * text_free_score + 0.35 * v_prior + ocr_adj
            # Hard mask outside ±2.5% of the physical V-notch spine line
            score = np.where(np.abs(xs_norm_cols - x_v_pred) <= 0.025, score, -1.0)
        elif v_top_x is not None or v_bot_x is not None:
            x_v_pred = v_top_x if v_top_x is not None else float(v_bot_x)
            v_prior = np.exp(-0.5 * ((xs_norm_cols - x_v_pred) / 0.035) ** 2).astype(np.float32)
            score = 0.42 * dark_score + 0.34 * text_free_score + 0.24 * v_prior + ocr_adj
            score = np.where(np.abs(xs_norm_cols - x_v_pred) <= 0.065, score, -1.0)
        else:
            score = 0.52 * dark_score + 0.38 * text_free_score + 0.10 * center_prior + ocr_adj

        best_idx = int(np.argmax(score))
        gx_b = float(x0 + best_idx) / float(sw)
        valley_drop = float(np.percentile(col_bg_s, 85) - col_bg_s[best_idx])
        c_b = float(np.clip(valley_drop / 32.0, 0.0, 1.0))

        band_ys.append(ymid)
        band_xs.append(gx_b)
        band_ws.append(max(0.15, c_b * (0.5 + 0.5 * float(text_free_score[best_idx]))))
        band_confs.append(max(c_b, 0.85 if both_v_locked else 0.0))

    # Anchor linear fit with physical V-notches when cleanly detected
    if v_top_x is not None:
        band_ys.append(0.04)
        band_xs.append(v_top_x)
        band_ws.append(v_top_w * 1.4)
        band_confs.append(min(1.0, v_top_w))
    if v_bot_x is not None:
        band_ys.append(0.96)
        band_xs.append(v_bot_x)
        band_ws.append(v_bot_w * 1.4)
        band_confs.append(min(1.0, v_bot_w))

    ys_arr = np.asarray(band_ys, dtype=np.float64)
    xs_arr = np.asarray(band_xs, dtype=np.float64)
    ws_arr = np.asarray(band_ws, dtype=np.float64)

    # Weighted 2-pass linear fit x(y) = slope * y + intercept to reject outlier bands
    def _wfit(y_a: np.ndarray, x_a: np.ndarray, w_a: np.ndarray) -> tuple[float, float]:
        if len(y_a) < 2:
            return 0.0, float(np.median(x_a)) if len(x_a) else 0.5
        coef = np.polyfit(y_a, x_a, 1, w=np.sqrt(w_a))
        return float(coef[0]), float(coef[1])

    slope, intercept = _wfit(ys_arr, xs_arr, ws_arr)
    resid = np.abs(xs_arr - (slope * ys_arr + intercept))
    inliers = resid <= max(0.025, 2.0 * float(np.median(resid)) + 0.004)
    if int(np.sum(inliers)) >= 2:
        slope, intercept = _wfit(ys_arr[inliers], xs_arr[inliers], ws_arr[inliers])

    # Clamp maximum physical spine tilt across spread height (<= 8% of width)
    x_mid = slope * 0.5 + intercept
    slope = float(np.clip(slope, -0.08, 0.08))
    gx_top = float(np.clip(x_mid - 0.5 * slope, 0.35, 0.65))
    gx_bot = float(np.clip(x_mid + 0.5 * slope, 0.35, 0.65))

    inlier_confs = [band_confs[i] for i in range(len(band_confs)) if inliers[i]]
    base_conf = float(np.median(inlier_confs)) if inlier_confs else float(np.median(band_confs))
    spread_pen = float(np.clip(1.0 - float(np.median(resid)) * 6.0, 0.35, 1.0))
    conf = float(np.clip(base_conf * spread_pen, 0.0, 1.0))
    return round(gx_top, 5), round(gx_bot, 5), round(conf, 4)


def detect_spread_gutter_x(bgr: np.ndarray) -> tuple[float, float]:
    """Detect the central binding gutter X position in a 2-page spread.

    Wrapper around detect_spread_gutter_line returning (gutter_x_norm in [0.35, 0.65], conf).
    """
    gx_top, gx_bot, conf = detect_spread_gutter_line(bgr)
    return round(0.5 * (gx_top + gx_bot), 5), conf


def _detect_spread_paper_mask(bgr: np.ndarray, max_dim: int = 640) -> tuple[np.ndarray, float]:
    """Build an illumination-normalized binary paper mask for a 2-page book spread.

    Unlike single-page Otsu, handles dark spine valleys and uneven overhead lighting so
    both left and right pages are captured as a unified spread mask.
    """
    h, w = bgr.shape[:2]
    scale = min(1.0, float(max_dim) / float(max(h, w)))
    sw = max(32, int(round(w * scale)))
    sh = max(32, int(round(h * scale)))
    small = cv2.resize(bgr, (sw, sh), interpolation=cv2.INTER_AREA) if scale < 1.0 else bgr

    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
    l_ch = lab[:, :, 0].astype(np.float32)
    a_ch = lab[:, :, 1].astype(np.float32) - 128.0
    b_ch = lab[:, :, 2].astype(np.float32) - 128.0
    chroma = np.hypot(a_ch, b_ch)

    # Illumination-normalized L (flattens overhead falloff while preserving desk-vs-paper step)
    sigma = max(18.0, float(min(sw, sh)) * 0.09)
    bg_l = cv2.GaussianBlur(l_ch, (0, 0), sigmaX=sigma)
    l_norm = np.clip(l_ch / np.maximum(bg_l, 35.0) * 195.0, 0.0, 255.0)
    l_blend = np.clip(0.65 * l_ch + 0.35 * l_norm, 0.0, 255.0).astype(np.uint8)

    blur = cv2.GaussianBlur(l_blend, (7, 7), 0)
    otsu_val, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Reject highly saturated desk/table and warm skin/hand pixels that happen to be bright
    inner = lab[int(sh * 0.15) : int(sh * 0.85), int(sw * 0.15) : int(sw * 0.85)]
    inner_a = inner[:, :, 1].astype(np.float32) - 128.0
    inner_b = inner[:, :, 2].astype(np.float32) - 128.0
    paper_a_med = float(np.median(inner_a))
    paper_b_med = float(np.median(inner_b))
    paper_chroma_med = float(np.median(np.hypot(inner_a, inner_b)))
    not_sat_desk = chroma <= max(24.0, paper_chroma_med + 14.0)
    not_skin_hand = ~((a_ch > paper_a_med + 7.5) & (b_ch > paper_b_med + 5.0))
    mask_s = np.where((thresh > 0) & not_sat_desk & not_skin_hand, 255, 0).astype(np.uint8)

    # Bridge dark spine valleys horizontally and fill interior text/diagram holes
    k_close_h = cv2.getStructuringElement(cv2.MORPH_RECT, (max(15, int(sw * 0.04) | 1), 9))
    mask_s = cv2.morphologyEx(mask_s, cv2.MORPH_CLOSE, k_close_h)
    k_close_e = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    mask_s = cv2.morphologyEx(mask_s, cv2.MORPH_CLOSE, k_close_e)
    mask_s = cv2.morphologyEx(mask_s, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))

    cnts, _ = cv2.findContours(mask_s, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return np.full((sh, sw), 255, dtype=np.uint8), 0.15

    # Keep the largest 1 or 2 page contours (in case a very deep spine split the two halves)
    total_area = float(sh * sw)
    cnts_sorted = sorted(cnts, key=cv2.contourArea, reverse=True)
    kept = [c for c in cnts_sorted[:2] if cv2.contourArea(c) >= total_area * 0.10]
    if not kept:
        kept = [cnts_sorted[0]]

    out_s = np.zeros((sh, sw), dtype=np.uint8)
    for c in kept:
        cv2.drawContours(out_s, [c], -1, 255, thickness=cv2.FILLED)

    area_ratio = float(np.count_nonzero(out_s)) / total_area
    if area_ratio < 0.20 or area_ratio > 0.992:
        return np.full((sh, sw), 255, dtype=np.uint8), 0.20

    # Confidence higher when Otsu separation is crisp and paper area is in realistic spread range
    sep_conf = float(np.clip((float(np.percentile(l_blend, 75)) - float(otsu_val)) / 35.0, 0.25, 1.0))
    area_conf = float(np.clip(area_ratio * 1.15, 0.35, 0.95))
    return out_s, round(0.5 * sep_conf + 0.5 * area_conf, 4)


def detect_spread_ten_points(
    bgr: np.ndarray,
    book_prior: Optional[dict[str, Any]] = None,
) -> tuple[list[list[float]], float]:
    """Detect 10 normalized spread control points on an upright 2-page spread image.

    Point order: [TL, TLM, TM, TRM, TR, BL, BLM, BM, BRM, BR]
      - 0..4: top edge L->R, with index 2 = spine top (TM)
      - 5..9: bottom edge L->R, with index 7 = spine bottom (BM)

    Uses the unified multi-signal Book Boundary Engine (Inside-Out Top-Sheet outer-edge
    RANSAC + Viterbi DP curved top/bottom arches + OCR text-containment guard) with
    automatic fallback to illumination-normalized Otsu mask when confidence is low.
    """
    try:
        from ..book_boundary_engine import detect_spread_ten_points_v2

        v2 = detect_spread_ten_points_v2(bgr, book_prior=book_prior)
        if v2.ten_points_norm is not None and len(v2.ten_points_norm) == 10 and v2.confidence >= 0.38:
            return v2.ten_points_norm, v2.confidence
    except Exception:
        pass

    mask_s, mask_conf = _detect_spread_paper_mask(bgr, max_dim=640)
    sh, sw = mask_s.shape[:2]
    gx_top, gx_bot, g_conf = detect_spread_gutter_line(bgr)

    # 1. Estimate vertical extent and left/right outer tilted edges from paper mask
    row_has = np.any(mask_s > 127, axis=1)
    valid_rows = np.flatnonzero(row_has)
    if valid_rows.size < max(16, int(sh * 0.20)):
        y_min_s, y_max_s = int(sh * 0.04), int(sh * 0.96)
    else:
        y_min_s, y_max_s = int(valid_rows[0]), int(valid_rows[-1])

    span_y = max(16, y_max_s - y_min_s)
    ys_edge = np.linspace(y_min_s + int(span_y * 0.12), y_max_s - int(span_y * 0.12), 24).astype(int)
    left_edge_pts: list[tuple[float, float]] = []
    right_edge_pts: list[tuple[float, float]] = []
    for y in ys_edge:
        cols = np.flatnonzero(mask_s[y, :] > 127)
        if cols.size < max(16, int(sw * 0.25)):
            continue
        left_edge_pts.append((float(y) / float(sh - 1), float(cols[0]) / float(sw - 1)))
        right_edge_pts.append((float(y) / float(sh - 1), float(cols[-1]) / float(sw - 1)))

    def _fit_edge_line(pts: list[tuple[float, float]], default_x: float) -> tuple[float, float]:
        if len(pts) < 4:
            return 0.0, default_x
        ya = np.array([p[0] for p in pts], dtype=np.float64)
        xa = np.array([p[1] for p in pts], dtype=np.float64)
        c = np.polyfit(ya, xa, 1)
        resid = np.abs(xa - np.polyval(c, ya))
        inl = resid <= max(0.02, 2.2 * float(np.median(resid)) + 1e-4)
        if int(np.sum(inl)) >= 4:
            c = np.polyfit(ya[inl], xa[inl], 1)
        slope = float(np.clip(c[0], -0.14, 0.14))
        xm = float(np.median(xa[inl])) if int(np.sum(inl)) >= 4 else float(np.median(xa))
        ym = float(np.median(ya[inl])) if int(np.sum(inl)) >= 4 else float(np.median(ya))
        return slope, xm - slope * ym

    l_slope, l_int = _fit_edge_line(left_edge_pts, 0.03)
    r_slope, r_int = _fit_edge_line(right_edge_pts, 0.97)

    y_top_init = float(y_min_s) / float(max(1, sh - 1))
    y_bot_init = float(y_max_s) / float(max(1, sh - 1))
    x_tl = float(np.clip(l_slope * y_top_init + l_int, 0.0, gx_top - 0.14))
    x_bl = float(np.clip(l_slope * y_bot_init + l_int, 0.0, gx_bot - 0.14))
    x_tr = float(np.clip(r_slope * y_top_init + r_int, gx_top + 0.14, 1.0))
    x_br = float(np.clip(r_slope * y_bot_init + r_int, gx_bot + 0.14, 1.0))

    # 2. Independent left/right top & bottom curve arch estimation
    def _fit_half_curves(
        x_start: float, x_end: float
    ) -> tuple[np.ndarray, np.ndarray, float]:
        xs_s = np.linspace(
            max(0, int(round((x_start + 0.015) * (sw - 1)))),
            min(sw - 1, int(round((x_end - 0.015) * (sw - 1)))),
            20,
        ).astype(int)
        t_pts: list[tuple[float, float]] = []
        b_pts: list[tuple[float, float]] = []
        for x in xs_s:
            rows = np.flatnonzero(mask_s[:, x] > 127)
            if rows.size < max(16, int(sh * 0.25)):
                continue
            xn = float(x) / float(max(1, sw - 1))
            t_pts.append((xn, float(rows[0]) / float(max(1, sh - 1))))
            b_pts.append((xn, float(rows[-1]) / float(max(1, sh - 1))))

        def _robust_quad(
            pts: list[tuple[float, float]], default_y: float, is_top: bool
        ) -> tuple[np.ndarray, float]:
            if len(pts) < 5:
                return np.array([0.0, 0.0, default_y], dtype=np.float64), 0.25
            xa = np.array([p[0] for p in pts], dtype=np.float64)
            ya = np.array([p[1] for p in pts], dtype=np.float64)
            # Pre-filter finger/shadow notches that bite inward from the true outer paper edge
            if is_top:
                ref_y = float(np.percentile(ya, 30))
                keep = ya <= ref_y + 0.055
            else:
                ref_y = float(np.percentile(ya, 70))
                keep = ya >= ref_y - 0.055
            if int(np.sum(keep)) >= 5:
                xa, ya = xa[keep], ya[keep]
            deg = min(2, len(xa) - 1)
            c = np.polyfit(xa, ya, deg)
            resid = np.abs(ya - np.polyval(c, xa))
            inl = resid <= max(0.015, 2.0 * float(np.median(resid)) + 1e-4)
            if int(np.sum(inl)) >= 4:
                c = np.polyfit(xa[inl], ya[inl], min(2, int(np.sum(inl)) - 1))
            out_c = np.zeros(3, dtype=np.float64)
            out_c[3 - len(c) :] = c
            fit_conf = float(np.clip(1.0 - float(np.median(resid)) * 12.0, 0.3, 1.0))
            return out_c, fit_conf

        tc, t_conf = _robust_quad(t_pts, y_top_init, is_top=True)
        bc, b_conf = _robust_quad(b_pts, y_bot_init, is_top=False)
        return tc, bc, 0.5 * (t_conf + b_conf)

    gx_mid = 0.5 * (gx_top + gx_bot)
    lt_c, lb_c, l_conf = _fit_half_curves(min(x_tl, x_bl), gx_mid)
    rt_c, rb_c, r_conf = _fit_half_curves(gx_mid, max(x_tr, x_br))

    def _eval_y(c: np.ndarray, x: float, lo: float, hi: float) -> float:
        return float(np.clip(np.polyval(c, x), lo, hi))

    y_tl = _eval_y(lt_c, x_tl, 0.0, 0.45)
    y_tr = _eval_y(rt_c, x_tr, 0.0, 0.45)
    y_tm = float(np.clip(0.5 * (_eval_y(lt_c, gx_top, 0.0, 0.45) + _eval_y(rt_c, gx_top, 0.0, 0.45)), 0.0, 0.45))

    y_bl = _eval_y(lb_c, x_bl, 0.55, 1.0)
    y_br = _eval_y(rb_c, x_br, 0.55, 1.0)
    y_bm = float(np.clip(0.5 * (_eval_y(lb_c, gx_bot, 0.55, 1.0) + _eval_y(rb_c, gx_bot, 0.55, 1.0)), 0.55, 1.0))

    # Re-evaluate tilted outer edges and spine line at the solved top/bottom y coordinates
    g_slope = gx_bot - gx_top
    g_int = gx_top
    x_tm = float(np.clip(g_slope * y_tm + g_int, 0.35, 0.65))
    x_bm = float(np.clip(g_slope * y_bm + g_int, 0.35, 0.65))
    x_tl = float(np.clip(l_slope * y_tl + l_int, 0.0, x_tm - 0.14))
    x_bl = float(np.clip(l_slope * y_bl + l_int, 0.0, x_bm - 0.14))
    x_tr = float(np.clip(r_slope * y_tr + r_int, x_tm + 0.14, 1.0))
    x_br = float(np.clip(r_slope * y_br + r_int, x_bm + 0.14, 1.0))

    x_tlm = 0.5 * (x_tl + x_tm)
    x_trm = 0.5 * (x_tm + x_tr)
    x_blm = 0.5 * (x_bl + x_bm)
    x_brm = 0.5 * (x_bm + x_br)

    # Clamp curve arch height relative to chord to realistic book-page bounds (<= 10% of image height)
    def _clamped_mid_y(c: np.ndarray, xm: float, y0: float, y1: float) -> float:
        chord = 0.5 * (y0 + y1)
        ym = float(np.polyval(c, xm))
        arch = float(np.clip(ym - chord, -0.10, 0.10))
        return float(np.clip(chord + arch, 0.0, 1.0))

    y_tlm = _clamped_mid_y(lt_c, x_tlm, y_tl, y_tm)
    y_trm = _clamped_mid_y(rt_c, x_trm, y_tm, y_tr)
    y_blm = _clamped_mid_y(lb_c, x_blm, y_bl, y_bm)
    y_brm = _clamped_mid_y(rb_c, x_brm, y_bm, y_br)

    conf = float(np.clip(0.40 * mask_conf + 0.35 * g_conf + 0.25 * (0.5 * (l_conf + r_conf)), 0.0, 1.0))

    # 3. Soft regularization & handheld-shift sanity guard using book_prior (if provided)
    if isinstance(book_prior, dict) and book_prior:
        # Low-confidence shots pull more strongly toward the calibrated book prior;
        # high-confidence shots follow handheld camera translation freely with gentle stability pull.
        pull_g = float(np.clip(0.55 - 0.45 * g_conf, 0.12, 0.55))
        pull_m = float(np.clip(0.50 - 0.40 * mask_conf, 0.10, 0.50))

        p_gx_top = book_prior.get("gutter_x_top")
        p_gx_bot = book_prior.get("gutter_x_bot")
        if isinstance(p_gx_top, (int, float)) and isinstance(p_gx_bot, (int, float)):
            # Guard against wild gutter jumps (> 8% width) on low-confidence spreads
            if g_conf < 0.65 and abs(x_tm - float(p_gx_top)) > 0.08:
                pull_g = max(pull_g, 0.65)
            x_tm = float(np.clip((1.0 - pull_g) * x_tm + pull_g * float(p_gx_top), 0.35, 0.65))
            x_bm = float(np.clip((1.0 - pull_g) * x_bm + pull_g * float(p_gx_bot), 0.35, 0.65))

        p_margin_lr = book_prior.get("margin_lr")
        if isinstance(p_margin_lr, (list, tuple)) and len(p_margin_lr) == 2:
            p_ml, p_mr = float(p_margin_lr[0]), float(p_margin_lr[1])
            p_w = max(0.30, 1.0 - p_ml - p_mr)
            cur_w_top = x_tr - x_tl
            cur_w_bot = x_br - x_bl
            # Preserve current handheld center while regularizing overall spread width
            if abs(cur_w_top - p_w) > 0.12 or mask_conf < 0.55:
                c_top = 0.5 * (x_tl + x_tr)
                w_reg = (1.0 - pull_m) * cur_w_top + pull_m * p_w
                x_tl = float(np.clip(c_top - 0.5 * w_reg, 0.0, x_tm - 0.14))
                x_tr = float(np.clip(c_top + 0.5 * w_reg, x_tm + 0.14, 1.0))
            if abs(cur_w_bot - p_w) > 0.12 or mask_conf < 0.55:
                c_bot = 0.5 * (x_bl + x_br)
                w_reg = (1.0 - pull_m) * cur_w_bot + pull_m * p_w
                x_bl = float(np.clip(c_bot - 0.5 * w_reg, 0.0, x_bm - 0.14))
                x_br = float(np.clip(c_bot + 0.5 * w_reg, x_bm + 0.14, 1.0))

        # Re-center mid handles after width/gutter regularization and gently regularize arch curvature
        x_tlm = 0.5 * (x_tl + x_tm)
        x_trm = 0.5 * (x_tm + x_tr)
        x_blm = 0.5 * (x_bl + x_bm)
        x_brm = 0.5 * (x_bm + x_br)

        def _reg_arch(ym: float, y0: float, y1: float, key: str) -> float:
            p_arch = book_prior.get(key)
            if not isinstance(p_arch, (int, float)):
                return ym
            chord = 0.5 * (y0 + y1)
            cur_arch = ym - chord
            reg_arch = (1.0 - pull_m) * cur_arch + pull_m * float(p_arch)
            return float(np.clip(chord + np.clip(reg_arch, -0.10, 0.10), 0.0, 1.0))

        y_tlm = _reg_arch(y_tlm, y_tl, y_tm, "left_arch_top")
        y_trm = _reg_arch(y_trm, y_tm, y_tr, "right_arch_top")
        y_blm = _reg_arch(y_blm, y_bl, y_bm, "left_arch_bot")
        y_brm = _reg_arch(y_brm, y_bm, y_br, "right_arch_bot")

    ten_pts = [
        [round(x_tl, 5), round(y_tl, 5)],
        [round(x_tlm, 5), round(y_tlm, 5)],
        [round(x_tm, 5), round(y_tm, 5)],
        [round(x_trm, 5), round(y_trm, 5)],
        [round(x_tr, 5), round(y_tr, 5)],
        [round(x_bl, 5), round(y_bl, 5)],
        [round(x_blm, 5), round(y_blm, 5)],
        [round(x_bm, 5), round(y_bm, 5)],
        [round(x_brm, 5), round(y_brm, 5)],
        [round(x_br, 5), round(y_br, 5)],
    ]
    return ten_pts, round(conf, 4)


def split_spread_image(
    bgr: np.ndarray,
    *,
    binding_direction: str = "r2l",
    overlap_frac: float = 0.012,
    gutter_line: Optional[tuple[float, float]] = None,
) -> tuple[list[tuple[np.ndarray, str]], float]:
    """Split a 2-page spread into ordered single pages along the tilted spine seam.

    Masks out the facing page beyond `x_spine(y) ± overlap_frac * w` so tilted spreads
    never bleed facing-page text into the adjacent half while keeping spine text intact.

    binding_direction:
      - 'r2l': Japanese vertical right-bound book -> [Right Page, Left Page]
      - 'l2r': Horizontal left-bound book         -> [Left Page, Right Page]
    Each returned item is (page_bgr, binding_side) where binding_side is 'left' or 'right'.
    """
    h, w = bgr.shape[:2]
    if gutter_line is not None:
        gx_top = float(np.clip(gutter_line[0], 0.30, 0.70))
        gx_bot = float(np.clip(gutter_line[1], 0.30, 0.70))
        conf = 0.95
    else:
        gx_top, gx_bot, conf = detect_spread_gutter_line(bgr)

    pad = int(round(max(0.0, float(overlap_frac)) * w))
    x_top_px = int(round(gx_top * w))
    x_bot_px = int(round(gx_bot * w))

    # Bounding crop windows around the tilted spine line
    left_x1 = min(w, max(x_top_px, x_bot_px) + pad)
    right_x0 = max(0, min(x_top_px, x_bot_px) - pad)

    left_page = bgr[:, 0:left_x1].copy()
    right_page = bgr[:, right_x0:w].copy()

    # Mask out the facing page triangle past the tilted spine seam so UVDoc never sees
    # facing-page text columns on the spine edge
    white = (255, 255, 255) if bgr.ndim == 3 else 255
    lp_w = left_page.shape[1]
    cut_top_l = min(lp_w, x_top_px + pad)
    cut_bot_l = min(lp_w, x_bot_px + pad)
    if cut_top_l < lp_w or cut_bot_l < lp_w:
        poly_l = np.array(
            [[cut_top_l, 0], [lp_w, 0], [lp_w, h], [cut_bot_l, h]],
            dtype=np.int32,
        )
        cv2.fillPoly(left_page, [poly_l], white)

    cut_top_r = max(0, (x_top_px - pad) - right_x0)
    cut_bot_r = max(0, (x_bot_px - pad) - right_x0)
    if cut_top_r > 0 or cut_bot_r > 0:
        poly_r = np.array(
            [[0, 0], [cut_top_r, 0], [cut_bot_r, h], [0, h]],
            dtype=np.int32,
        )
        cv2.fillPoly(right_page, [poly_r], white)

    # Left physical page has its spine on its RIGHT edge; right physical page has its spine on its LEFT edge.
    if binding_direction == "r2l":
        return [(right_page, "left"), (left_page, "right")], conf
    return [(left_page, "right"), (right_page, "left")], conf


def detect_border_fingers(bgr: np.ndarray, border_frac: float = 0.12) -> list[list[list[float]]]:
    """Detect skin-tone finger intrusions along the outer left/right/bottom margins."""
    h, w = bgr.shape[:2]
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    # Standard YCrCb skin-tone range (robust across lighting)
    skin = cv2.inRange(ycrcb, np.array([50, 133, 77], dtype=np.uint8), np.array([240, 178, 128], dtype=np.uint8))

    # Restrict to outer border ring so warm illustrations in the center are never touched
    ring = np.zeros((h, w), dtype=np.uint8)
    bx = max(8, int(w * border_frac))
    by = max(8, int(h * border_frac))
    ring[:, :bx] = 255
    ring[:, w - bx :] = 255
    ring[h - by :, :] = 255
    ring[: int(by * 0.6), :] = 255

    skin = cv2.bitwise_and(skin, ring)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    skin = cv2.morphologyEx(skin, cv2.MORPH_OPEN, k)
    skin = cv2.morphologyEx(skin, cv2.MORPH_DILATE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))

    cnts, _ = cv2.findContours(skin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = float(w * h) * 0.002
    max_area = float(w * h) * 0.08
    polys: list[list[list[float]]] = []
    for c in cnts:
        area = cv2.contourArea(c)
        if area < min_area or area > max_area:
            continue
        hull = cv2.convexHull(c)
        approx = cv2.approxPolyDP(hull, 6.0, True)
        if len(approx) >= 3:
            polys.append([[float(pt[0][0]), float(pt[0][1])] for pt in approx])
    return polys


if _HAS_AGLAIA:
    @dataclass
    class PhysicalPaperDetectorOption(AbstractProcessorOption):
        detect_fingers: bool = True
        apply_perspective_crop: bool = False
        margin_expand_frac: float = 0.015
        backend: str = "auto"


    class PhysicalPaperDetector(AbstractImageProcessor):
        """Aglaia Stage-A plugin: detects physical paper quad, top/bottom curved boundaries,
        and border finger masks without discarding sparse-text margins."""

        name: str = "PhysicalPaperDetector"
        REGISTRY_NAME: ClassVar[str] = "PhysicalPaperDetector"
        OPTION_CLASS: ClassVar[type] = PhysicalPaperDetectorOption
        SUMMARY: ClassVar[str] = "Detect physical paper quad, top/bottom arch curves, and finger masks"
        REPLAY_TRAIT: ClassVar[ReplayTrait] = ReplayTrait.COORDINATE
        PROVIDES_META: ClassVar[frozenset[str]] = frozenset(
            {"paper_quad", "paper_top_poly", "paper_bot_poly", "paper_confidence", "finger_detected"}
        )
        _ESSENTIAL_PARAMS: ClassVar[tuple] = ("detect_fingers", "apply_perspective_crop")

        OPTIONS: ClassVar[dict[str, Any]] = {
            "detect_fingers": option_bool(True, "Detect and mark skin-tone finger intrusions on outer borders."),
            "apply_perspective_crop": option_bool(False, "Apply 4-corner homography crop when quad is confident."),
            "margin_expand_frac": option_float(0.015, 0.0, 0.1, 0.005, "Safety expansion around detected quad."),
            "backend": option_enum("auto", ["auto", "vision", "opencv"], "Paper segmentation backend."),
        }

        def process(self, buffer: ImageBuffer) -> ImageBuffer:
            img = buffer.buffer
            if img is None:
                return buffer
            h, w = img.shape[:2]
            bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img

            quad: Optional[np.ndarray] = None
            if str(self.options.backend) in ("auto", "vision"):
                quad = detect_document_quad_vision(bgr)

            top_poly, bot_poly, conf = extract_paper_top_bottom_curves(bgr, quad=quad)

            if quad is None:
                # Build default full-frame quad from top/bot curves
                quad = np.array(
                    [
                        [0.0, max(0.0, np.polyval(top_poly, 0.0) * h)],
                        [float(w - 1), max(0.0, np.polyval(top_poly, 1.0) * h)],
                        [float(w - 1), min(float(h - 1), np.polyval(bot_poly, 1.0) * h)],
                        [0.0, min(float(h - 1), np.polyval(bot_poly, 0.0) * h)],
                    ],
                    dtype=np.float64,
                )

            finger_polys = detect_border_fingers(bgr) if bool(self.options.detect_fingers) else []
            for poly in finger_polys:
                add_erase(buffer.meta, poly)

            buffer.meta["paper_quad"] = quad.tolist()
            buffer.meta["paper_top_poly"] = top_poly
            buffer.meta["paper_bot_poly"] = bot_poly
            buffer.meta["paper_confidence"] = round(conf, 3)
            buffer.meta["finger_detected"] = bool(finger_polys)

            H = np.eye(3, dtype=np.float64)
            out_img = img
            out_wh = (w, h)

            if bool(self.options.apply_perspective_crop) and quad is not None and conf >= 0.35:
                # Slightly expand quad by margin_expand_frac around its center to avoid clipping edge text
                center = np.mean(quad, axis=0, keepdims=True)
                exp = float(self.options.margin_expand_frac)
                q_exp = center + (quad - center) * (1.0 + exp)
                q_exp[:, 0] = np.clip(q_exp[:, 0], 0.0, float(w - 1))
                q_exp[:, 1] = np.clip(q_exp[:, 1], 0.0, float(h - 1))

                tw = max(np.linalg.norm(q_exp[1] - q_exp[0]), np.linalg.norm(q_exp[2] - q_exp[3]))
                th = max(np.linalg.norm(q_exp[3] - q_exp[0]), np.linalg.norm(q_exp[2] - q_exp[1]))
                if tw >= w * 0.25 and th >= h * 0.25:
                    dst = np.array([[0, 0], [tw - 1, 0], [tw - 1, th - 1], [0, th - 1]], dtype=np.float32)
                    H = cv2.getPerspectiveTransform(q_exp.astype(np.float32), dst).astype(np.float64)
                    out_wh = (int(round(tw)), int(round(th)))
                    border = (255, 255, 255) if img.ndim == 3 else 255
                    out_img = cv2.warpPerspective(
                        img, H, out_wh, flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=border
                    )
                    # Re-run finger check strictly on the cropped page borders (not the discarded desk)
                    if bool(self.options.detect_fingers):
                        cropped_bgr = cv2.cvtColor(out_img, cv2.COLOR_GRAY2BGR) if out_img.ndim == 2 else out_img
                        cropped_fingers = detect_border_fingers(cropped_bgr, border_frac=0.07)
                        buffer.meta["finger_detected"] = bool(cropped_fingers)
                        buffer.meta["erase"] = cropped_fingers
                    # Also recompute top/bot arch curves in cropped frame
                    cropped_bgr2 = cv2.cvtColor(out_img, cv2.COLOR_GRAY2BGR) if out_img.ndim == 2 else out_img
                    t_c, b_c, _ = extract_paper_top_bottom_curves(cropped_bgr2, quad=None)
                    buffer.meta["paper_top_poly"] = t_c
                    buffer.meta["paper_bot_poly"] = b_c

            buffer.meta["replay_kind"] = "physical_paper_detector"
            buffer.meta["replay_params"] = {"H": H.tolist(), "out_wh": list(out_wh)}
            self.last_stats = {"paper_confidence": conf, "fingers": len(finger_polys)}

            out_buf = ImageBuffer(
                buffer=out_img,
                type=buffer.type,
                dpi=buffer.dpi,
                path=buffer.path,
                parent=buffer,
                filestem=buffer.filestem,
                out_dir=buffer.out_dir,
                scan_id=buffer.scan_id,
                branch_path=buffer.branch_path,
                branch_label=buffer.branch_label,
                depth=buffer.depth,
            )
            out_buf.meta = dict(buffer.meta)
            return out_buf

        @classmethod
        def replay_transform(cls, params: dict, in_wh: tuple[int, int]) -> AffineTransform:
            H = np.asarray((params or {}).get("H", np.eye(3).tolist()), dtype=np.float64)
            out_wh = (params or {}).get("out_wh", list(in_wh))
            return AffineTransform(H, (int(out_wh[0]), int(out_wh[1])))
