"""Stage B.5: Automatic border-connected finger, fingernail & contact-shadow removal.

Runs immediately AFTER dewarping (UVDoc or manual 6-point remap) and BEFORE Stage C
(ScanSnapToneRenderer). At this point the 4 frame edges match the physical page borders,
so genuine holding fingers are strictly border-connected, and full RGB chromaticity is
still intact for accurate skin/nail/shadow segmentation against yellowed or cool paper.

Inpainting runs per-ROI using cv2.inpaint(INPAINT_TELEA) with external text ink temporarily
masked to local paper tone so neighboring characters are never smeared into the erased region.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class FingerRemovalResult:
    image: np.ndarray
    finger_detected: bool
    finger_count: int
    mask_area_ratio: float
    near_text: bool
    bboxes_norm: list[list[float]] = field(default_factory=list)


def _empty_result(img: np.ndarray) -> FingerRemovalResult:
    return FingerRemovalResult(
        image=img,
        finger_detected=False,
        finger_count=0,
        mask_area_ratio=0.0,
        near_text=False,
        bboxes_norm=[],
    )


def _estimate_paper_reference(
    small_bgr: np.ndarray,
) -> tuple[np.ndarray, float, float, float, np.ndarray]:
    """Estimate median interior paper LAB (L, a, b) and BGR reference color."""
    sh, sw = small_bgr.shape[:2]
    lab_s = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2LAB)

    y0, y1 = int(sh * 0.15), max(int(sh * 0.15) + 1, int(sh * 0.85))
    x0, x1 = int(sw * 0.15), max(int(sw * 0.15) + 1, int(sw * 0.85))
    inner_lab = lab_s[y0:y1, x0:x1]
    inner_bgr = small_bgr[y0:y1, x0:x1]
    inner_l = inner_lab[:, :, 0]

    p65 = float(np.percentile(inner_l, 65))
    paper_mask = inner_l >= p65
    if not np.any(paper_mask):
        paper_mask = np.ones(inner_l.shape, dtype=bool)

    paper_lab_px = inner_lab[paper_mask]
    paper_bgr_px = inner_bgr[paper_mask]
    paper_l = float(np.median(paper_lab_px[:, 0]))
    paper_a = float(np.median(paper_lab_px[:, 1]))
    paper_b = float(np.median(paper_lab_px[:, 2]))
    paper_bgr = np.median(paper_bgr_px, axis=0).astype(np.float32)
    return lab_s, paper_l, paper_a, paper_b, paper_bgr


def _touches_edge_span(comp_mask: np.ndarray, bx: int, by: int) -> tuple[list[tuple[str, float, float]], bool]:
    """Compute touched outer border strips, each with (edge_name, span_frac, inward_depth_frac)."""
    sh, sw = comp_mask.shape[:2]
    touched: list[tuple[str, float, float]] = []

    ys, xs = np.nonzero(comp_mask)
    if ys.size == 0:
        return touched, False

    x_min, x_max = int(xs.min()), int(xs.max())
    y_min, y_max = int(ys.min()), int(ys.max())

    if x_min < bx:
        span = float(np.count_nonzero(np.any(comp_mask[:, :bx], axis=1))) / float(sh)
        depth = float(x_max + 1) / float(sw)
        touched.append(("L", span, depth))
    if x_max >= sw - bx:
        span = float(np.count_nonzero(np.any(comp_mask[:, sw - bx :], axis=1))) / float(sh)
        depth = float(sw - x_min) / float(sw)
        touched.append(("R", span, depth))
    if y_min < by:
        span = float(np.count_nonzero(np.any(comp_mask[:by, :], axis=0))) / float(sw)
        depth = float(y_max + 1) / float(sh)
        touched.append(("T", span, depth))
    if y_max >= sh - by:
        span = float(np.count_nonzero(np.any(comp_mask[sh - by :, :], axis=0))) / float(sw)
        depth = float(sh - y_min) / float(sh)
        touched.append(("B", span, depth))

    return touched, bool(touched)


def remove_border_fingers(
    dewarped_bgr: np.ndarray,
    *,
    binding_side: str = "auto",
    work_max_dim: int = 640,
    max_single_area_frac: float = 0.18,
    max_total_area_frac: float = 0.28,
    max_edge_span_frac: float = 0.55,
    max_inward_depth_frac: float = 0.34,
) -> FingerRemovalResult:
    """Detect and seamlessly remove border-connected fingers, nails, and cast shadows."""
    if dewarped_bgr is None or dewarped_bgr.ndim != 3 or dewarped_bgr.shape[2] != 3:
        return _empty_result(dewarped_bgr)

    h, w = dewarped_bgr.shape[:2]
    if min(h, w) < 64:
        return _empty_result(dewarped_bgr)

    # ── Stage 1: Downsample & Paper Reference Estimation ──
    stride = max(1, max(h, w) // (work_max_dim * 2))
    dec = dewarped_bgr[::stride, ::stride] if stride > 1 else dewarped_bgr
    dh, dw = dec.shape[:2]
    scale = min(1.0, float(work_max_dim) / float(max(dh, dw)))
    sw = max(32, int(round(dw * scale)))
    sh = max(32, int(round(dh * scale)))
    small_bgr = cv2.resize(dec, (sw, sh), interpolation=cv2.INTER_AREA) if scale < 1.0 else dec

    lab_s, paper_l, paper_a, paper_b, paper_bgr = _estimate_paper_reference(small_bgr)
    l_ch = lab_s[:, :, 0].astype(np.float32)
    a_rel = lab_s[:, :, 1].astype(np.float32) - paper_a
    b_rel = lab_s[:, :, 2].astype(np.float32) - paper_b
    chroma_rel = np.hypot(a_rel, b_rel)

    wb_gains = np.clip(225.0 / np.maximum(paper_bgr, 40.0), 0.72, 1.45).astype(np.float32)
    wb_bgr = np.clip(np.round(small_bgr.astype(np.float32) * wb_gains[None, None, :]), 0.0, 255.0).astype(
        np.uint8
    )

    # Printed-text ink mask (thin high-contrast strokes, not solid dark blobs or red skin creases)
    gray_s = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY)
    blur_s = cv2.GaussianBlur(gray_s, (0, 0), sigmaX=7)
    raw_dark = (blur_s.astype(np.int16) - gray_s.astype(np.int16)) > 26
    raw_dark_u8 = raw_dark.astype(np.uint8) * 255
    solid_dark_blobs = cv2.morphologyEx(
        raw_dark_u8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    )
    text_ink_s = raw_dark & (solid_dark_blobs == 0) & (a_rel < 9.0)

    # ── Stage 2: Dual-Threshold Multi-Space Skin Core Detection ──
    ycrcb = cv2.cvtColor(wb_bgr, cv2.COLOR_BGR2YCrCb)
    hsv = cv2.cvtColor(wb_bgr, cv2.COLOR_BGR2HSV)
    y_ch = ycrcb[:, :, 0]
    cr_ch = ycrcb[:, :, 1]
    cb_ch = ycrcb[:, :, 2]
    h_ch = hsv[:, :, 0]
    s_ch = hsv[:, :, 1]
    v_ch = hsv[:, :, 2]
    wb_b = wb_bgr[:, :, 0].astype(np.int16)
    wb_g = wb_bgr[:, :, 1].astype(np.int16)
    wb_r = wb_bgr[:, :, 2].astype(np.int16)

    skin_core = (
        (y_ch >= 45)
        & (y_ch <= 245)
        & (cr_ch >= 133)
        & (cr_ch <= 182)
        & (cb_ch >= 75)
        & (cb_ch <= 130)
        & ((h_ch <= 26) | (h_ch >= 165))
        & (s_ch >= 28)
        & (v_ch >= 45)
        & (wb_r > wb_g)
        & (wb_r > wb_b)
        & ((wb_r - np.minimum(wb_g, wb_b)) >= 14)
        & (a_rel >= 6.0)
        & (chroma_rel >= 12.0)
        & ((l_ch < (paper_l - 6.0)) | (a_rel >= 10.0))
    ).astype(np.uint8) * 255

    skin_core = cv2.morphologyEx(
        skin_core, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    )
    skin_core = cv2.morphologyEx(
        skin_core, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    )

    if not np.any(skin_core):
        return _empty_result(dewarped_bgr)

    skin_loose = (
        (y_ch >= 20)
        & (y_ch <= 252)
        & (cr_ch >= 128)
        & (cr_ch <= 192)
        & (cb_ch >= 68)
        & (cb_ch <= 138)
        & ((h_ch <= 32) | (h_ch >= 160))
        & (s_ch >= 16)
        & (a_rel >= 3.0)
    ).astype(np.uint8) * 255

    # ── Stage 3: Border-Connected Component Filtering & Anti-False-Positive Validation ──
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(skin_core, connectivity=8)
    bx = max(4, int(round(sw * 0.025)))
    by = max(4, int(round(sh * 0.025)))
    img_area_s = float(sh * sw)
    min_area = max(36.0, img_area_s * 0.0012)
    max_area = img_area_s * float(max_single_area_frac)
    min_thick = max(6, int(round(min(sw, sh) * 0.012)))
    erode_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    bs = (binding_side or "auto").lower().strip()
    valid_cores: list[np.ndarray] = []
    raw_core_union = np.zeros((sh, sw), dtype=np.uint8)

    for lbl in range(1, num_labels):
        x, y, bw, bh, area = stats[lbl]
        area_f = float(area)
        if area_f < min_area or area_f > max_area:
            continue
        if min(bw, bh) < min_thick:
            continue
        if not (x < bx or (x + bw) > (sw - bx) or y < by or (y + bh) > (sh - by)):
            continue

        comp = (labels == lbl).astype(np.uint8) * 255
        touched, has_touch = _touches_edge_span(comp, bx, by)
        if not has_touch:
            continue

        # Protect spine/gutter edge: skip components whose only touched edge is the spine edge
        touched_edges = {t[0] for t in touched}
        if bs == "left" and touched_edges == {"L"}:
            continue
        if bs == "right" and touched_edges == {"R"}:
            continue

        # Edge span guard (rejects full-width colored header banners / cover edges)
        max_span = max(t[1] for t in touched)
        if max_span > max_edge_span_frac:
            continue

        # Rectangular header/banner guard
        rect_ratio = area_f / float(max(1, bw * bh))
        if rect_ratio > 0.90 and max_span > 0.35:
            continue

        # Inward depth guard (rejects large corner color illustrations)
        min_depth = min(t[2] for t in touched)
        if min_depth > max_inward_depth_frac:
            continue

        # Interior printed-text guard (rejects colored callout banners containing black text)
        eroded = cv2.erode(comp, erode_k)
        eroded_count = int(np.count_nonzero(eroded))
        if eroded_count >= 40:
            ink_frac = float(np.mean(text_ink_s[eroded > 0]))
            if ink_frac > 0.035:
                continue

        # Wood-desk, neutral-paper, & printed-tab anti-false-positive guards
        comp_bool = labels == lbl
        med_l = float(np.median(l_ch[comp_bool]))
        med_s = float(np.median(s_ch[comp_bool]))
        med_a = float(np.median(a_rel[comp_bool]))
        med_b = float(np.median(b_rel[comp_bool]))
        med_chroma = float(np.median(chroma_rel[comp_bool]))

        # Guard 0: near-achromatic pale cover flaps, folded paper, and shadows
        if med_s < 28.0 or med_chroma < 13.0:
            continue

        # Guard A: dark high-saturation yellow-brown wood/cardboard desk
        if (
            med_l < paper_l * 0.58
            and med_s >= 128.0
            and med_b >= 13.5
            and med_b > max(1.0, med_a) * 1.25
        ):
            continue

        # Guard B: thin horizontally elongated desk sliver peeking along top border
        top_touches = [t[2] for t in touched if t[0] == "T"]
        if top_touches:
            t_depth = min(top_touches)
            if t_depth <= 0.045 and bw >= bh * 1.8:
                if med_b > max(1.0, med_a) * 1.30 or t_depth <= 0.032:
                    continue

        # Guard C: printed pink/red/coral/magenta index tabs, chapter headers & cover edges
        # Check WHITE-BALANCED LAB (not raw paper-subtracted b_rel) so yellowed bunko paper
        # never penalizes genuine warm human skin while still rejecting pink/magenta print ink.
        wb_lab_comp = cv2.cvtColor(wb_bgr, cv2.COLOR_BGR2LAB).astype(np.float32) if "wb_lab_comp" not in locals() else wb_lab_comp
        wb_med_a = float(np.median(wb_lab_comp[:, :, 1][comp_bool])) - 128.0
        wb_med_b = float(np.median(wb_lab_comp[:, :, 2][comp_bool])) - 128.0
        if wb_med_a >= 8.0 and wb_med_b < max(6.0, wb_med_a * 0.48):
            continue
        lr_touches = [t[2] for t in touched if t[0] in ("L", "R")]
        if lr_touches:
            lr_depth = min(lr_touches)
            is_tall_print_tab = (
                lr_depth <= 0.12
                and (
                    (rect_ratio >= 0.82 and bh >= bw * 2.0)
                    or (med_l >= paper_l * 0.62 and rect_ratio >= 0.76 and bh >= bw * 1.65)
                )
            )
            if is_tall_print_tab:
                continue

        valid_cores.append(comp)
        raw_core_union |= comp

    if not valid_cores:
        return _empty_result(dewarped_bgr)

    # ── Stage 4: Nail, Fingertip Highlight & Contact-Shadow Capture (with Text Barrier) ──
    text_outside_core = (text_ink_s & (raw_core_union == 0)).astype(np.uint8) * 255
    protected_text = cv2.dilate(text_outside_core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))

    delta_e_paper = np.sqrt((l_ch - paper_l) ** 2 + a_rel ** 2 + b_rel ** 2)
    local_l_bg = cv2.GaussianBlur(l_ch, (0, 0), sigmaX=max(12.0, min(sw, sh) * 0.045))
    shadow_cand = (l_ch < (local_l_bg - 14.0)) & (l_ch < (paper_l - 18.0)) & (~text_ink_s)

    r_grow = max(9, int(round(min(sw, sh) * 0.035)))
    r_nail = max(9, int(round(min(sw, sh) * 0.032)))
    r_halo = max(5, int(round(min(sw, sh) * 0.015)))
    k_grow = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r_grow * 2 + 1, r_grow * 2 + 1))
    k_nail = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r_nail * 2 + 1, r_nail * 2 + 1))
    k_halo = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r_halo * 2 + 1, r_halo * 2 + 1))
    k_safety = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k_near_text = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))

    total_mask_s = np.zeros((sh, sw), dtype=np.uint8)
    near_text = False
    bboxes_norm: list[list[float]] = []

    for core in valid_cores:
        # 4.1 Hysteresis growth into skin_loose, clamped to local neighborhood
        grow_bound = cv2.dilate(core, k_grow)
        loose_pool = cv2.bitwise_and(cv2.bitwise_or(skin_loose, core), grow_bound)
        _, l_labels, _, _ = cv2.connectedComponentsWithStats(loose_pool, connectivity=8)
        seed_labels = np.unique(l_labels[core > 0])
        seed_labels = seed_labels[seed_labels > 0]
        grown = np.isin(l_labels, seed_labels).astype(np.uint8) * 255

        # 4.2 Internal hole filling (captures pale fingernails enclosed by skin)
        cnts, _ = cv2.findContours(grown, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filled = np.zeros((sh, sw), dtype=np.uint8)
        if cnts:
            cv2.drawContours(filled, cnts, -1, 255, thickness=cv2.FILLED)
        else:
            filled = grown

        # 4.3 Bounded convex hull for fingertip nails + immediate contact shadow halo
        nz_pts = cv2.findNonZero(filled)
        hull_mask = np.zeros((sh, sw), dtype=np.uint8)
        if nz_pts is not None and len(nz_pts) >= 3:
            hull = cv2.convexHull(nz_pts)
            cv2.drawContours(hull_mask, [hull], -1, 255, thickness=cv2.FILLED)
            hull_mask = cv2.bitwise_and(hull_mask, cv2.dilate(filled, k_nail))

        nail_extra = ((hull_mask > 0) & (delta_e_paper >= 7.0)).astype(np.uint8) * 255
        with_nail = cv2.bitwise_or(filled, nail_extra)

        halo_zone = cv2.bitwise_and(cv2.dilate(with_nail, k_halo), cv2.bitwise_not(with_nail))
        shadow_pool = ((halo_zone > 0) & shadow_cand).astype(np.uint8) * 255
        # Keep only shadow pixels connected directly to the finger/nail body
        comb_for_shadow = cv2.bitwise_or(with_nail, shadow_pool)
        _, s_labels, _, _ = cv2.connectedComponentsWithStats(comb_for_shadow, connectivity=8)
        s_seed = np.unique(s_labels[with_nail > 0])
        s_seed = s_seed[s_seed > 0]
        expanded = np.isin(s_labels, s_seed).astype(np.uint8) * 255
        # Bound nail/shadow expansion so tiny border artifacts cannot balloon into nearby text
        core_area = max(1, int(np.count_nonzero(core)))
        if int(np.count_nonzero(expanded)) > int(core_area * 3.2):
            expanded = filled

        # 4.4 Hard text-ink barrier (never subtract from raw skin core itself)
        safety_expanded = cv2.dilate(expanded, k_safety)
        protected_free = cv2.bitwise_and(safety_expanded, cv2.bitwise_not(protected_text))
        finger_mask = cv2.bitwise_or(protected_free, core)

        if np.any(cv2.bitwise_and(cv2.dilate(finger_mask, k_near_text), protected_text)):
            near_text = True

        total_mask_s |= finger_mask

        f_ys, f_xs = np.nonzero(finger_mask)
        if f_ys.size > 0:
            bboxes_norm.append(
                [
                    round(float(f_xs.min()) / float(sw), 4),
                    round(float(f_ys.min()) / float(sh), 4),
                    round(float(f_xs.max() + 1) / float(sw), 4),
                    round(float(f_ys.max() + 1) / float(sh), 4),
                ]
            )

    mask_area_ratio = float(np.count_nonzero(total_mask_s)) / img_area_s
    if mask_area_ratio <= 0.0 or mask_area_ratio > float(max_total_area_frac):
        return _empty_result(dewarped_bgr)

    if mask_area_ratio > 0.045:
        near_text = True

    # ── Stage 5: Fast Ink-Safe ROI TELEA Paper-Gradient Inpainting at Full Resolution ──
    # Find connected clusters on the small mask so we NEVER run GaussianBlur / connectedComponents
    # / resize across the full 12MP image.
    n_comp, c_labels_s, c_stats_s, _ = cv2.connectedComponentsWithStats(total_mask_s, connectivity=8)
    sx_up = float(w) / float(sw)
    sy_up = float(h) / float(sh)
    feather_sigma = max(2.0, min(h, w) * 0.0018)

    out_bgr: np.ndarray | None = None
    total_repaired_px = 0

    for lbl in range(1, n_comp):
        cx_s, cy_s, cw_s, ch_s, c_area_s = c_stats_s[lbl]
        if c_area_s < 4:
            continue

        # Map small-mask bounding box to full-res coordinates with generous context padding
        pad_s = max(6, int(round(max(cw_s, ch_s) * 0.25)))
        rx0 = max(0, int(np.floor((cx_s - pad_s) * sx_up)))
        ry0 = max(0, int(np.floor((cy_s - pad_s) * sy_up)))
        rx1 = min(w, int(np.ceil((cx_s + cw_s + pad_s) * sx_up)))
        ry1 = min(h, int(np.ceil((cy_s + ch_s + pad_s) * sy_up)))
        roi_w = rx1 - rx0
        roi_h = ry1 - ry0
        if roi_w < 8 or roi_h < 8:
            continue

        # Slice matching small-mask ROI and upscale strictly inside the ROI
        sx0 = max(0, int(np.floor(rx0 / sx_up)))
        sy0 = max(0, int(np.floor(ry0 / sy_up)))
        sx1 = min(sw, max(sx0 + 1, int(np.ceil(rx1 / sx_up))))
        sy1 = min(sh, max(sy0 + 1, int(np.ceil(ry1 / sy_up))))

        roi_mask_s = (c_labels_s[sy0:sy1, sx0:sx1] == lbl).astype(np.uint8) * 255
        roi_core_s = cv2.bitwise_and(raw_core_union[sy0:sy1, sx0:sx1], roi_mask_s)

        # Compute soft feather alpha on the small/ROI scale directly for speed
        roi_mask_up = cv2.resize(roi_mask_s, (roi_w, roi_h), interpolation=cv2.INTER_LINEAR)
        roi_mask = (roi_mask_up >= 96).astype(np.uint8) * 255
        repaired_cnt = int(np.count_nonzero(roi_mask))
        if repaired_cnt < 25:
            continue
        total_repaired_px += repaired_cnt

        roi_alpha_f = cv2.GaussianBlur(
            roi_mask.astype(np.float32) * (1.0 / 255.0), (0, 0), sigmaX=feather_sigma
        )
        roi_core_up = cv2.resize(roi_core_s, (roi_w, roi_h), interpolation=cv2.INTER_NEAREST)
        roi_alpha = np.where(roi_core_up > 0, 1.0, roi_alpha_f)[:, :, None]

        if out_bgr is None:
            out_bgr = dewarped_bgr.copy()
        roi_bgr = out_bgr[ry0:ry1, rx0:rx1]

        # Downsample ROI first if large (keeps local paper estimation + TELEA fast on 12MP)
        max_side = max(roi_h, roi_w)
        if max_side > 480:
            inp_scale = 480.0 / float(max_side)
            iw = max(16, int(round(roi_w * inp_scale)))
            ih = max(16, int(round(roi_h * inp_scale)))
            work_bgr = cv2.resize(roi_bgr, (iw, ih), interpolation=cv2.INTER_AREA)
            work_mask = (cv2.resize(roi_mask, (iw, ih), interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8) * 255
        else:
            work_bgr = roi_bgr.copy()
            work_mask = roi_mask

        # Detect ONLY thin high-frequency printed text strokes (never broad spine shadows!)
        unmasked = work_mask == 0
        work_gray = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2GRAY)
        work_blur = cv2.GaussianBlur(work_gray, (0, 0), sigmaX=7)
        hp_dark = ((work_blur.astype(np.int16) - work_gray.astype(np.int16)) > 20).astype(np.uint8) * 255
        hp_solid = cv2.morphologyEx(
            hp_dark, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        )
        ext_ink = unmasked & (hp_dark > 0) & (hp_solid == 0)

        if np.any(ext_ink):
            # Replace external ink with a smooth LOCAL background gradient (never lifts dark spine shadows)
            valid_w = (unmasked & (~ext_ink)).astype(np.float32)
            den = cv2.GaussianBlur(valid_w, (0, 0), sigmaX=9)
            num = cv2.GaussianBlur(work_bgr.astype(np.float32) * valid_w[:, :, None], (0, 0), sigmaX=9)
            local_bg_bgr = num / np.maximum(den[:, :, None], 1e-4)
            fallback_mask = den < 1e-3
            if np.any(fallback_mask):
                local_bg_bgr[fallback_mask] = paper_bgr
            work_bgr[ext_ink] = np.clip(np.round(local_bg_bgr[ext_ink]), 0.0, 255.0).astype(np.uint8)

        filled = cv2.inpaint(work_bgr, work_mask, inpaintRadius=5, flags=cv2.INPAINT_TELEA)
        if max_side > 480:
            roi_fill = cv2.resize(filled, (roi_w, roi_h), interpolation=cv2.INTER_LINEAR)
        else:
            roi_fill = filled

        blended = (
            roi_bgr.astype(np.float32) * (1.0 - roi_alpha)
            + roi_fill.astype(np.float32) * roi_alpha
        )
        out_bgr[ry0:ry1, rx0:rx1] = np.clip(np.round(blended), 0.0, 255.0).astype(np.uint8)

    if out_bgr is None or total_repaired_px == 0:
        return _empty_result(dewarped_bgr)

    actual_ratio = float(total_repaired_px) / float(h * w)
    return FingerRemovalResult(
        image=out_bgr,
        finger_detected=True,
        finger_count=len(valid_cores),
        mask_area_ratio=round(actual_ratio, 5),
        near_text=near_text,
        bboxes_norm=bboxes_norm,
    )
