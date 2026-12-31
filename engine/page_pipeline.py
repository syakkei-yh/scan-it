"""Core single-page and book-level processing pipeline using UVDoc CoreML + ScanSnap Tone Renderer.

Primary path (both horizontal & vertical books):
  Stage A+B: UVDoc_grid.onnx on CoreMLExecutionProvider (~12 ms inference + ~38 ms 12MP remap)
  Stage C:   ScanSnapToneRenderer (fast SIMD/LUT LAB whitening + auto color/gray, ~40-75 ms)
  Stage D:   Fast downsampled outer desk/gutter sliver trim (<10 ms) + 300 DPI uniform canvas

Manual override path:
  Fast 6-point Bezier Coons-patch replay (<0.10 s) when user drags handles in CurveEditorCanvas.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Optional

import cv2
import numpy as np

# Enforce M1 / 8GB RAM JAX memory hygiene if manual override lazily imports Aglaia
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_ALLOCATOR", "platform")

from .aglaia_plugins.scansnap_tone_renderer import render_scansnap_page
from .book_boundary_engine import (
    detect_single_page_six_points,
    detect_spread_ten_points_v2,
    dewarp_single_page_from_boundary,
)
from .finger_remover import remove_border_fingers
from .uvdoc_dewarper import auto_orient_page, clean_scansnap_borders_fast, dewarp_uvdoc, rotate_image_cw

# Standard Japanese & international book trim sizes (width_mm, height_mm)
BOOK_SIZE_PRESETS_MM: dict[str, tuple[float, float]] = {
    "bunko": (105.0, 148.0),      # 文庫 (A6)
    "shinsho": (103.0, 182.0),    # 新書
    "shiroku": (127.0, 188.0),    # 四六判
    "a5": (148.0, 210.0),         # A5 (技術書・参考書標準)
    "b5": (182.0, 257.0),         # B5 (教科書・大判参考書)
    "a4": (210.0, 297.0),         # A4
}

# Book-type presets bundling writing mode, binding direction, tone, and finger/spread policy
BOOK_PROFILE_PRESETS: dict[str, dict[str, Any]] = {
    "reference": {
        "label": "参考書・単語帳・技術書",
        "writing_mode": "horizontal",
        "binding_direction": "l2r",
        "tone_mode": "auto",
        "page_size_preset": "auto",
        "white_clip": 242.0,
        "black_clip": 16.0,
        "ink_gamma": 1.06,
        "remove_fingers": True,
        "spread_mode": True,
    },
    "novel": {
        "label": "小説・新書・法律書",
        "writing_mode": "vertical",
        "binding_direction": "r2l",
        "tone_mode": "gray",
        "page_size_preset": "auto",
        "white_clip": 242.0,
        "black_clip": 18.0,
        "ink_gamma": 1.08,
        "remove_fingers": True,
        "spread_mode": True,
    },
    "magazine": {
        "label": "問題集・雑誌・図鑑",
        "writing_mode": "horizontal",
        "binding_direction": "l2r",
        "tone_mode": "color",
        "page_size_preset": "auto",
        "white_clip": 245.0,
        "black_clip": 12.0,
        "ink_gamma": 1.02,
        "remove_fingers": True,
        "spread_mode": True,
    },
    "single_sheet": {
        "label": "単ページ・プリント",
        "writing_mode": "horizontal",
        "binding_direction": "l2r",
        "tone_mode": "auto",
        "page_size_preset": "a4",
        "white_clip": 244.0,
        "black_clip": 16.0,
        "ink_gamma": 1.05,
        "remove_fingers": True,
        "spread_mode": False,
    },
}


@dataclass
class PageProcessConfig:
    writing_mode: str = "horizontal"        # horizontal | vertical
    binding_side: str = "auto"              # auto | left | right
    tone_mode: str = "auto"                 # auto | color | gray | bw
    target_dpi: float = 300.0
    page_size_preset: str = "auto"          # auto | bunko | shinsho | shiroku | a5 | b5 | a4
    fixed_canvas_px: Optional[tuple[int, int]] = None
    focal_length: float = 1.3
    white_clip: float = 242.0
    black_clip: float = 16.0
    ink_gamma: float = 1.06
    remove_fingers: bool = True


@dataclass
class PageProcessResult:
    image: np.ndarray                       # Rendered ScanSnap 8-bit Gray or BGR
    is_color: bool
    color_score: float
    dewarp_mode: str
    curvature_score: float
    fallback_used: bool
    finger_detected: bool
    sharpness_score: float
    six_points_norm: list[list[float]]
    ink_density: float = 0.0
    edge_residue_ratio: float = 0.0
    auto_rotation_deg: int = 0
    finger_removed: bool = False
    finger_area_ratio: float = 0.0
    finger_near_text: bool = False
    replay_recipe: dict[str, Any] = field(default_factory=dict)


def _measure_ink_and_edge_residue(rendered: np.ndarray) -> tuple[float, float]:
    """Fast (<1 ms) strided measurement of page ink density and outer-edge dark artifact residue."""
    sub = rendered[::4, ::4]
    gray = cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY) if sub.ndim == 3 else sub
    ink_density = float(np.mean(gray < 210))
    sh, sw = gray.shape[:2]
    # Measure dark solid border bars/desk shadows (< 120) strictly in the outer 1.5% edge strip
    bx = max(2, int(sw * 0.015))
    by = max(2, int(sh * 0.015))
    border_dark = (
        int(np.sum(gray[:by, :] < 120))
        + int(np.sum(gray[sh - by :, :] < 120))
        + int(np.sum(gray[by : sh - by, :bx] < 120))
        + int(np.sum(gray[by : sh - by, sw - bx :] < 120))
    )
    border_total = max(1, 2 * by * sw + 2 * max(0, sh - 2 * by) * bx)
    return round(ink_density, 5), round(border_dark / float(border_total), 4)


def _compute_sharpness(img: np.ndarray) -> float:
    """Fast Laplacian variance sharpness metric (low values indicate blurry/out-of-focus shots)."""
    h, w = img.shape[:2]
    stride = max(1, max(h, w) // 1600)
    dec = img[::stride, ::stride] if stride > 1 else img
    gray = cv2.cvtColor(dec, cv2.COLOR_BGR2GRAY) if dec.ndim == 3 else dec
    dh, dw = gray.shape[:2]
    scale = min(1.0, 800.0 / float(max(dh, dw)))
    small = (
        cv2.resize(gray, (max(1, int(dw * scale)), max(1, int(dh * scale))), interpolation=cv2.INTER_AREA)
        if scale < 1.0
        else gray
    )
    return float(cv2.Laplacian(small, cv2.CV_64F).var())


def _eval_asym_curve_arclen(
    p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, n_out: int
) -> tuple[np.ndarray, float]:
    """Evaluate a C¹ zero-overshoot asymmetric chord-coordinate curve through p0 -> p1 -> p2,
    uniformly reparameterized by physical arc length.

    Unlike a fixed t=0.5 quadratic Bezier, placing p1 asymmetrically near either edge never
    overshoots past p0/p2, never compresses/stretches horizontally, and never induces shear.
    """
    d = p2 - p0
    chord_len = max(1e-6, float(np.hypot(d[0], d[1])))
    et = d / chord_len
    en = np.array([-et[1], et[0]], dtype=np.float64)

    rel = p1 - p0
    s = float(np.clip(float(np.dot(rel, et)) / chord_len, 0.08, 0.92))
    h = float(np.dot(rel, en))

    u = np.linspace(0.0, 1.0, 256, dtype=np.float64)
    left = u <= s
    n_off = np.empty_like(u)
    r_l = u[left] / s
    n_off[left] = h * (2.0 * r_l - r_l * r_l)
    r_r = (u[~left] - s) / (1.0 - s)
    n_off[~left] = h * (1.0 - r_r * r_r)

    pts = p0[None, :] + (u * chord_len)[:, None] * et[None, :] + n_off[:, None] * en[None, :]
    seg = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
    cum = np.concatenate(([0.0], np.cumsum(seg)))
    arc_len = float(cum[-1])

    if n_out <= 1 or arc_len <= 1e-6:
        return np.repeat(p0[None, :], max(1, n_out), axis=0), arc_len

    target = np.linspace(0.0, arc_len, n_out, dtype=np.float64)
    xs = np.interp(target, cum, pts[:, 0])
    ys = np.interp(target, cum, pts[:, 1])
    return np.column_stack([xs, ys]), arc_len


def _apply_erase_polygons(img: np.ndarray, erase_polys: list[list[list[float]]]) -> np.ndarray:
    if not erase_polys:
        return img
    out = img.copy()
    fill = (255, 255, 255) if out.ndim == 3 else 255
    for poly in erase_polys:
        if len(poly) >= 3:
            pts = np.asarray(poly, dtype=np.int32).reshape(-1, 1, 2)
            cv2.fillPoly(out, [pts], fill)
    return out


def _compose_and_replay_transforms(
    src_bgr: np.ndarray,
    transforms: list[Any],
    erase_polys: list[list[list[float]]],
) -> tuple[np.ndarray, np.ndarray]:
    """Fuse contiguous AffineTransforms and nonlinear SampleMapTransforms into minimal cv2.remap passes."""
    from aglaia.processors.replay_transform import AffineTransform, remap_by_coords

    buf = _apply_erase_polygons(src_bgr, erase_polys)
    mask = np.full(buf.shape[:2], 255, dtype=np.uint8)

    pending = np.eye(3, dtype=np.float64)
    cur_w, cur_h = buf.shape[1], buf.shape[0]

    def _flush(b: np.ndarray, m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        nonlocal pending
        if np.allclose(pending, np.eye(3)):
            return b, m
        border = (255, 255, 255) if b.ndim == 3 else 255
        out_b = cv2.warpPerspective(
            b, pending, (cur_w, cur_h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=border
        )
        out_m = cv2.warpPerspective(
            m, pending, (cur_w, cur_h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0
        )
        pending = np.eye(3, dtype=np.float64)
        return out_b, out_m

    for warp in transforms:
        if isinstance(warp, AffineTransform):
            pending = warp.H @ pending
            cur_w, cur_h = int(warp.out_wh[0]), int(warp.out_wh[1])
        else:
            im_x, im_y, pad = warp.make_map((cur_h, cur_w))
            bx = im_x - pad
            by = im_y - pad
            Hinv = np.linalg.inv(pending)
            wq = Hinv[2, 0] * bx + Hinv[2, 1] * by + Hinv[2, 2]
            sx = ((Hinv[0, 0] * bx + Hinv[0, 1] * by + Hinv[0, 2]) / wq).astype(np.float32)
            sy = ((Hinv[1, 0] * bx + Hinv[1, 1] * by + Hinv[1, 2]) / wq).astype(np.float32)
            buf, mask = remap_by_coords(buf, mask, sx, sy)
            pending = np.eye(3, dtype=np.float64)
            cur_w, cur_h = im_x.shape[1], im_x.shape[0]

    return _flush(buf, mask)


def fit_to_uniform_canvas(
    img: np.ndarray,
    target_wh: tuple[int, int],
    *,
    margin_frac: float = 0.025,
) -> np.ndarray:
    """Place rendered page onto a uniform white physical canvas (ScanSnap consistent trim box)."""
    tw, th = int(target_wh[0]), int(target_wh[1])
    h, w = img.shape[:2]
    if w == tw and h == th:
        return img

    pad_x = int(round(tw * margin_frac))
    pad_y = int(round(th * margin_frac))
    avail_w = max(16, tw - 2 * pad_x)
    avail_h = max(16, th - 2 * pad_y)
    scale = min(avail_w / float(w), avail_h / float(h))
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))

    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(img, (nw, nh), interpolation=interp)

    if img.ndim == 3:
        canvas = np.full((th, tw, 3), 255, dtype=np.uint8)
    else:
        canvas = np.full((th, tw), 255, dtype=np.uint8)

    ox = (tw - nw) // 2
    oy = (th - nh) // 2
    canvas[oy : oy + nh, ox : ox + nw] = resized
    return canvas


def resolve_target_canvas_px(preset: str, dpi: float, fallback_wh: tuple[int, int]) -> tuple[int, int]:
    key = (preset or "auto").lower().strip()
    if key in BOOK_SIZE_PRESETS_MM:
        w_mm, h_mm = BOOK_SIZE_PRESETS_MM[key]
        return int(round(w_mm * dpi / 25.4)), int(round(h_mm * dpi / 25.4))
    return fallback_wh


def process_single_page(
    src_bgr: np.ndarray,
    config: PageProcessConfig,
    *,
    manual_overrides: Optional[dict[str, Any]] = None,
    neighbor_six_points: Optional[list[list[float]]] = None,
    forced_rotation_deg: Optional[int] = None,
) -> PageProcessResult:
    """Run orientation -> UVDoc CoreML 4-edge + 3D dewarping -> ScanSnap Tone -> uniform 300 DPI canvas."""
    overrides = manual_overrides or {}

    # ── Stage A0: Always orient upright FIRST so both UVDoc & 6-point manual replay use upright coords ──
    if forced_rotation_deg is not None:
        auto_rot = int(forced_rotation_deg) % 360
        oriented_bgr = rotate_image_cw(src_bgr, auto_rot)
    elif overrides.get("rotation_deg") is not None:
        auto_rot = int(overrides["rotation_deg"]) % 360
        oriented_bgr = rotate_image_cw(src_bgr, auto_rot)
    else:
        oriented_bgr, auto_rot = auto_orient_page(src_bgr, writing_mode=config.writing_mode)

    h, w = oriented_bgr.shape[:2]
    sharpness = _compute_sharpness(oriented_bgr)

    manual_six = overrides.get("six_points_norm")
    manual_erase = overrides.get("erase_polys") or []
    tone_mode = str(overrides.get("tone_mode") or config.tone_mode)
    if "remove_fingers" in overrides and overrides["remove_fingers"] is not None:
        remove_fingers = bool(overrides["remove_fingers"])
    else:
        remove_fingers = bool(config.remove_fingers)

    # ── Fast Path: Manual 6-point C¹ zero-overshoot arc-length override (<0.08s replay) ──
    if manual_six is not None and len(manual_six) == 6:
        pts_norm = np.clip(np.asarray(manual_six, dtype=np.float64).reshape(6, 2), 0.0, 1.0)
        pts_px = np.column_stack([pts_norm[:, 0] * float(w - 1), pts_norm[:, 1] * float(h - 1)])
        tl, tm, tr, bl, bm, br = pts_px

        # Compute physical arc lengths first to preserve true aspect ratio (w_arc / h_arc)
        _, top_arc_len = _eval_asym_curve_arclen(tl, tm, tr, 64)
        _, bot_arc_len = _eval_asym_curve_arclen(bl, bm, br, 64)
        w_arc = 0.5 * (top_arc_len + bot_arc_len)
        h_arc = 0.5 * (float(np.hypot(*(bl - tl))) + float(np.hypot(*(br - tr))))
        nat_h = h
        nat_w = int(np.clip(round(nat_h * (w_arc / max(1.0, h_arc))), int(h * 0.40), int(h * 0.98)))
        if config.fixed_canvas_px is not None:
            sc_m = min(1.0, float(config.fixed_canvas_px[0]) * 0.96 / max(1, nat_w), float(config.fixed_canvas_px[1]) * 0.96 / max(1, nat_h))
            out_w, out_h = max(64, int(round(nat_w * sc_m))), max(64, int(round(nat_h * sc_m)))
        else:
            out_w, out_h = nat_w, nat_h

        top_xy, _ = _eval_asym_curve_arclen(tl, tm, tr, out_w)
        bot_xy, _ = _eval_asym_curve_arclen(bl, bm, br, out_w)
        v_col = np.linspace(0.0, 1.0, out_h, dtype=np.float64)[:, None]
        map_x = ((1.0 - v_col) * top_xy[None, :, 0] + v_col * bot_xy[None, :, 0]).astype(np.float32)
        map_y = ((1.0 - v_col) * top_xy[None, :, 1] + v_col * bot_xy[None, :, 1]).astype(np.float32)

        work_bgr = _apply_erase_polygons(oriented_bgr, manual_erase) if manual_erase else oriented_bgr
        replayed_bgr = cv2.remap(
            work_bgr, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255)
        )
        # ── Stage B.5: Border-connected finger, nail & contact-shadow removal (before tone whitening) ──
        finger_removed = False
        finger_area_ratio = 0.0
        finger_near_text = False
        if remove_fingers:
            f_res = remove_border_fingers(replayed_bgr, binding_side=config.binding_side)
            replayed_bgr = f_res.image
            finger_removed = f_res.finger_detected
            finger_area_ratio = f_res.mask_area_ratio
            finger_near_text = bool(f_res.near_text and f_res.mask_area_ratio >= 0.004)
        rendered, is_color, color_score = render_scansnap_page(
            replayed_bgr,
            mode=tone_mode,
            white_clip=config.white_clip,
            black_clip=config.black_clip,
            ink_gamma=config.ink_gamma,
        )
        ink_density, edge_residue_ratio = _measure_ink_and_edge_residue(rendered)
        target_wh = config.fixed_canvas_px or resolve_target_canvas_px(
            config.page_size_preset, config.target_dpi, (rendered.shape[1], rendered.shape[0])
        )
        rendered = fit_to_uniform_canvas(rendered, target_wh)

        top_chord_y = 0.5 * (pts_norm[0, 1] + pts_norm[2, 1])
        bot_chord_y = 0.5 * (pts_norm[3, 1] + pts_norm[5, 1])
        curv = round(float(0.5 * (abs(pts_norm[1, 1] - top_chord_y) + abs(pts_norm[4, 1] - bot_chord_y))), 4)
        return PageProcessResult(
            image=rendered,
            is_color=is_color,
            color_score=color_score,
            dewarp_mode="manual_6pt",
            curvature_score=curv,
            fallback_used=False,
            finger_detected=bool(manual_erase) or finger_near_text,
            sharpness_score=sharpness,
            six_points_norm=pts_norm.tolist(),
            ink_density=ink_density,
            edge_residue_ratio=edge_residue_ratio,
            auto_rotation_deg=auto_rot,
            finger_removed=finger_removed,
            finger_area_ratio=finger_area_ratio,
            finger_near_text=finger_near_text,
            replay_recipe={
                "mode": "manual_6pt",
                "six_points_norm": pts_norm.tolist(),
                "tone_mode": tone_mode,
                "remove_fingers": remove_fingers,
                "auto_rotation_deg": auto_rot,
            },
        )

    # ── Stage A+B: Unified Book Boundary Engine (6-pt physical lock + 3D C¹ line dewarp) ──
    # Falls back safely to UVDoc direct grid when physical boundary confidence is low.
    work_bgr = _apply_erase_polygons(oriented_bgr, manual_erase) if manual_erase else oriented_bgr
    eff_binding_side = config.binding_side
    boundary_used = False
    try:
        b_res = detect_single_page_six_points(work_bgr, binding_side=config.binding_side)
        if b_res.six_points_norm is not None and b_res.confidence >= 0.45:
            single_tgt = config.fixed_canvas_px or (
                resolve_target_canvas_px(config.page_size_preset, config.target_dpi, (w, h))
                if config.page_size_preset != "auto"
                else None
            )
            dewarped_bgr, six_pts_norm_out, curvature_out = dewarp_single_page_from_boundary(
                work_bgr, b_res, writing_mode=config.writing_mode, target_canvas_px=single_tgt
            )
            eff_binding_side = b_res.binding_side or config.binding_side
            dewarp_mode = "unified_boundary_c1_3d"
            boundary_used = True
    except Exception:
        boundary_used = False

    if not boundary_used:
        uv = dewarp_uvdoc(work_bgr, writing_mode=config.writing_mode, binding_side=config.binding_side)
        dewarped_bgr = uv.image
        six_pts_norm_out = uv.six_points_norm
        curvature_out = uv.curvature_score
        dewarp_mode = "uvdoc_asym6pt_coreml" if "CoreML" in uv.provider else "uvdoc_asym6pt_cpu"

    # ── Stage B.5: Border-connected finger, nail & contact-shadow removal (before tone whitening) ──
    finger_removed = False
    finger_area_ratio = 0.0
    finger_near_text = False
    if remove_fingers:
        f_res = remove_border_fingers(dewarped_bgr, binding_side=eff_binding_side)
        dewarped_bgr = f_res.image
        finger_removed = f_res.finger_detected
        finger_area_ratio = f_res.mask_area_ratio
        finger_near_text = bool(f_res.near_text and f_res.mask_area_ratio >= 0.004)

    # ── Stage C: ScanSnap Tone Renderer (#FFFFFF + smooth 8-bit ink + auto color/gray) ──
    rendered, is_color, color_score = render_scansnap_page(
        dewarped_bgr,
        mode=tone_mode,
        white_clip=config.white_clip,
        black_clip=config.black_clip,
        ink_gamma=config.ink_gamma,
    )

    # ── Stage D: Fast (<10 ms) outer desk/sleeve & facing-page sliver cleanup (size-preserving) ──
    rendered = clean_scansnap_borders_fast(
        rendered, writing_mode=config.writing_mode, binding_side=eff_binding_side, crop_to_ink=False
    )
    ink_density, edge_residue_ratio = _measure_ink_and_edge_residue(rendered)

    # ── Uniform Physical Canvas Placement (300 DPI) ──
    target_wh = config.fixed_canvas_px or resolve_target_canvas_px(
        config.page_size_preset, config.target_dpi, (rendered.shape[1], rendered.shape[0])
    )
    rendered = fit_to_uniform_canvas(rendered, target_wh, margin_frac=0.030)

    return PageProcessResult(
        image=rendered,
        is_color=is_color,
        color_score=color_score,
        dewarp_mode=dewarp_mode,
        curvature_score=curvature_out,
        fallback_used=not boundary_used,
        finger_detected=finger_near_text,
        sharpness_score=sharpness,
        six_points_norm=six_pts_norm_out,
        ink_density=ink_density,
        edge_residue_ratio=edge_residue_ratio,
        auto_rotation_deg=auto_rot,
        finger_removed=finger_removed,
        finger_area_ratio=finger_area_ratio,
        finger_near_text=finger_near_text,
        replay_recipe={
            "mode": dewarp_mode,
            "six_points_norm": six_pts_norm_out,
            "tone_mode": tone_mode,
            "remove_fingers": remove_fingers,
            "auto_rotation_deg": auto_rot,
        },
    )


def extract_calibration_prior(
    ten_points_norm: Optional[list[list[float]]],
    six_points_norm: Optional[list[list[float]]],
    tone_mode: str,
    remove_fingers: bool,
) -> dict[str, Any]:
    """Extract a compact book-level calibration prior from user-verified geometry for handheld batching."""
    prior: dict[str, Any] = {
        "tone_mode": str(tone_mode or "auto"),
        "remove_fingers": bool(remove_fingers),
    }

    if ten_points_norm is not None and len(ten_points_norm) == 10:
        p = np.clip(np.asarray(ten_points_norm, dtype=np.float64).reshape(10, 2), 0.0, 1.0)
        gx_top = float(p[2, 0])
        gx_bot = float(p[7, 0])
        m_left = 0.5 * float(p[0, 0] + p[5, 0])
        m_right = 1.0 - 0.5 * float(p[4, 0] + p[9, 0])
        m_top = float(np.mean([p[0, 1], p[2, 1], p[4, 1]]))
        m_bot = 1.0 - float(np.mean([p[5, 1], p[7, 1], p[9, 1]]))

        la_top = float(p[1, 1] - 0.5 * (p[0, 1] + p[2, 1]))
        ra_top = float(p[3, 1] - 0.5 * (p[2, 1] + p[4, 1]))
        la_bot = float(p[6, 1] - 0.5 * (p[5, 1] + p[7, 1]))
        ra_bot = float(p[8, 1] - 0.5 * (p[7, 1] + p[9, 1]))
        curvature = 0.25 * (abs(la_top) + abs(ra_top) + abs(la_bot) + abs(ra_bot))

        prior.update(
            {
                "gutter_x_top": round(gx_top, 5),
                "gutter_x_bot": round(gx_bot, 5),
                "margin_lr": [round(m_left, 5), round(m_right, 5)],
                "margin_tb": [round(m_top, 5), round(m_bot, 5)],
                "left_arch_top": round(la_top, 5),
                "right_arch_top": round(ra_top, 5),
                "left_arch_bot": round(la_bot, 5),
                "right_arch_bot": round(ra_bot, 5),
                "curvature": round(curvature, 5),
                "ten_points_norm": [[round(float(x), 5), round(float(y), 5)] for x, y in p],
            }
        )
    elif six_points_norm is not None and len(six_points_norm) == 6:
        p = np.clip(np.asarray(six_points_norm, dtype=np.float64).reshape(6, 2), 0.0, 1.0)
        m_left = 0.5 * float(p[0, 0] + p[3, 0])
        m_right = 1.0 - 0.5 * float(p[2, 0] + p[5, 0])
        a_top = float(p[1, 1] - 0.5 * (p[0, 1] + p[2, 1]))
        a_bot = float(p[4, 1] - 0.5 * (p[3, 1] + p[5, 1]))
        curvature = 0.5 * (abs(a_top) + abs(a_bot))
        prior.update(
            {
                "margin_lr": [round(m_left, 5), round(m_right, 5)],
                "arch_top": round(a_top, 5),
                "arch_bot": round(a_bot, 5),
                "curvature": round(curvature, 5),
                "six_points_norm": [[round(float(x), 5), round(float(y), 5)] for x, y in p],
            }
        )
    return prior


def process_spread_ten_points(
    spread_bgr: np.ndarray,
    ten_points_norm: list[list[float]],
    config: PageProcessConfig,
    *,
    binding_direction: str = "l2r",
    manual_overrides: Optional[dict[str, Any]] = None,
) -> tuple[PageProcessResult, PageProcessResult]:
    """Dewarp a full upright 2-page spread directly from 10 shared-spine control points.

    Point layout on `spread_bgr`: [TL, TLM, TM, TRM, TR, BL, BLM, BM, BRM, BR]
      - Left half uses [p[0], p[1], p[2], p[5], p[6], p[7]] (binding_side='right')
      - Right half uses [p[2], p[3], p[4], p[7], p[8], p[9]] (binding_side='left')

    Remaps directly from full-res `spread_bgr` via `_eval_asym_curve_arclen` (zero gap,
    zero gutter cutoff, arc-length un-compression near spine), then applies finger removal,
    ScanSnap tone rendering, spine-protected border cleanup, and uniform canvas placement.

    Returns (first_res, second_res) ordered by `binding_direction`:
      - 'l2r': (left_res, right_res)
      - 'r2l': (right_res, left_res)
    """
    overrides = manual_overrides or {}
    pts_in = overrides.get("ten_points_norm") or ten_points_norm
    if pts_in is None or len(pts_in) != 10:
        raise ValueError("ten_points_norm must contain exactly 10 [x, y] normalized points")

    rot_deg = int(overrides.get("rotation_deg") or 0) % 360
    work_spread = rotate_image_cw(spread_bgr, rot_deg) if rot_deg != 0 else spread_bgr
    manual_erase = overrides.get("erase_polys") or []
    if manual_erase:
        work_spread = _apply_erase_polygons(work_spread, manual_erase)

    tone_mode = str(overrides.get("tone_mode") or config.tone_mode)
    if "remove_fingers" in overrides and overrides["remove_fingers"] is not None:
        remove_fingers = bool(overrides["remove_fingers"])
    else:
        remove_fingers = bool(config.remove_fingers)

    h, w = work_spread.shape[:2]
    pts_norm = np.clip(np.asarray(pts_in, dtype=np.float64).reshape(10, 2), 0.0, 1.0)
    ten_list = [[round(float(x), 5), round(float(y), 5)] for x, y in pts_norm]
    sharpness = _compute_sharpness(work_spread)

    def _render_half(indices: list[int], half_binding_side: str, half_side: str) -> PageProcessResult:
        half_norm = pts_norm[indices]
        half_px = np.column_stack(
            [half_norm[:, 0] * float(w - 1), half_norm[:, 1] * float(h - 1)]
        )
        tl, tm, tr, bl, bm, br = half_px

        _, top_arc_len = _eval_asym_curve_arclen(tl, tm, tr, 64)
        _, bot_arc_len = _eval_asym_curve_arclen(bl, bm, br, 64)
        w_arc = 0.5 * (top_arc_len + bot_arc_len)
        h_arc = 0.5 * (float(np.hypot(*(bl - tl))) + float(np.hypot(*(br - tr))))
        nat_h = max(64, int(round(h_arc)))
        nat_w = int(np.clip(round(nat_h * (w_arc / max(1.0, h_arc))), int(nat_h * 0.40), int(nat_h * 0.98)))
        if config.fixed_canvas_px is not None:
            sc_s = min(1.0, float(config.fixed_canvas_px[0]) * 0.96 / max(1, nat_w), float(config.fixed_canvas_px[1]) * 0.96 / max(1, nat_h))
            out_w, out_h = max(64, int(round(nat_w * sc_s))), max(64, int(round(nat_h * sc_s)))
        else:
            out_w, out_h = nat_w, nat_h

        top_xy, _ = _eval_asym_curve_arclen(tl, tm, tr, out_w)
        bot_xy, _ = _eval_asym_curve_arclen(bl, bm, br, out_w)
        v_col = np.linspace(0.0, 1.0, out_h, dtype=np.float64)[:, None]
        map_x = ((1.0 - v_col) * top_xy[None, :, 0] + v_col * bot_xy[None, :, 0]).astype(np.float32)
        map_y = ((1.0 - v_col) * top_xy[None, :, 1] + v_col * bot_xy[None, :, 1]).astype(np.float32)

        half_bgr = cv2.remap(
            work_spread,
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(255, 255, 255),
        )

        finger_removed = False
        finger_area_ratio = 0.0
        finger_near_text = False
        if remove_fingers:
            f_res = remove_border_fingers(half_bgr, binding_side=half_binding_side)
            half_bgr = f_res.image
            finger_removed = f_res.finger_detected
            finger_area_ratio = f_res.mask_area_ratio
            finger_near_text = bool(f_res.near_text and f_res.mask_area_ratio >= 0.004)

        rendered, is_color, color_score = render_scansnap_page(
            half_bgr,
            mode=tone_mode,
            white_clip=config.white_clip,
            black_clip=config.black_clip,
            ink_gamma=config.ink_gamma,
        )
        rendered = clean_scansnap_borders_fast(
            rendered, writing_mode=config.writing_mode, binding_side=half_binding_side, crop_to_ink=False
        )
        ink_density, edge_residue_ratio = _measure_ink_and_edge_residue(rendered)
        target_wh = config.fixed_canvas_px or resolve_target_canvas_px(
            config.page_size_preset, config.target_dpi, (rendered.shape[1], rendered.shape[0])
        )
        rendered = fit_to_uniform_canvas(rendered, target_wh, margin_frac=0.030)

        top_chord_y = 0.5 * (half_norm[0, 1] + half_norm[2, 1])
        bot_chord_y = 0.5 * (half_norm[3, 1] + half_norm[5, 1])
        curv = round(float(0.5 * (abs(half_norm[1, 1] - top_chord_y) + abs(half_norm[4, 1] - bot_chord_y))), 4)
        half_six_list = [[round(float(x), 5), round(float(y), 5)] for x, y in half_norm]

        return PageProcessResult(
            image=rendered,
            is_color=is_color,
            color_score=color_score,
            dewarp_mode="spread_10pt",
            curvature_score=curv,
            fallback_used=False,
            finger_detected=bool(manual_erase) or finger_near_text,
            sharpness_score=sharpness,
            six_points_norm=half_six_list,
            ink_density=ink_density,
            edge_residue_ratio=edge_residue_ratio,
            auto_rotation_deg=rot_deg,
            finger_removed=finger_removed,
            finger_area_ratio=finger_area_ratio,
            finger_near_text=finger_near_text,
            replay_recipe={
                "mode": "spread_10pt",
                "half_side": half_side,
                "binding_side": half_binding_side,
                "ten_points_norm": ten_list,
                "six_points_norm": half_six_list,
                "tone_mode": tone_mode,
                "remove_fingers": remove_fingers,
                "auto_rotation_deg": rot_deg,
            },
        )

    left_res = _render_half([0, 1, 2, 5, 6, 7], half_binding_side="right", half_side="left")
    right_res = _render_half([2, 3, 4, 7, 8, 9], half_binding_side="left", half_side="right")

    if (binding_direction or "l2r").lower().strip() == "r2l":
        return right_res, left_res
    return left_res, right_res


def process_spread_unified(
    spread_bgr: np.ndarray,
    config: PageProcessConfig,
    *,
    binding_direction: str = "l2r",
    book_prior: Optional[dict[str, Any]] = None,
) -> tuple[PageProcessResult, PageProcessResult, list[list[float]]]:
    """Single-pass unified 2-page spread detection + zero-drift 3D C¹ line/rule dewarping.

    Eliminates white-polygon split contamination and 3x redundant Vision OCR passes by:
      1. Running `detect_spread_ten_points_v2` ONCE on the uncorrupted upright `spread_bgr`
      2. Dewarping left and right halves directly from `spread_bgr` via polygon-masked
         `dewarp_single_page_from_boundary` (preserving exact outer physical edges + solving
         internal 3D spine curvature on each half)
      3. Applying spine-protected finger removal, ScanSnap tone whitening, border cleanup,
         and uniform physical canvas sizing across both halves.

    Returns (first_res, second_res, ten_points_norm).
    """
    from .aglaia_plugins.physical_paper_detector import detect_spread_ten_points

    b_spread = detect_spread_ten_points_v2(spread_bgr, book_prior=book_prior)
    if (
        b_spread.ten_points_norm is None
        or len(b_spread.ten_points_norm) != 10
        or b_spread.left_half_boundary is None
        or b_spread.right_half_boundary is None
        or b_spread.confidence < 0.38
    ):
        ten_fb, _ = detect_spread_ten_points(spread_bgr, book_prior=book_prior)
        r1, r2 = process_spread_ten_points(spread_bgr, ten_fb, config, binding_direction=binding_direction)
        return r1, r2, ten_fb

    sharpness = _compute_sharpness(spread_bgr)
    tone_mode = str(config.tone_mode or "auto")
    remove_fingers = bool(config.remove_fingers)
    shared_canvas: Optional[tuple[int, int]] = config.fixed_canvas_px

    def _process_half(half_b, half_side: str) -> tuple[PageProcessResult, list[list[float]]]:
        nonlocal shared_canvas
        half_tgt = shared_canvas or (
            resolve_target_canvas_px(config.page_size_preset, config.target_dpi, (spread_bgr.shape[1] // 2, spread_bgr.shape[0]))
            if config.page_size_preset != "auto"
            else None
        )
        dewarped_bgr, six_out, curv_out = dewarp_single_page_from_boundary(
            spread_bgr, half_b, writing_mode=config.writing_mode, target_canvas_px=half_tgt
        )
        b_side = half_b.binding_side
        finger_removed = False
        finger_area_ratio = 0.0
        finger_near_text = False
        if remove_fingers:
            f_res = remove_border_fingers(dewarped_bgr, binding_side=b_side)
            dewarped_bgr = f_res.image
            finger_removed = f_res.finger_detected
            finger_area_ratio = f_res.mask_area_ratio
            finger_near_text = bool(f_res.near_text and f_res.mask_area_ratio >= 0.004)

        rendered, is_color, color_score = render_scansnap_page(
            dewarped_bgr,
            mode=tone_mode,
            white_clip=config.white_clip,
            black_clip=config.black_clip,
            ink_gamma=config.ink_gamma,
        )
        rendered = clean_scansnap_borders_fast(
            rendered, writing_mode=config.writing_mode, binding_side=b_side, crop_to_ink=False
        )
        ink_density, edge_residue_ratio = _measure_ink_and_edge_residue(rendered)

        target_wh = shared_canvas or resolve_target_canvas_px(
            config.page_size_preset, config.target_dpi, (rendered.shape[1], rendered.shape[0])
        )
        if shared_canvas is None:
            shared_canvas = target_wh
        rendered = fit_to_uniform_canvas(rendered, target_wh, margin_frac=0.030)

        res = PageProcessResult(
            image=rendered,
            is_color=is_color,
            color_score=color_score,
            dewarp_mode="unified_spread_c1_3d",
            curvature_score=curv_out,
            fallback_used=False,
            finger_detected=finger_near_text,
            sharpness_score=sharpness,
            six_points_norm=six_out,
            ink_density=ink_density,
            edge_residue_ratio=edge_residue_ratio,
            auto_rotation_deg=0,
            finger_removed=finger_removed,
            finger_area_ratio=finger_area_ratio,
            finger_near_text=finger_near_text,
            replay_recipe={
                "mode": "unified_spread_c1_3d",
                "half_side": half_side,
                "binding_side": b_side,
                "six_points_norm": six_out,
                "tone_mode": tone_mode,
                "remove_fingers": remove_fingers,
                "auto_rotation_deg": 0,
            },
        )
        return res, six_out

    left_res, l_six = _process_half(b_spread.left_half_boundary, "left")
    right_res, r_six = _process_half(b_spread.right_half_boundary, "right")

    # Fuse refined left/right 6-point curves into a coherent 10-point handle array for UI editor
    # without letting an outlier half drag its healthy sibling across the spine V-notch.
    tm_x = round(0.5 * (l_six[2][0] + r_six[0][0]), 5)
    bm_x = round(0.5 * (l_six[5][0] + r_six[3][0]), 5)
    orig_ten = b_spread.ten_points_norm
    if abs(l_six[2][1] - r_six[0][1]) <= 0.030:
        tm_y = round(max(l_six[2][1], r_six[0][1]), 5)
    else:
        ref_tmy = float(orig_ten[2][1])
        tm_y = round(l_six[2][1] if abs(l_six[2][1] - ref_tmy) <= abs(r_six[0][1] - ref_tmy) else r_six[0][1], 5)
    if abs(l_six[5][1] - r_six[3][1]) <= 0.030:
        bm_y = round(min(l_six[5][1], r_six[3][1]), 5)
    else:
        ref_bmy = float(orig_ten[7][1])
        bm_y = round(l_six[5][1] if abs(l_six[5][1] - ref_bmy) <= abs(r_six[3][1] - ref_bmy) else r_six[3][1], 5)
    ten_pts = [
        [round(l_six[0][0], 5), round(l_six[0][1], 5)],
        [round(l_six[1][0], 5), round(l_six[1][1], 5)],
        [tm_x, tm_y],
        [round(r_six[1][0], 5), round(r_six[1][1], 5)],
        [round(r_six[2][0], 5), round(r_six[2][1], 5)],
        [round(l_six[3][0], 5), round(l_six[3][1], 5)],
        [round(l_six[4][0], 5), round(l_six[4][1], 5)],
        [bm_x, bm_y],
        [round(r_six[4][0], 5), round(r_six[4][1], 5)],
        [round(r_six[5][0], 5), round(r_six[5][1], 5)],
    ]
    left_res.replay_recipe["ten_points_norm"] = ten_pts
    right_res.replay_recipe["ten_points_norm"] = ten_pts

    if (binding_direction or "l2r").lower().strip() == "r2l":
        return right_res, left_res, ten_pts
    return left_res, right_res, ten_pts
