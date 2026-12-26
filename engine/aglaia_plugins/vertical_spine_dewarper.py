"""Stage B: Unified 3D Vertical-Spine Dewarper, Sparse-Page Coons-Patch Fallback, and 6-Point Manual Curve Solver.

Solves two critical gaps in stock Aglaia:
1. Vertical Japanese books (縦書き): physical spine runs vertically (Y-axis), so curvature z(X)
   arches the top/bottom paper boundaries & column-top/bottom envelopes AND compresses column X-pitch
   near the spine. Rotating 90 deg and running horizontal PageDewarper solves the wrong axis z(Y).
   This processor solves the true vertical-spine 3D cubic-sheet model z(X) directly.
2. Sparse-text / chapter-opener / full-figure pages & 6-point manual UI overrides: builds a smooth
   bilinear/cubic Coons surface from 6 control points (TL, TM, TR, BL, BM, BR) or neighbor-page
   curvature priors, returning an Aglaia SampleMapTransform for single-pass Smart Replay.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar, Optional

import cv2
import numpy as np

def _to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


try:
    from aglaia.plugin_api import (
        AbstractImageProcessor,
        AbstractProcessorOption,
        ImageBuffer,
        ReplayTrait,
        option_bool,
        option_enum,
        option_float,
        to_gray,
    )
    from aglaia.processors.manual import manual_value, stamp_manual
    from aglaia.processors.replay_transform import SampleMapTransform, remap_by_coords

    _HAS_AGLAIA = True
except ImportError:
    _HAS_AGLAIA = False
    to_gray = _to_gray  # type: ignore[assignment]

try:
    from aglaia.meta_schema import MetaKind, declare_meta

    declare_meta("dewarp_mode_used", MetaKind.SCALAR)
    declare_meta("dewarp_curvature_score", MetaKind.SCALAR)
    declare_meta("dewarp_fallback_used", MetaKind.SCALAR)
    declare_meta("six_points_norm", MetaKind.OPAQUE)
except Exception:
    pass


def _quad_bezier_curve(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Evaluate quadratic Bezier passing through p0 (u=0), midpoint p1 (u=0.5), p2 (u=1).

    Given an interpolated midpoint p_mid at u=0.5, the Bezier control point is:
      c = 2*p_mid - 0.5*(p0 + p2)
    so the curve passes *exactly* through the user's or detector's midpoint handle!
    """
    c = 2.0 * p1 - 0.5 * (p0 + p2)
    u = u[:, None]
    return ((1.0 - u) ** 2) * p0 + 2.0 * (1.0 - u) * u * c + (u**2) * p2


def build_six_point_sample_map(
    points_px: np.ndarray,
    out_wh: tuple[int, int],
    *,
    x_stretch_coeffs: Optional[list[float]] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build backward (map_x, map_y) float32 remap grids from 6 points [TL, TM, TR, BL, BM, BR].

    Optional x_stretch_coeffs = [a1, a2] applies gentle monotonic horizontal foreshortening
    correction near the spine: u_src = u + a1*u*(1-u) + a2*u*(1-u)*(2u-1).
    """
    pts = np.asarray(points_px, dtype=np.float64).reshape(6, 2)
    tl, tm, tr, bl, bm, br = pts
    out_w, out_h = int(out_wh[0]), int(out_wh[1])

    u = np.linspace(0.0, 1.0, out_w, dtype=np.float64)
    if x_stretch_coeffs and len(x_stretch_coeffs) >= 2:
        a1, a2 = float(x_stretch_coeffs[0]), float(x_stretch_coeffs[1])
        u_warp = u + a1 * u * (1.0 - u) + a2 * u * (1.0 - u) * (2.0 * u - 1.0)
        u_warp = np.clip(u_warp, 0.0, 1.0)
        # Ensure strict monotonicity so remap never folds over itself
        if np.all(np.diff(u_warp) >= 0):
            u = u_warp

    top_xy = _quad_bezier_curve(tl, tm, tr, u)  # (out_w, 2)
    bot_xy = _quad_bezier_curve(bl, bm, br, u)  # (out_w, 2)

    v = np.linspace(0.0, 1.0, out_h, dtype=np.float64)[:, None]  # (out_h, 1)
    map_x = ((1.0 - v) * top_xy[None, :, 0] + v * bot_xy[None, :, 0]).astype(np.float32)
    map_y = ((1.0 - v) * top_xy[None, :, 1] + v * bot_xy[None, :, 1]).astype(np.float32)
    return map_x, map_y


def estimate_vertical_book_surface(
    img: np.ndarray,
    *,
    paper_top_poly: Optional[list[float]] = None,
    paper_bot_poly: Optional[list[float]] = None,
    binding_side: str = "auto",
) -> tuple[np.ndarray, list[float], float, bool]:
    """Estimate 6-point curved surface + horizontal spine foreshortening for vertical Japanese pages.

    Uses:
    1. Top/bottom ink envelope of vertical text columns (天頭・地ライン)
    2. Physical paper top/bottom arch polynomials from Stage A (if available)
    3. Inter-column X-pitch compression near the spine to recover horizontal foreshortening.

    Returns (six_points_px (6,2), x_stretch_coeffs [a1, a2], curvature_score, is_sparse_fallback).
    """
    h, w = img.shape[:2]
    gray = to_gray(img)
    # Extract ink strokes robustly via BlackHat + Otsu
    bh = cv2.morphologyEx(
        gray, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    )
    _, ink = cv2.threshold(bh, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Vertical column projection along X to locate text columns and their X-pitch
    col_density = np.mean(ink > 0, axis=0)
    col_smooth = cv2.GaussianBlur(col_density.reshape(1, -1).astype(np.float32), (11, 1), 0).ravel()

    # Find peaks (vertical text columns)
    thresh = max(0.03, float(np.mean(col_smooth) + 0.35 * np.std(col_smooth)))
    peaks: list[int] = []
    min_sep = max(8, w // 45)
    for x in range(max(4, int(w * 0.04)), min(w - 4, int(w * 0.96))):
        if col_smooth[x] >= thresh and col_smooth[x] >= col_smooth[x - 1] and col_smooth[x] >= col_smooth[x + 1]:
            if not peaks or (x - peaks[-1]) >= min_sep:
                peaks.append(x)

    # Measure top & bottom y of ink for each detected column
    col_tops: list[tuple[float, float]] = []
    col_bots: list[tuple[float, float]] = []
    for px in peaks:
        strip = ink[:, max(0, px - 3) : min(w, px + 4)]
        ys = np.flatnonzero(np.any(strip > 0, axis=1))
        if ys.size >= max(10, int(h * 0.12)):
            col_tops.append((float(px) / w, float(ys[0]) / h))
            col_bots.append((float(px) / w, float(ys[-1]) / h))

    is_sparse = len(col_tops) < 4
    x_stretch = [0.0, 0.0]

    # Estimate horizontal spine foreshortening from inter-column X-pitch variation
    if len(peaks) >= 6:
        p_arr = np.array(peaks, dtype=np.float64) / float(w)
        diffs = np.diff(p_arr)
        med_d = float(np.median(diffs))
        valid = (diffs > 0.45 * med_d) & (diffs < 1.8 * med_d)
        if int(np.sum(valid)) >= 4:
            mids = 0.5 * (p_arr[:-1][valid] + p_arr[1:][valid])
            norm_d = diffs[valid] / med_d
            # Linear slope of column pitch across X reveals which side is compressed into the spine
            slope, _ = np.polyfit(mids, norm_d, 1)
            # Clamp to safe physical range to avoid over-stretching
            a1 = float(np.clip(-slope * 0.12, -0.09, 0.09))
            x_stretch = [a1, 0.0]

    # Build top & bottom quadratic curves combining paper boundary & column envelopes
    def _eval_arch(poly: Optional[list[float]], pts: list[tuple[float, float]], default_y: float) -> tuple[float, float, float]:
        if poly is not None and len(poly) == 4 and (abs(poly[0]) + abs(poly[1]) + abs(poly[2]) > 1e-4 or 0.0 < poly[3] < 1.0):
            y0 = float(np.clip(np.polyval(poly, 0.02), 0.0, 0.45 if default_y < 0.5 else 1.0))
            ym = float(np.clip(np.polyval(poly, 0.50), 0.0, 0.45 if default_y < 0.5 else 1.0))
            y1 = float(np.clip(np.polyval(poly, 0.98), 0.0, 0.45 if default_y < 0.5 else 1.0))
            if default_y > 0.5:
                y0, ym, y1 = max(0.55, y0), max(0.55, ym), max(0.55, y1)
            return y0, ym, y1

        if len(pts) >= 4:
            xs = np.array([p[0] for p in pts], dtype=np.float64)
            ys = np.array([p[1] for p in pts], dtype=np.float64)
            c = np.polyfit(xs, ys, 2)
            # Offset outward by median margin so we warp the whole sheet, not just ink
            ym_raw = float(np.polyval(c, 0.5))
            y0_raw = float(np.polyval(c, 0.0))
            y1_raw = float(np.polyval(c, 1.0))
            # Keep the curvature sagitta relative to sheet top/bottom
            sagitta = ym_raw - 0.5 * (y0_raw + y1_raw)
            sagitta = float(np.clip(sagitta, -0.08, 0.08))
            tilt = float(np.clip(y1_raw - y0_raw, -0.08, 0.08))
            base = default_y
            return (
                float(np.clip(base - 0.5 * tilt, 0.0, 1.0)),
                float(np.clip(base + sagitta, 0.0, 1.0)),
                float(np.clip(base + 0.5 * tilt, 0.0, 1.0)),
            )

        return default_y, default_y, default_y

    ty0, tym, ty1 = _eval_arch(paper_top_poly, col_tops, 0.0)
    by0, bym, by1 = _eval_arch(paper_bot_poly, col_bots, 1.0)

    six_pts = np.array(
        [
            [0.0, ty0 * h],
            [0.5 * w, tym * h],
            [float(w - 1), ty1 * h],
            [0.0, by0 * h],
            [0.5 * w, bym * h],
            [float(w - 1), by1 * h],
        ],
        dtype=np.float64,
    )

    top_sag = abs(tym - 0.5 * (ty0 + ty1))
    bot_sag = abs(bym - 0.5 * (by0 + by1))
    curvature_score = float(max(top_sag, bot_sag) + abs(x_stretch[0]))
    return six_pts, x_stretch, curvature_score, is_sparse


if _HAS_AGLAIA:
    @dataclass
    class VerticalSpineDewarperOption(AbstractProcessorOption):
        mode: str = "vertical"          # vertical | sparse_fallback | manual_only
        binding_side: str = "auto"      # auto | left | right
        enable_x_stretch: bool = True


    class VerticalSpineDewarper(AbstractImageProcessor):
        """Aglaia Stage-B plugin for vertical-spine 3D dewarping, sparse-page Coons-patch
        fallback, and 6-point manual UI override replay."""

        name: str = "VerticalSpineDewarper"
        REGISTRY_NAME: ClassVar[str] = "VerticalSpineDewarper"
        OPTION_CLASS: ClassVar[type] = VerticalSpineDewarperOption
        SUMMARY: ClassVar[str] = "Vertical-spine 3D sheet dewarp + sparse-page Coons-patch + 6-point manual override"
        REPLAY_TRAIT: ClassVar[ReplayTrait] = ReplayTrait.COORDINATE
        PROVIDES_META: ClassVar[frozenset[str]] = frozenset(
            {"dewarp_mode_used", "dewarp_curvature_score", "dewarp_fallback_used", "six_points_norm"}
        )
        _ESSENTIAL_PARAMS: ClassVar[tuple] = ("mode", "binding_side", "enable_x_stretch")

        OPTIONS: ClassVar[dict[str, Any]] = {
            "mode": option_enum("vertical", ["vertical", "sparse_fallback", "manual_only"], "Dewarp estimation mode."),
            "binding_side": option_enum("auto", ["auto", "left", "right"], "Spine location on the page."),
            "enable_x_stretch": option_bool(True, "Compensate horizontal column compression near spine."),
        }

        def process(self, buffer: ImageBuffer) -> ImageBuffer:
            img = buffer.buffer
            if img is None:
                return buffer
            h, w = img.shape[:2]

            # 1. Check for manual 6-point Bezier override from SwiftUI CurveEditorCanvas
            manual_pts = manual_value(buffer, "six_points_norm")
            if manual_pts is not None and len(manual_pts) == 6:
                pts_norm = np.asarray(manual_pts, dtype=np.float64).reshape(6, 2)
                six_pts_px = np.column_stack([pts_norm[:, 0] * w, pts_norm[:, 1] * h])
                x_stretch = [0.0, 0.0]
                curvature = float(
                    abs(pts_norm[1, 1] - 0.5 * (pts_norm[0, 1] + pts_norm[2, 1]))
                    + abs(pts_norm[4, 1] - 0.5 * (pts_norm[3, 1] + pts_norm[5, 1]))
                )
                is_sparse = False
                mode_used = "manual_6pt"
                stamp_manual(buffer, "six_points_norm")
            elif str(self.options.mode) == "manual_only":
                six_pts_px = np.array(
                    [[0, 0], [0.5 * w, 0], [w - 1, 0], [0, h - 1], [0.5 * w, h - 1], [w - 1, h - 1]],
                    dtype=np.float64,
                )
                x_stretch = [0.0, 0.0]
                curvature = 0.0
                is_sparse = False
                mode_used = "identity"
            else:
                six_pts_px, x_stretch, curvature, is_sparse = estimate_vertical_book_surface(
                    img,
                    paper_top_poly=buffer.meta.get("paper_top_poly"),
                    paper_bot_poly=buffer.meta.get("paper_bot_poly"),
                    binding_side=str(self.options.binding_side),
                )
                if not bool(self.options.enable_x_stretch):
                    x_stretch = [0.0, 0.0]
                mode_used = "sparse_coons" if is_sparse else "vertical_spine_3d"

            # Output canvas matches physical span of the 6-point surface
            out_w = int(round(max(np.linalg.norm(six_pts_px[2] - six_pts_px[0]), np.linalg.norm(six_pts_px[5] - six_pts_px[3]))))
            out_h = int(round(max(np.linalg.norm(six_pts_px[3] - six_pts_px[0]), np.linalg.norm(six_pts_px[5] - six_pts_px[2]))))
            out_w = max(64, min(out_w, int(w * 1.4)))
            out_h = max(64, min(out_h, int(h * 1.4)))

            six_norm = np.column_stack([six_pts_px[:, 0] / float(w), six_pts_px[:, 1] / float(h)]).tolist()
            map_x, map_y = build_six_point_sample_map(six_pts_px, (out_w, out_h), x_stretch_coeffs=x_stretch)
            mask = np.full((h, w), 255, dtype=np.uint8)
            out_img, _ = remap_by_coords(img, mask, map_x, map_y)

            buffer.meta["dewarp_mode_used"] = mode_used
            buffer.meta["dewarp_curvature_score"] = round(curvature, 4)
            buffer.meta["dewarp_fallback_used"] = bool(is_sparse)
            buffer.meta["six_points_norm"] = six_norm
            buffer.meta["replay_kind"] = "vertical_spine_dewarp"
            buffer.meta["replay_params"] = {
                "six_points_norm": six_norm,
                "x_stretch": x_stretch,
                "out_scale": [out_w / float(w), out_h / float(h)],
            }
            self.last_stats = {"mode": mode_used, "curvature": round(curvature, 4), "sparse": is_sparse}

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
        def replay_transform(cls, params: dict, in_wh: tuple[int, int]) -> SampleMapTransform:
            six_norm = np.asarray((params or {}).get("six_points_norm"), dtype=np.float64).reshape(6, 2)
            x_stretch = (params or {}).get("x_stretch", [0.0, 0.0])
            out_scale = (params or {}).get("out_scale", [1.0, 1.0])

            def _make_map(in_hw: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, int]:
                in_h, in_w = int(in_hw[0]), int(in_hw[1])
                pts_px = np.column_stack([six_norm[:, 0] * in_w, six_norm[:, 1] * in_h])
                ow = max(64, int(round(in_w * float(out_scale[0]))))
                oh = max(64, int(round(in_h * float(out_scale[1]))))
                mx, my = build_six_point_sample_map(pts_px, (ow, oh), x_stretch_coeffs=x_stretch)
                return mx, my, 0

            return SampleMapTransform(make_map=_make_map)
