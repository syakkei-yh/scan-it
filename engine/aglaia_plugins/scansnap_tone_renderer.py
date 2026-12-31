"""Stage C: ScanSnap-grade Tone Renderer (ReplayTrait.PIXEL_VALUE).

Forward pass outputs crisp 1-bit wolf++ binary so Aglaia's geometry estimators
(SkewFinder / TrapezoidalCorrection / PageDewarper) see razor-sharp ink baselines.
Smart Replay (apply_replay) runs on the single-pass dewarped original RGB image to produce
destructive sheet-fed scanner (ScanSnap) quality:
  1. Multi-scale LAB illumination & spine-shadow surface division (removes shadows & yellow paper tint)
  2. Soft-knee pure white paper floor (#FFFFFF) that eliminates bleed-through & paper grain
  3. Smooth 8-bit anti-aliased ink tone curve (no 1-bit stair-step jaggies)
  4. 3-vote ensemble auto color/grayscale routing (text pages -> 8-bit DeviceGray, figures -> DeviceRGB)
  5. Optional fixed physical page size placement at 300 DPI.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar, Optional

import cv2
import numpy as np

try:
    from aglaia.plugin_api import (
        AbstractImageProcessor,
        AbstractProcessorOption,
        ImageBuffer,
        ImageType,
        ReplayTrait,
        option_bool,
        option_enum,
        option_float,
        option_int,
        to_gray,
    )
    from aglaia.processors.manual import manual_value, stamp_manual

    _HAS_AGLAIA = True
except ImportError:
    _HAS_AGLAIA = False

try:
    from aglaia.meta_schema import MetaKind, declare_meta

    declare_meta("is_color", MetaKind.SCALAR)
    declare_meta("color_score", MetaKind.SCALAR)
    declare_meta("tone_mode_used", MetaKind.SCALAR)
except Exception:
    pass

FIXED_SEED = 42

# Exact OpenCV LAB (L, 128, 128) -> sRGB grayscale 256-entry LUT
_LAB_L_TO_GRAY_LUT: np.ndarray = cv2.cvtColor(
    np.stack(
        [
            np.arange(256, dtype=np.uint8),
            np.full(256, 128, dtype=np.uint8),
            np.full(256, 128, dtype=np.uint8),
        ],
        axis=-1,
    ).reshape(1, 256, 3),
    cv2.COLOR_LAB2BGR,
)[0, :, 0].copy()
_LAB_L_TO_GRAY_LUT[_LAB_L_TO_GRAY_LUT >= 252] = 255

# Precomputed chroma-fade LUTs for smooth neutral white paper floor (#FFFFFF) in SIMD uint8:
# c_faded = c * (fade_u8 / 255) + offset_u8  ==  128 + (c - 128) * fade
_L_IDX = np.arange(256, dtype=np.float32)
_FADE_F = np.clip((255.0 - _L_IDX) / 42.0, 0.0, 1.0)
_FADE_F[252:] = 0.0
_BG_FADE_U8_LUT: np.ndarray = np.round(_FADE_F * 255.0).astype(np.uint8)
_BG_OFFSET_U8_LUT: np.ndarray = np.round(128.0 * (1.0 - _FADE_F)).astype(np.uint8)
_INV_FADE_OFFSET_LUT: np.ndarray = np.round(128.0 * (1.0 - np.arange(256, dtype=np.float32) / 255.0)).astype(np.uint8)

# Precomputed 64 KB 2D LUT mapping uint8 (a_ch, b_ch) -> chroma preservation weight [0..255]
# Eliminates 4 full-image float32 allocations (da, db, hypot, color_keep) on every color page!
_A_GRID, _B_GRID = np.meshgrid(np.arange(256, dtype=np.float32) - 128.0, np.arange(256, dtype=np.float32) - 128.0, indexing="ij")
_CHROMA_KEEP_2D_LUT: np.ndarray = np.clip(
    np.round(np.clip((np.hypot(_A_GRID, _B_GRID) - 12.0) / 14.0, 0.0, 1.0) * 255.0), 0.0, 255.0
).astype(np.uint8)


def _build_l_lut(white_clip: float, black_clip: float, ink_gamma: float) -> np.ndarray:
    x = np.arange(256, dtype=np.float32)
    span = max(10.0, float(white_clip) - float(black_clip))
    stretched = np.clip((x - float(black_clip)) / span, 0.0, 1.0)
    curved = np.power(stretched, float(ink_gamma))
    lut = np.clip(np.round(curved * 255.0), 0.0, 255.0).astype(np.uint8)
    lut[lut >= 252] = 255
    return lut


def _estimate_surface_and_preview(
    bgr: np.ndarray,
    *,
    l_lut: np.ndarray,
    bg_kernel_frac: float = 0.055,
) -> tuple[np.ndarray, float, float, np.ndarray, float]:
    """Estimate smooth illumination surface B(x,y), paper chroma bias (a_bias, b_bias),
    a 480px cleaned BGR preview (for instant color classification), and core ink darkness."""
    h, w = bgr.shape[:2]
    # Fast strided pre-decimation avoids full 12MP INTER_AREA cost while preserving illumination stats
    stride = max(1, max(h, w) // 960)
    bgr_dec = bgr[::stride, ::stride] if stride > 1 else bgr
    dh, dw = bgr_dec.shape[:2]
    ds = min(1.0, 480.0 / float(max(dh, dw)))
    sw, sh = max(16, int(dw * ds)), max(16, int(dh * ds))
    bgr_small = cv2.resize(bgr_dec, (sw, sh), interpolation=cv2.INTER_AREA) if ds < 1.0 else bgr_dec
    lab_small = cv2.cvtColor(bgr_small, cv2.COLOR_BGR2LAB)
    l_small = lab_small[:, :, 0]

    ksize = max(19, int(round(max(sw, sh) * bg_kernel_frac)) | 1)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    bg_small = cv2.morphologyEx(l_small, cv2.MORPH_CLOSE, se)
    bg_small = cv2.GaussianBlur(bg_small, (ksize | 1, ksize | 1), 0)

    inner_p50 = float(np.percentile(l_small[sh // 6 : 5 * sh // 6, sw // 6 : 5 * sw // 6], 60))
    # Keep bg_floor low enough (e.g. ~50-60 on bright paper) so deep hand/phone/gutter shadows
    # on paper (L~60-130) divide cleanly to white without washing out ink, while pitch-black
    # desk borders (L<35) still stay dark instead of amplifying noise.
    bg_floor = max(42.0, inner_p50 * 0.25)
    bg_small_u8 = np.clip(np.maximum(bg_small.astype(np.float32), bg_floor), 40.0, 255.0).astype(np.uint8)

    l_norm_small = cv2.divide(l_small, bg_small_u8, scale=255.0)
    inner_l = l_norm_small[sh // 8 : 7 * sh // 8, sw // 8 : 7 * sw // 8]
    inner_a = lab_small[sh // 8 : 7 * sh // 8, sw // 8 : 7 * sw // 8, 1]
    inner_b = lab_small[sh // 8 : 7 * sh // 8, sw // 8 : 7 * sw // 8, 2]
    paper_mask = inner_l >= np.percentile(inner_l, 70)
    a_bias = float(np.median(inner_a[paper_mask])) - 128.0 if np.any(paper_mask) else 0.0
    b_bias = float(np.median(inner_b[paper_mask])) - 128.0 if np.any(paper_mask) else 0.0

    # Measure core ink darkness on non-blank pages so pale text gets darkened cleanly
    ink_mask = inner_l < 190
    if float(np.mean(ink_mask)) >= 0.008:
        ink_p15 = float(np.percentile(inner_l[ink_mask], 15))
    else:
        ink_p15 = 0.0

    # Build cleaned 480px preview for fast color classification, preserving colored ink/markers
    # even when LAB division lifts bright red/blue/yellow strokes close to the white floor.
    l_out_small = cv2.LUT(l_norm_small, l_lut)
    a_corr_small = np.clip(lab_small[:, :, 1].astype(np.float32) - 128.0 - a_bias * 0.95, -128.0, 127.0)
    b_corr_small = np.clip(lab_small[:, :, 2].astype(np.float32) - 128.0 - b_bias * 0.95, -128.0, 127.0)
    chroma_small = np.hypot(a_corr_small, b_corr_small)
    # 0.0 for neutral paper -> 1.0 for saturated colored ink/highlighter (chroma >= 26)
    color_keep_small = np.clip((chroma_small - 12.0) / 14.0, 0.0, 1.0)
    l_orig_small = lab_small[:, :, 0].astype(np.float32)
    # Prevent high-L colored strokes (red/orange/blue/green under shadow division) from blowing out to 255
    l_safe_small = np.minimum(l_out_small.astype(np.float32), np.minimum(l_orig_small * 1.15, 232.0))
    l_final_small = np.round(l_out_small.astype(np.float32) * (1.0 - color_keep_small) + l_safe_small * color_keep_small).astype(np.uint8)
    bg_fade = np.maximum(
        np.clip((255.0 - l_final_small.astype(np.float32)) * (1.0 / 42.0), 0.0, 1.0),
        color_keep_small,
    )
    lab_small[:, :, 0] = l_final_small
    lab_small[:, :, 1] = np.clip(np.round(128.0 + a_corr_small * bg_fade), 0.0, 255.0).astype(np.uint8)
    lab_small[:, :, 2] = np.clip(np.round(128.0 + b_corr_small * bg_fade), 0.0, 255.0).astype(np.uint8)
    clean_small_bgr = cv2.cvtColor(lab_small, cv2.COLOR_LAB2BGR)
    return bg_small_u8, a_bias, b_bias, clean_small_bgr, ink_p15


def _apply_color_flatten_fast(
    bgr: np.ndarray,
    bg_small_u8: np.ndarray,
    a_bias: float,
    b_bias: float,
    l_lut: np.ndarray,
) -> np.ndarray:
    """Fast SIMD/LUT full-resolution LAB illumination flattening & chroma neutralization
    with chromatic-ink/highlighter blowout protection and deep-shadow stroke preservation."""
    h, w = bgr.shape[:2]
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    bg_full_u8 = cv2.resize(bg_small_u8, (w, h), interpolation=cv2.INTER_LINEAR)

    # Shift a/b channels by paper bias via a single 3-channel SIMD LUT
    idx = np.arange(256, dtype=np.float32)
    lut_3ch = np.empty((1, 256, 3), dtype=np.uint8)
    lut_3ch[0, :, 0] = np.arange(256, dtype=np.uint8)
    lut_3ch[0, :, 1] = np.clip(np.round(idx - a_bias * 0.95), 0.0, 255.0).astype(np.uint8)
    lut_3ch[0, :, 2] = np.clip(np.round(idx - b_bias * 0.95), 0.0, 255.0).astype(np.uint8)
    lab = cv2.LUT(lab, lut_3ch)

    l_ch, a_ch, b_ch = cv2.split(lab)
    l_norm_u8 = cv2.divide(l_ch, bg_full_u8, scale=255.0)
    l_out = cv2.LUT(l_norm_u8, l_lut)

    # Protect colored ink/highlighters via 64KB 2D uint8 LUT + sparse masking (zero full-res float32!)
    keep_u8 = _CHROMA_KEEP_2D_LUT[a_ch, b_ch]
    c_mask = keep_u8 > 0
    has_color = bool(np.any(c_mask))

    if has_color:
        ck_m = keep_u8[c_mask].astype(np.float32) * (1.0 / 255.0)
        l_out_m = l_out[c_mask].astype(np.float32)
        l_norm_m = l_norm_u8[c_mask].astype(np.float32)
        bg_m = bg_full_u8[c_mask].astype(np.float32)
        l_safe = np.minimum(l_out_m, np.minimum(l_norm_m * 0.96, 234.0))
        # Pull down overly bright normalized colored ink inside deep cast shadows (bg < 170)
        deep_shadow = np.clip((170.0 - bg_m) / 65.0, 0.0, 1.0)
        l_safe = np.minimum(l_safe, l_safe - deep_shadow * ck_m * 24.0)
        l_out_f = l_out_m * (1.0 - ck_m) + np.clip(l_safe, 0.0, 255.0) * ck_m
        l_out[c_mask] = np.clip(np.round(l_out_f), 0.0, 255.0).astype(np.uint8)

    # Gentle deep-shadow ink deepening for dark achromatic text strokes near the gutter
    shadow_ink = (bg_full_u8 < 170) & (l_norm_u8 < 205) & (keep_u8 < 64)
    if np.any(shadow_ink):
        sh_f = np.clip((170.0 - bg_full_u8[shadow_ink].astype(np.float32)) / 80.0, 0.0, 1.0)
        boost = (205.0 - l_norm_u8[shadow_ink].astype(np.float32)) * 0.22 * sh_f
        l_out[shadow_ink] = np.clip(np.round(l_out[shadow_ink].astype(np.float32) - boost), 0.0, 255.0).astype(np.uint8)

    # Pure SIMD uint8 chroma fade, overridden to keep chroma=1.0 on saturated ink/markers
    fade_u8 = cv2.LUT(l_out, _BG_FADE_U8_LUT)
    if has_color:
        fade_u8 = np.maximum(fade_u8, keep_u8)
        offset_u8 = _INV_FADE_OFFSET_LUT[fade_u8]
    else:
        offset_u8 = cv2.LUT(l_out, _BG_OFFSET_U8_LUT)
    a_corr = cv2.add(cv2.multiply(a_ch, fade_u8, scale=1.0 / 255.0), offset_u8)
    b_corr = cv2.add(cv2.multiply(b_ch, fade_u8, scale=1.0 / 255.0), offset_u8)

    merged = cv2.merge((l_out, a_corr, b_corr))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def _binarize_wolf(gray: np.ndarray, window_px: int = 45, k_val: float = 0.25) -> np.ndarray:
    win = max(5, int(window_px))
    if win % 2 == 0:
        win += 1
    try:
        import doxapy

        out = np.empty_like(gray)
        doxa = doxapy.Binarization(doxapy.Binarization.Algorithms.WOLF)
        doxa.initialize(gray)
        doxa.to_binary(out, parameters={"window": win, "k": float(k_val)})
        return out
    except Exception:
        _, out = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return out


def flatten_illumination_scansnap(
    bgr: np.ndarray,
    *,
    white_clip: float = 242.0,
    black_clip: float = 16.0,
    ink_gamma: float = 1.06,
    bg_kernel_frac: float = 0.055,
) -> np.ndarray:
    """Remove uneven lighting, spine shadows, yellowed paper tint, and bleed-through
    while preserving 8-bit smooth anti-aliased ink edges, subtle gray callout boxes, and natural color."""
    l_lut = _build_l_lut(white_clip, black_clip, ink_gamma)
    bg_small_u8, a_bias, b_bias, _, _ = _estimate_surface_and_preview(
        bgr, l_lut=l_lut, bg_kernel_frac=bg_kernel_frac
    )
    return _apply_color_flatten_fast(bgr, bg_small_u8, a_bias, b_bias, l_lut)


def classify_clean_page_is_color(bgr_clean: np.ndarray) -> tuple[bool, float]:
    """3-vote ensemble classifier strictly on the inner 86% of the cleaned page
    so tiny desk/border slivers never misclassify a monochrome book page as color."""
    h, w = bgr_clean.shape[:2]
    # Crop outer 7% margin on each side before voting on page color
    my, mx = max(4, int(h * 0.07)), max(4, int(w * 0.07))
    inner = bgr_clean[my : h - my, mx : w - mx]
    ih, iw = inner.shape[:2]
    scale = min(1.0, 480.0 / float(max(ih, iw)))
    small = (
        cv2.resize(inner, (max(1, int(iw * scale)), max(1, int(ih * scale))), interpolation=cv2.INTER_AREA)
        if scale < 1.0
        else inner
    )

    # Vote 1: HSV vivid pixel fraction (excluding near-white & near-black)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    s = hsv[:, :, 1].astype(np.float32) / 255.0
    v = hsv[:, :, 2].astype(np.float32) / 255.0
    vivid = (s > 0.28) & (v > 0.18) & (v < 0.94)
    vivid_frac = float(np.mean(vivid))
    v1 = vivid_frac >= 0.012

    # Vote 2: LAB chroma p99
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    chroma = np.hypot(lab[:, :, 1] - 128.0, lab[:, :, 2] - 128.0)
    c_p99 = float(np.percentile(chroma, 99.0))
    v2 = c_p99 >= 22.0

    # Vote 3: RGB channel difference on non-white pixels
    non_white = np.min(small, axis=2) < 230
    if int(np.sum(non_white)) >= 80:
        px = small[non_white].astype(np.float32)
        spread = np.max(px, axis=1) - np.min(px, axis=1)
        v3 = float(np.percentile(spread, 96)) >= 38.0
    else:
        v3 = False

    votes = int(v1) + int(v2) + int(v3)
    return votes >= 2, round(votes / 3.0, 3)


def render_scansnap_page(
    bgr: np.ndarray,
    *,
    mode: str = "auto",
    white_clip: float = 240.0,
    black_clip: float = 20.0,
    ink_gamma: float = 1.18,
    mask: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, bool, float]:
    """Render a dewarped BGR page into ScanSnap auto-color/gray/bw output.

    Returns (rendered_image, is_color, color_score).
    """
    if bgr.ndim == 2:
        bgr = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)

    h, w = bgr.shape[:2]
    l_lut = _build_l_lut(white_clip, black_clip, ink_gamma)
    bg_small_u8, a_bias, b_bias, clean_small_bgr, ink_p15 = _estimate_surface_and_preview(bgr, l_lut=l_lut)

    # Gentle adaptive ink-point deepening for pale/under-exposed pages without bloating thick strokes
    if ink_p15 > 45.0:
        eff_black = float(np.clip((ink_p15 - 18.0) * 0.65, black_clip, 56.0))
        eff_gamma = float(np.clip(ink_gamma + max(0.0, (ink_p15 - 70.0) / 160.0) * 0.22, 1.05, 1.38))
        l_lut = _build_l_lut(white_clip, eff_black, eff_gamma)

    if mask is not None and mask.shape[:2] == (h, w):
        sh, sw = clean_small_bgr.shape[:2]
        mask_small = cv2.resize(mask, (sw, sh), interpolation=cv2.INTER_NEAREST)
        clean_small_bgr[mask_small == 0] = (255, 255, 255)

    eff_mode = mode.lower().strip()
    if eff_mode == "bw":
        is_color, score = False, 0.0
    else:
        is_color, score = classify_clean_page_is_color(clean_small_bgr)

    if eff_mode in ("bw", "gray") or (eff_mode == "auto" and not is_color):
        # Fast monochrome path: skip chroma LUTs & LAB2BGR completely via composed L->Gray LUT
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        l_ch = cv2.extractChannel(lab, 0)
        bg_full_u8 = cv2.resize(bg_small_u8, (w, h), interpolation=cv2.INTER_LINEAR)
        l_norm_u8 = cv2.divide(l_ch, bg_full_u8, scale=255.0)
        # Subtle halo-free micro-unsharp mask keeps fine Mincho horizontal hairlines sharp
        blur = cv2.GaussianBlur(l_norm_u8, (0, 0), sigmaX=0.9)
        l_sharp = cv2.addWeighted(l_norm_u8, 1.22, blur, -0.22, 0)
        gray = cv2.LUT(l_sharp, _LAB_L_TO_GRAY_LUT[l_lut])
        if mask is not None and mask.shape[:2] == (h, w):
            gray[mask == 0] = 255
        if eff_mode == "bw":
            return _binarize_wolf(gray), False, 0.0
        return gray, False, score

    clean_bgr = _apply_color_flatten_fast(bgr, bg_small_u8, a_bias, b_bias, l_lut)
    if mask is not None and mask.shape[:2] == (h, w):
        clean_bgr[mask == 0] = (255, 255, 255)
    return clean_bgr, True, score


if _HAS_AGLAIA:
    @dataclass
    class ScanSnapToneOption(AbstractProcessorOption):
        mode: str = "auto"              # auto | color | gray | bw
        white_clip: float = 232.0
        black_clip: float = 28.0
        ink_gamma: float = 1.18
        forward_window_mm: float = 5.0
        forward_k_wolf: float = 0.25


    class ScanSnapToneProcessor(AbstractImageProcessor):
        """Aglaia PIXEL_VALUE plugin: binary forward pass for geometry + ScanSnap 8-bit/color Smart Replay."""

        name: str = "ScanSnapToneProcessor"
        REGISTRY_NAME: ClassVar[str] = "ScanSnapToneProcessor"
        OPTION_CLASS: ClassVar[type] = ScanSnapToneOption
        SUMMARY: ClassVar[str] = "ScanSnap-grade white-paper flattening + smooth 8-bit ink + auto color/gray replay"
        REPLAY_TRAIT: ClassVar[ReplayTrait] = ReplayTrait.PIXEL_VALUE
        PROVIDES_META: ClassVar[frozenset[str]] = frozenset({"is_color", "color_score", "tone_mode_used"})
        _ESSENTIAL_PARAMS: ClassVar[tuple] = ("mode", "white_clip", "black_clip", "ink_gamma")

        OPTIONS: ClassVar[dict[str, Any]] = {
            "mode": option_enum("auto", ["auto", "color", "gray", "bw"], "Output color mode."),
            "white_clip": option_float(232.0, 180.0, 250.0, 1.0, "White-point floor for bleed-through removal."),
            "black_clip": option_float(28.0, 0.0, 90.0, 1.0, "Black-point clip for ink deepening."),
            "ink_gamma": option_float(1.18, 0.7, 2.0, 0.02, "Gamma curve for anti-aliased ink."),
            "forward_window_mm": option_float(5.0, 1.0, 20.0, 0.5, "Wolf window (mm) for forward binary pass."),
            "forward_k_wolf": option_float(0.25, 0.05, 0.8, 0.01, "Wolf k for forward binary pass."),
        }

        def process(self, buffer: ImageBuffer) -> ImageBuffer:
            img = buffer.buffer
            if img is None:
                return buffer

            # Check manual color/tone override from UI
            override_mode = manual_value(buffer, "tone_mode")
            eff_mode = str(override_mode) if override_mode else str(self.options.mode)
            if override_mode:
                stamp_manual(buffer, "tone_mode")

            # Forward pass ALWAYS outputs clean 1-bit binary so PageDewarper / TrapezoidalCorrection work cleanly
            gray = to_gray(img)
            win_px = (
                max(15, int(round(float(self.options.forward_window_mm) * float(buffer.dpi) / 25.4)))
                if buffer.dpi and buffer.dpi > 0
                else 45
            )
            bw = _binarize_wolf(gray, window_px=win_px, k_val=float(self.options.forward_k_wolf))

            buffer.meta["tone_mode_used"] = eff_mode
            buffer.meta["replay_kind"] = "scansnap_tone"
            buffer.meta["replay_params"] = {
                "mode": eff_mode,
                "white_clip": float(self.options.white_clip),
                "black_clip": float(self.options.black_clip),
                "ink_gamma": float(self.options.ink_gamma),
            }

            out_buf = ImageBuffer(
                buffer=bw,
                type=ImageType.BW,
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
        def apply_replay(
            cls, buf: np.ndarray, mask: np.ndarray, params: dict, ctx: Any
        ) -> tuple[np.ndarray, np.ndarray]:
            rendered, _, _ = render_scansnap_page(
                buf,
                mode=str((params or {}).get("mode", "auto")),
                white_clip=float((params or {}).get("white_clip", 232.0)),
                black_clip=float((params or {}).get("black_clip", 28.0)),
                ink_gamma=float((params or {}).get("ink_gamma", 1.18)),
                mask=mask,
            )
            return rendered, mask
