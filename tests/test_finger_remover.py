"""Verification tests for automatic border-connected finger removal (Stage B.5)."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from engine.finger_remover import remove_border_fingers
from engine.page_pipeline import PageProcessConfig, process_single_page

HIRAGINO_FONT = "/System/Library/Fonts/ヒラギノ角ゴシック W4.ttc"


def _draw_synthetic_thumb(
    bgr: np.ndarray,
    *,
    center: tuple[int, int],
    axes: tuple[int, int],
    angle_deg: float = 0.0,
    skin_bgr: tuple[int, int, int] = (145, 175, 222),
    nail_bgr: tuple[int, int, int] = (206, 212, 232),
    shadow_strength: float = 0.52,
    nail_offset: tuple[int, int] = (0, 0),
) -> tuple[np.ndarray, np.ndarray]:
    """Composite a realistic thumb (soft shadow + skin tone + glossy nail) onto a page."""
    h, w = bgr.shape[:2]
    out = bgr.copy().astype(np.float32)

    body_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(body_mask, center, axes, angle_deg, 0, 360, 255, thickness=-1)

    # Soft cast shadow offset slightly inward/downward
    shadow_shift = (int(round(axes[0] * 0.14)), int(round(axes[1] * 0.12)))
    shadow_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(
        shadow_mask,
        (center[0] - shadow_shift[0], center[1] + shadow_shift[1]),
        (int(axes[0] * 1.06), int(axes[1] * 1.06)),
        angle_deg,
        0,
        360,
        255,
        thickness=-1,
    )
    shadow_blur = cv2.GaussianBlur(shadow_mask.astype(np.float32) / 255.0, (0, 0), sigmaX=max(5.0, min(axes) * 0.18))
    shade = 1.0 - shadow_strength * shadow_blur[:, :, None]
    out *= shade

    # Slight skin shading gradient
    skin_layer = np.empty_like(out)
    skin_layer[:, :, 0] = skin_bgr[0]
    skin_layer[:, :, 1] = skin_bgr[1]
    skin_layer[:, :, 2] = skin_bgr[2]
    body_f = (body_mask > 0).astype(np.float32)[:, :, None]
    out = out * (1.0 - body_f) + skin_layer * body_f

    # Glossy pale fingernail sitting near the fingertip
    nail_mask = np.zeros((h, w), dtype=np.uint8)
    nail_axes = (max(8, int(axes[0] * 0.36)), max(8, int(axes[1] * 0.42)))
    cv2.ellipse(
        nail_mask,
        (center[0] + nail_offset[0], center[1] + nail_offset[1]),
        nail_axes,
        angle_deg,
        0,
        360,
        255,
        thickness=-1,
    )
    nail_f = (nail_mask > 0).astype(np.float32)[:, :, None]
    nail_layer = np.empty_like(out)
    nail_layer[:, :, 0] = nail_bgr[0]
    nail_layer[:, :, 1] = nail_bgr[1]
    nail_layer[:, :, 2] = nail_bgr[2]
    out = out * (1.0 - nail_f) + nail_layer * nail_f

    total_gt = cv2.bitwise_or(body_mask, nail_mask)
    return np.clip(np.round(out), 0, 255).astype(np.uint8), total_gt


def _make_horizontal_text_page(w: int = 1200, h: int = 1700, bg: tuple[int, int, int] = (246, 244, 239)) -> np.ndarray:
    pil = Image.new("RGB", (w, h), bg)
    draw = ImageDraw.Draw(pil)
    font_title = ImageFont.truetype(HIRAGINO_FONT, max(24, int(w * 0.042)))
    font_body = ImageFont.truetype(HIRAGINO_FONT, max(18, int(w * 0.028)))
    draw.text((int(w * 0.09), int(h * 0.08)), "第2章 光学指消し処理の検証", fill=(20, 20, 20), font=font_title)
    lines = [
        "紙端を押さえた指先・爪・影を自動検出し、",
        "周囲の紙面トーンで自然に修復します。",
        "本文の文字や図版は保護されるため、",
        "可読性とOCR精度の両方を高く保てます。",
        "モノクロ本文ページに肌色の指が映り込んでも",
        "誤ってカラーページ判定されることはありません。",
    ]
    y = int(h * 0.16)
    step = int(h * 0.048)
    for ln in lines * 3:
        if y > int(h * 0.88):
            break
        draw.text((int(w * 0.09), y), ln, fill=(24, 24, 24), font=font_body)
        y += step
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def _make_yellowed_vertical_page(w: int = 1100, h: int = 1600) -> np.ndarray:
    pil = Image.new("RGB", (w, h), (238, 224, 194))
    draw = ImageDraw.Draw(pil)
    font_body = ImageFont.truetype(HIRAGINO_FONT, 38)
    cols = [
        "吾輩は猫である名前はまだ無い",
        "どこで生れたかとんと見当がつかぬ",
        "何でも薄暗いじめじめした所で",
        "ニャーニャー泣いていた事だけは",
        "記憶している吾輩はここで始めて",
        "人間というものを見たしかもあとで",
    ]
    x = int(w * 0.82)
    for col_text in cols:
        y = int(h * 0.12)
        for ch in col_text:
            draw.text((x, y), ch, fill=(26, 22, 18), font=font_body)
            y += 56
        x -= 98
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def test_1_horizontal_right_thumb() -> None:
    page = _make_horizontal_text_page()
    with_thumb, gt_mask = _draw_synthetic_thumb(
        page,
        center=(1160, 860),
        axes=(140, 82),
        angle_deg=4.0,
        nail_offset=(-68, 0),
    )
    res = remove_border_fingers(with_thumb)
    print(
        f"[TEST 1] detected={res.finger_detected}, count={res.finger_count}, "
        f"area={res.mask_area_ratio:.4f}, near_text={res.near_text}"
    )
    assert res.finger_detected is True, "Right-edge thumb should be detected"
    assert res.finger_count >= 1
    assert res.mask_area_ratio > 0.003

    # Full pipeline check (use neutral manual_6pt so exact coordinates align for pixel assertions)
    cfg = PageProcessConfig(writing_mode="horizontal", tone_mode="auto", remove_fingers=True)
    full_res = process_single_page(
        with_thumb,
        cfg,
        manual_overrides={"six_points_norm": [[0.0, 0.0], [0.5, 0.0], [1.0, 0.0], [0.0, 1.0], [0.5, 1.0], [1.0, 1.0]]},
    )
    print(f"[TEST 1 PIPELINE] is_color={full_res.is_color}, finger_removed={full_res.finger_removed}")
    assert full_res.finger_removed is True
    assert full_res.is_color is False, "Skin-colored thumb must not misclassify monochrome page as color"

    # Verify thumb region is pure white after ScanSnap rendering
    out = full_res.image
    oh, ow = out.shape[:2]
    gt_scaled = cv2.resize(gt_mask, (ow, oh), interpolation=cv2.INTER_NEAREST)
    # Match slight 2.5% margin inside fit_to_uniform_canvas
    thumb_region = out[int(oh * 0.48) : int(oh * 0.52), int(ow * 0.89) : int(ow * 0.965)]
    mean_val = float(np.mean(thumb_region))
    print(f"[TEST 1 THUMB REGION MEAN] {mean_val:.1f}")
    assert mean_val >= 248.0, f"Expected pure white cleaned thumb region, got {mean_val:.1f}"

    # Verify printed Japanese text on left/center is preserved cleanly
    text_region = out[int(oh * 0.16) : int(oh * 0.72), int(ow * 0.09) : int(ow * 0.65)]
    orig_text_dark = int(np.sum(cv2.cvtColor(page[int(1700 * 0.16) : int(1700 * 0.72), int(1200 * 0.09) : int(1200 * 0.65)], cv2.COLOR_BGR2GRAY) < 120))
    out_gray = cv2.cvtColor(text_region, cv2.COLOR_BGR2GRAY) if text_region.ndim == 3 else text_region
    out_text_dark = int(np.sum(out_gray < 120))
    print(f"[TEST 1 INK PRESERVATION] orig={orig_text_dark}, out={out_text_dark}")
    assert out_text_dark >= orig_text_dark * 0.75, "Printed text ink must remain crisp"
    del gt_scaled


def test_2_yellowed_vertical_bottom_left_finger() -> None:
    page = _make_yellowed_vertical_page()
    with_finger, _ = _draw_synthetic_thumb(
        page,
        center=(110, 1560),
        axes=(88, 128),
        angle_deg=-18.0,
        skin_bgr=(132, 162, 214),
        nail_bgr=(196, 198, 222),
        nail_offset=(12, -58),
    )
    res = remove_border_fingers(with_finger)
    print(
        f"[TEST 2] detected={res.finger_detected}, count={res.finger_count}, "
        f"area={res.mask_area_ratio:.4f}, near_text={res.near_text}"
    )
    assert res.finger_detected is True, "Bottom-left finger on yellowed bunko page should be detected"
    assert res.finger_count >= 1

    # Compare bottom-left finger area: median luminance restored toward warm paper tone & skin redness removed
    before_lab = cv2.cvtColor(with_finger[1460:1590, 40:170], cv2.COLOR_BGR2LAB)
    after_lab = cv2.cvtColor(res.image[1460:1590, 40:170], cv2.COLOR_BGR2LAB)
    before_med_l = float(np.median(before_lab[:, :, 0]))
    after_med_l = float(np.median(after_lab[:, :, 0]))
    before_med_a = float(np.median(before_lab[:, :, 1]))
    after_med_a = float(np.median(after_lab[:, :, 1]))
    print(f"[TEST 2 MEDIAN LAB] L: {before_med_l:.1f} -> {after_med_l:.1f}, a: {before_med_a:.1f} -> {after_med_a:.1f}")
    assert after_med_l >= 205.0, f"Finger median L should restore toward paper tone, got {after_med_l:.1f}"
    assert after_med_a < before_med_a - 4.0, f"Finger skin redness (a*) should drop markedly: {before_med_a:.1f} -> {after_med_a:.1f}"

    # Verify full pipeline cleans the finger region without misclassifying as color
    neutral_6pt = [[0.0, 0.0], [0.5, 0.0], [1.0, 0.0], [0.0, 1.0], [0.5, 1.0], [1.0, 1.0]]
    full_res = process_single_page(
        with_finger,
        PageProcessConfig(writing_mode="vertical", tone_mode="auto", remove_fingers=True),
        manual_overrides={"six_points_norm": neutral_6pt},
    )
    assert full_res.finger_removed is True
    assert full_res.is_color is False
    oh, ow = full_res.image.shape[:2]
    g_out = cv2.cvtColor(full_res.image, cv2.COLOR_BGR2GRAY) if full_res.image.ndim == 3 else full_res.image
    corner_med = float(np.median(g_out[int(oh * 0.90) : int(oh * 0.96), int(ow * 0.06) : int(ow * 0.16)]))
    print(f"[TEST 2 PIPELINE] is_color={full_res.is_color}, corner_med={corner_med:.1f}")
    assert corner_med >= 245.0, f"Expected cleaned bottom-left corner in output, got {corner_med:.1f}"


def test_3_false_positive_protection() -> None:
    # 3a. Interior skin/orange illustration not touching any border
    page_a = _make_horizontal_text_page()
    cv2.ellipse(page_a, (600, 1220), (200, 150), 0, 0, 360, (125, 165, 225), thickness=-1)
    cv2.ellipse(page_a, (600, 1220), (90, 65), 0, 0, 360, (90, 130, 210), thickness=-1)
    res_a = remove_border_fingers(page_a)
    print(f"[TEST 3a INTERIOR ILLUST] detected={res_a.finger_detected}")
    assert res_a.finger_detected is False, "Interior skin-colored illustration must not be removed"

    # 3b. Full-width orange header banner containing black printed Japanese text
    page_b = _make_horizontal_text_page()
    cv2.rectangle(page_b, (0, 0), (1200, 150), (95, 148, 225), thickness=-1)
    pil_b = Image.fromarray(cv2.cvtColor(page_b, cv2.COLOR_BGR2RGB))
    draw_b = ImageDraw.Draw(pil_b)
    font_b = ImageFont.truetype(HIRAGINO_FONT, 52)
    draw_b.text((120, 44), "第1章 カラー見出し帯テスト", fill=(18, 18, 18), font=font_b)
    page_b = cv2.cvtColor(np.array(pil_b), cv2.COLOR_RGB2BGR)
    res_b = remove_border_fingers(page_b)
    print(f"[TEST 3b ORANGE BANNER] detected={res_b.finger_detected}")
    assert res_b.finger_detected is False, "Full-width orange header banner with text must not be removed"


def test_4_disable_toggles() -> None:
    page = _make_horizontal_text_page()
    with_thumb, _ = _draw_synthetic_thumb(page, center=(1160, 860), axes=(140, 82), nail_offset=(-68, 0))
    neutral_6pt = [[0.0, 0.0], [0.5, 0.0], [1.0, 0.0], [0.0, 1.0], [0.5, 1.0], [1.0, 1.0]]

    r_cfg_off = process_single_page(
        with_thumb,
        PageProcessConfig(writing_mode="horizontal", tone_mode="auto", remove_fingers=False),
        manual_overrides={"six_points_norm": neutral_6pt},
    )
    assert r_cfg_off.finger_removed is False
    assert r_cfg_off.replay_recipe.get("remove_fingers") is False

    r_ovr_off = process_single_page(
        with_thumb,
        PageProcessConfig(writing_mode="horizontal", tone_mode="auto", remove_fingers=True),
        manual_overrides={"six_points_norm": neutral_6pt, "remove_fingers": False},
    )
    assert r_ovr_off.finger_removed is False
    assert r_ovr_off.replay_recipe.get("remove_fingers") is False
    print("[TEST 4 DISABLE TOGGLES] PASS")


def test_5_performance_12mp() -> None:
    page_clean = _make_horizontal_text_page(w=3000, h=4000)
    page_finger, _ = _draw_synthetic_thumb(
        page_clean,
        center=(2910, 2000),
        axes=(320, 190),
        nail_offset=(-155, 0),
    )

    # Warm-up
    remove_border_fingers(page_clean)

    t0 = time.perf_counter()
    res_clean = remove_border_fingers(page_clean)
    dt_clean_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    res_finger = remove_border_fingers(page_finger)
    dt_finger_ms = (time.perf_counter() - t1) * 1000.0

    print(
        f"[TEST 5 12MP PERF] clean={dt_clean_ms:.1f} ms (det={res_clean.finger_detected}), "
        f"finger={dt_finger_ms:.1f} ms (det={res_finger.finger_detected})"
    )
    assert res_clean.finger_detected is False
    assert res_finger.finger_detected is True
    assert dt_clean_ms < 60.0, f"Clean 12MP page too slow: {dt_clean_ms:.1f} ms"
    assert dt_finger_ms < 250.0, f"Finger 12MP page too slow: {dt_finger_ms:.1f} ms"


def test_6_wood_desk_top_sliver_rejected() -> None:
    page = _make_horizontal_text_page(w=1200, h=1700)
    # Apply right-side spine shadow across lines 1-2 like Sorimachi p31
    xs = np.linspace(0.0, 1.0, 1200, dtype=np.float32)
    shade = 1.0 - 0.38 * np.clip((xs - 0.65) / 0.35, 0.0, 1.0)
    page = np.clip(np.round(page.astype(np.float32) * shade[None, :, None]), 0, 255).astype(np.uint8)

    # Dark wood-desk sliver (matches real p31 BGR ~ [33, 61, 89])
    page_dark = page.copy()
    cv2.rectangle(page_dark, (840, 0), (1188, 37), (33, 61, 89), thickness=-1)
    res_dark = remove_border_fingers(page_dark)
    print(f"[TEST 6a DARK WOOD TOP SLIVER] detected={res_dark.finger_detected}")
    assert res_dark.finger_detected is False, "Dark wood-desk sliver on top edge must be rejected"

    # Lighter warm wood top sliver (matches real p4/p39-T warm border gap)
    page_warm = page.copy()
    cv2.rectangle(page_warm, (900, 0), (1200, 31), (105, 145, 195), thickness=-1)
    res_warm = remove_border_fingers(page_warm)
    print(f"[TEST 6b WARM WOOD TOP SLIVER] detected={res_warm.finger_detected}")
    assert res_warm.finger_detected is False, "Warm wood-desk sliver on top edge must be rejected"


def test_7_spine_shadow_finger_no_text_erasure() -> None:
    page = _make_horizontal_text_page(w=1200, h=1700)
    xs = np.linspace(0.0, 1.0, 1200, dtype=np.float32)
    shade = 1.0 - 0.40 * np.clip((xs - 0.60) / 0.40, 0.0, 1.0)
    shadowed = np.clip(np.round(page.astype(np.float32) * shade[None, :, None]), 0, 255).astype(np.uint8)

    # Shadowed thumb matching real P.15 stats (L~71, S~99, a_rel~15, b_rel~3)
    with_thumb, _ = _draw_synthetic_thumb(
        shadowed,
        center=(1160, 860),
        axes=(140, 82),
        angle_deg=2.0,
        skin_bgr=(60, 72, 112),
        nail_bgr=(118, 120, 142),
        shadow_strength=0.45,
        nail_offset=(-68, 0),
    )

    neutral_6pt = [[0.0, 0.0], [0.5, 0.0], [1.0, 0.0], [0.0, 1.0], [0.5, 1.0], [1.0, 1.0]]
    res_off = process_single_page(
        with_thumb,
        PageProcessConfig(writing_mode="horizontal", tone_mode="auto", remove_fingers=False),
        manual_overrides={"six_points_norm": neutral_6pt},
    )
    res_on = process_single_page(
        with_thumb,
        PageProcessConfig(writing_mode="horizontal", tone_mode="auto", remove_fingers=True),
        manual_overrides={"six_points_norm": neutral_6pt},
    )
    print(f"[TEST 7] finger_removed={res_on.finger_removed}, area={res_on.finger_area_ratio:.4f}")
    assert res_on.finger_removed is True, "Real shadowed thumb in spine shadow must still be detected"

    out_on = res_on.image
    out_off = res_off.image
    oh, ow = out_on.shape[:2]
    g_on = cv2.cvtColor(out_on, cv2.COLOR_BGR2GRAY) if out_on.ndim == 3 else out_on
    g_off = cv2.cvtColor(out_off, cv2.COLOR_BGR2GRAY) if out_off.ndim == 3 else out_off

    # Thumb area cleaned to pure white
    thumb_mean = float(np.mean(g_on[int(oh * 0.48) : int(oh * 0.52), int(ow * 0.89) : int(ow * 0.965)]))
    print(f"[TEST 7 THUMB MEAN] {thumb_mean:.1f}")
    assert thumb_mean >= 245.0, f"Expected cleaned thumb region, got {thumb_mean:.1f}"

    # Adjacent text band above/below & inside spine shadow must keep >= 90% of rf=False ink
    ink_off = int(np.sum(g_off[int(oh * 0.14) : int(oh * 0.40), int(ow * 0.09) : int(ow * 0.80)] < 150))
    ink_on = int(np.sum(g_on[int(oh * 0.14) : int(oh * 0.40), int(ow * 0.09) : int(ow * 0.80)] < 150))
    print(f"[TEST 7 ADJACENT INK] off={ink_off}, on={ink_on}")
    assert ink_on >= ink_off * 0.90, f"Adjacent text ink lost under spine shadow: off={ink_off}, on={ink_on}"


def test_8_shadowed_right_thumb_vs_pink_tab() -> None:
    # 8a. Shadowed dark right thumb protruding ~8% inward with D-shape (bh/bw~1.7, wb_ab~(18,11))
    page = _make_horizontal_text_page(w=1200, h=1700)
    with_thumb, _ = _draw_synthetic_thumb(
        page,
        center=(1195, 860),
        axes=(96, 130),
        angle_deg=0.0,
        skin_bgr=(46, 56, 102),
        nail_bgr=(96, 98, 122),
        shadow_strength=0.35,
        nail_offset=(-42, 0),
    )
    res_t = remove_border_fingers(with_thumb, binding_side="left")
    print(f"[TEST 8a SHADOWED RIGHT THUMB] detected={res_t.finger_detected}, area={res_t.mask_area_ratio:.4f}")
    assert res_t.finger_detected is True, "Shadowed right thumb must NOT be rejected by Guard C"

    # 8b. Pink/coral printed vertical index tab on right border must still be protected
    page_tab = _make_horizontal_text_page(w=1200, h=1700)
    cv2.rectangle(page_tab, (1152, 420), (1200, 560), (165, 145, 215), -1)
    res_tab = remove_border_fingers(page_tab, binding_side="left")
    print(f"[TEST 8b PINK INDEX TAB] detected={res_tab.finger_detected}")
    assert res_tab.finger_detected is False, "Printed pink/coral index tab must remain protected"


def main() -> None:
    test_1_horizontal_right_thumb()
    test_2_yellowed_vertical_bottom_left_finger()
    test_3_false_positive_protection()
    test_4_disable_toggles()
    test_5_performance_12mp()
    test_6_wood_desk_top_sliver_rejected()
    test_7_spine_shadow_finger_no_text_erasure()
    test_8_shadowed_right_thumb_vs_pink_tab()
    print("\nALL FINGER REMOVER TESTS PASSED!")


if __name__ == "__main__":
    main()
