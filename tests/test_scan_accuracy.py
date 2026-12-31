"""Regression tests for Scan It! accuracy improvements:
  1. Single-page side-gutter detection (facing-page bleed vs fore-edge shadow) & X/Y containment guard
  2. Pale-desk local LAB outer-edge detection & spread half-width / arch symmetry regularization
  3. Sparse chapter-opener physical aspect ratio preservation (crop_to_ink=False)
  4. Shadowed colored text / highlighter blowout protection in ScanSnap tone renderer
  5. Hybrid OCR 3-way fusion (comma normalization, mid-sentence '。'/'：'->'、', legal party symbols)

Runnable with:
    .venv/bin/python tests/test_scan_accuracy.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from engine.aglaia_plugins.scansnap_tone_renderer import render_scansnap_page
from engine.book_boundary_engine import (
    BoundaryDetectionResult,
    _apply_text_containment_guard,
    _detect_single_page_side_gutter,
    _estimate_paper_lab,
    _solve_outer_side_line,
    _solve_outer_side_line_guided,
    _track_arch_curve_viterbi,
    dewarp_single_page_from_boundary,
)
from engine.finger_remover import remove_border_fingers
from engine.hybrid_ocr import _fuse_line_3way, _postprocess_fused_text
from engine.uvdoc_dewarper import clean_scansnap_borders_fast


def test_side_gutter_detects_facing_bleed_and_ignores_outer_shadow() -> None:
    # Synthetic portrait single page with a tilted/subtle right-edge facing page (x > 0.84)
    # and a dark left fore-edge shadow (x < 0.08) with NO facing text on left.
    h, w = 800, 600
    img = np.full((h, w, 3), (242, 240, 236), dtype=np.uint8)
    img[:, :42] = (145, 140, 136)  # left fore-edge shadow (no text)
    # Subtle spine dip around x=0.82
    xs = np.arange(w, dtype=np.float32) / w
    dip = 22.0 * np.exp(-0.5 * ((xs - 0.82) / 0.018) ** 2)
    img = np.clip(img.astype(np.float32) - dip[None, :, None], 0, 255).astype(np.uint8)

    main_boxes = [(0.14, 0.10 + i * 0.055, 0.76, 0.13 + i * 0.055) for i in range(14)]
    bleed_boxes = [(0.86, 0.16 + i * 0.06, 1.00, 0.19 + i * 0.06) for i in range(9)]
    all_boxes = main_boxes + bleed_boxes

    paper_lab = _estimate_paper_lab(img, all_boxes)
    side, line, filtered = _detect_single_page_side_gutter(img, all_boxes, paper_lab)
    assert side == "right", f"expected right side gutter, got {side} ({line})"
    assert line is not None and 0.78 <= 0.5 * (line[0] + line[1]) <= 0.86
    assert len(filtered) == len(main_boxes), f"expected {len(main_boxes)} main boxes, got {len(filtered)}"
    print("[PASS] test_side_gutter_detects_facing_bleed_and_ignores_outer_shadow")


def test_side_gutter_ocr_gap_fallback_on_bright_facing_page() -> None:
    # No optical valley at all — pure OCR cluster separation reaching right edge
    img = np.full((800, 600, 3), (242, 240, 236), dtype=np.uint8)
    main_boxes = [(0.12, 0.08 + i * 0.05, 0.74, 0.11 + i * 0.05) for i in range(16)]
    bleed_boxes = [(0.85, 0.25 + i * 0.05, 1.00, 0.28 + i * 0.05) for i in range(10)]
    all_boxes = main_boxes + bleed_boxes
    paper_lab = _estimate_paper_lab(img, all_boxes)
    side, line, filtered = _detect_single_page_side_gutter(img, all_boxes, paper_lab)
    assert side == "right", f"expected OCR-gap right side gutter, got {side}"
    assert len(filtered) == len(main_boxes)
    print("[PASS] test_side_gutter_ocr_gap_fallback_on_bright_facing_page")


def test_containment_guard_protects_non_spine_x_and_y() -> None:
    pts = [[0.10, 0.08], [0.50, 0.07], [0.85, 0.08], [0.10, 0.92], [0.50, 0.93], [0.85, 0.92]]
    boxes = [
        (0.08, 0.40, 0.45, 0.44),   # slightly outside left non-spine edge
        (0.45, 0.94, 0.55, 0.96),   # bottom page number outside bottom edge
    ]
    guarded = _apply_text_containment_guard(pts, boxes, pad_y=0.012, pad_x=0.008, binding_side="right")
    assert guarded[0][0] <= 0.073 and guarded[3][0] <= 0.073, f"left X not expanded: {guarded}"
    assert guarded[3][1] >= 0.96 and guarded[4][1] >= 0.972, f"bottom Y not expanded: {guarded}"
    assert guarded[2][0] == 0.85 and guarded[5][0] == 0.85, "spine side X must stay locked"
    print("[PASS] test_containment_guard_protects_non_spine_x_and_y")


def test_outer_side_line_detects_pale_desk_edge() -> None:
    # Pale warm desk (L~190) next to slightly brighter white book paper (L~225)
    h, w = 600, 800
    img = np.full((h, w, 3), (182, 188, 198), dtype=np.uint8)
    img[:, 64:736] = (232, 232, 230)
    # Slight interior shadow on left page so global lp drops closer to desk L
    img[:, 180:360] = (192, 192, 190)
    finger = np.zeros((h, w), dtype=np.uint8)
    prot = [(0.14, 0.20, 0.42, 0.24), (0.14, 0.50, 0.42, 0.54), (0.14, 0.80, 0.42, 0.84)]
    paper_lab = _estimate_paper_lab(img, prot, x_range=(0.15, 0.45))
    x_top, x_bot, conf = _solve_outer_side_line(img, "left", paper_lab, finger, prot, (0.0, 0.35))
    x_mid = 0.5 * (x_top + x_bot)
    assert 0.05 <= x_mid <= 0.11, f"expected left edge near 0.08 on pale desk, got {x_mid:.3f} (conf={conf:.2f})"
    print(f"[PASS] test_outer_side_line_detects_pale_desk_edge (x_mid={x_mid:.3f}, conf={conf:.2f})")


def test_clean_borders_preserves_sparse_page_aspect_ratio() -> None:
    # Sparse chapter-opener page (only a small title in the middle)
    page = np.full((1200, 720), 255, dtype=np.uint8)
    page[560:610, 260:460] = 20
    # Add tiny dark desk wedge in top-left corner
    page[:12, :12] = 25
    cleaned = clean_scansnap_borders_fast(page, writing_mode="horizontal", binding_side="left", crop_to_ink=False)
    assert cleaned.shape == page.shape, f"expected size-preserving clean, got {cleaned.shape} vs {page.shape}"
    assert int(cleaned[4, 4]) == 255, "tiny top-left desk wedge should be cleared"
    assert int(cleaned[580, 320]) == 20, "center title ink must stay untouched"
    print("[PASS] test_clean_borders_preserves_sparse_page_aspect_ratio")


def test_colored_ink_preserved_under_deep_shadow() -> None:
    # White paper with a deep spine shadow on the left containing bright red & blue text bars
    h, w = 800, 600
    img = np.full((h, w, 3), (240, 240, 238), dtype=np.uint8)
    xs = np.linspace(0.0, 1.0, w, dtype=np.float32)
    shade = 0.45 + 0.55 * np.clip(xs / 0.35, 0.0, 1.0)
    img = np.clip(img.astype(np.float32) * shade[None, :, None], 0, 255).astype(np.uint8)
    # Paint red and blue vocabulary-book highlight strokes INSIDE the left shadow
    cv2.rectangle(img, (40, 200), (160, 230), (35, 35, 195), thickness=-1)    # BGR red in shadow
    cv2.rectangle(img, (40, 300), (160, 330), (185, 75, 25), thickness=-1)    # BGR blue in shadow
    # Also paint a neutral black heading + some body lines so page is realistic
    for row in range(6):
        cv2.rectangle(img, (220, 140 + row * 80), (540, 158 + row * 80), (25, 25, 25), thickness=-1)

    rendered, is_color, _ = render_scansnap_page(img, mode="auto")
    assert is_color is True, "page with red/blue strokes in shadow must be detected as color"
    red_roi = rendered[205:225, 60:140]
    blue_roi = rendered[305:325, 60:140]
    red_spread = float(np.median(red_roi[:, :, 2].astype(np.float32) - red_roi[:, :, 0].astype(np.float32)))
    blue_spread = float(np.median(blue_roi[:, :, 0].astype(np.float32) - blue_roi[:, :, 2].astype(np.float32)))
    assert red_spread >= 45.0, f"red ink in shadow blew out! R-B={red_spread:.1f}"
    assert blue_spread >= 45.0, f"blue ink in shadow blew out! B-R={blue_spread:.1f}"
    # Clean open paper away from shadow should still be pure white #FFFFFF
    assert float(np.mean(np.min(rendered[50:120, 420:540], axis=2) >= 252)) > 0.98
    print(f"[PASS] test_colored_ink_preserved_under_deep_shadow (R-B={red_spread:.1f}, B-R={blue_spread:.1f})")


def test_hybrid_ocr_fusion_improvements() -> None:
    # 1. Comma normalization separates '。読' vs ',譲' so kanji fix triggers cleanly
    s1 = "場合であっても。読渡会社の責任"
    p1 = "場合であっても,譲渡会社の責任"
    probs1 = [0.99] * len(p1)
    probs1[p1.index(",")] = 0.85
    probs1[p1.index("譲")] = 0.98
    f1, _ = _fuse_line_3way(s1, s1, 0.92, p1, probs1)
    assert "譲渡会社" in f1, f"expected '譲渡会社', got {f1!r}"
    assert "であっても、譲渡" in f1, f"expected mid-sentence comma fix, got {f1!r}"

    # 2. Vision DocReq vs TextReq self-disagreement drops PARSeq threshold to 0.65
    f2, _ = _fuse_line_3way(
        "模討することが求められる。",
        "夜討することが求められる。",
        0.50,
        "検討することが求められる。",
        [0.72] + [0.99] * 12,
    )
    assert f2.startswith("検討"), f"expected '検討', got {f2!r}"

    # 3. Legal party labels (アロ->アC, 株主日->株主B, ✕社->X社)
    f3, _ = _fuse_line_3way("アロは✕社の取締役である。", "アロは✕社の取締役である。", 0.50, "アCはX社の取締役である。", [0.99, 0.72, 0.99, 0.80] + [0.99] * 8)
    assert f3.startswith("アCはX社"), f"expected 'アCはX社', got {f3!r}"
    f4, _ = _fuse_line_3way("株主日に生じた損害", "株主日に生じた損害", 0.50, "株主Bに生じた損害", [0.99, 0.99, 0.75] + [0.99] * 6)
    assert "株主B" in f4, f"expected '株主B', got {f4!r}"

    # 4. Safe postprocess turns ✕社 -> X社 without touching math 2×3 or ○×
    assert _postprocess_fused_text("✕社と×銀行の2×3及び○×問題") == "X社とX銀行の2×3及び○×問題"
    # 5. General CJK/ASCII guard still blocks spurious corruptions like 心証 -> 6証
    f5, _ = _fuse_line_3way("自由心証主義", "自由心証主義", 0.95, "自由6証主義", [0.99, 0.99, 0.99, 0.99, 0.99, 0.99])
    assert f5 == "自由心証主義", f"CJK/ASCII guard failed: {f5!r}"
    print("[PASS] test_hybrid_ocr_fusion_improvements")


def test_shadowed_bottom_arch_does_not_collapse() -> None:
    # Sparse page (text only in top quarter) with a realistic cast shadow covering y >= 0.68..0.92
    # above a pitch-black desk mat at y >= 0.92. Bottom arch must stay near y=0.92, NOT collapse to 0.68!
    h, w = 600, 800
    img = np.full((h, w, 3), (20, 20, 20), dtype=np.uint8)  # dark desk
    img[int(h * 0.08) : int(h * 0.92), int(w * 0.10) : int(w * 0.90)] = (232, 232, 230)
    # Soft cast shadow (L ~ 72, well above black desk ~20) over lower 24% of page
    img[int(h * 0.68) : int(h * 0.92), int(w * 0.10) : int(w * 0.90)] = (74, 74, 74)
    finger = np.zeros((h, w), dtype=np.uint8)
    prot = [(0.16, 0.12, 0.45, 0.16), (0.16, 0.18, 0.42, 0.22)]
    paper_lab = (220.0, 0.0, 0.0, 10.0)
    prior_bot = np.full(36, 0.92, dtype=np.float64)
    _, by, _ = _track_arch_curve_viterbi(
        img, "bottom", (0.10, 0.10), (0.90, 0.90), paper_lab, finger, prot,
        n_cols=36, prior_y_curve=prior_bot,
    )
    med_by = float(np.median(by))
    assert med_by >= 0.87, f"bottom arch collapsed onto shadow: med_by={med_by:.3f}"
    print(f"[PASS] test_shadowed_bottom_arch_does_not_collapse (med_by={med_by:.3f})")


def test_guided_outer_edge_rejects_fore_edge_stack() -> None:
    # Active white page [0.12..0.44] + vertical striped fore-edge stack [0.06..0.12] + black desk [0..0.06]
    h, w = 600, 800
    img = np.full((h, w, 3), (18, 18, 18), dtype=np.uint8)
    # Left fore-edge stack with crisp vertical alternating paper-thickness stripes
    for x in range(int(w * 0.06), int(w * 0.12)):
        v = 195 if (x % 4 < 2) else 125
        img[int(h * 0.08) : int(h * 0.92), x] = (v, v, v)
    # Active top sheet with crisp dark seam at x=0.12
    img[int(h * 0.08) : int(h * 0.92), int(w * 0.12) : int(w * 0.50)] = (238, 238, 236)
    img[int(h * 0.08) : int(h * 0.92), int(w * 0.12) - 1 : int(w * 0.12) + 1] = (90, 90, 90)
    finger = np.zeros((h, w), dtype=np.uint8)
    prot = [(0.16, 0.15 + i * 0.12, 0.44, 0.19 + i * 0.12) for i in range(6)]
    paper_lab = _estimate_paper_lab(img, prot, x_range=(0.14, 0.46))
    xl_t, xl_b, conf = _solve_outer_side_line_guided(
        img, "left", paper_lab, finger, prot, (0.0, 0.35),
        uv_outer_line=(0.06, 0.06), gutter_line=(0.50, 0.50),
    )
    x_mid = 0.5 * (xl_t + xl_b)
    assert 0.095 <= x_mid <= 0.145, f"expected active top-sheet edge near 0.12, got {x_mid:.3f} (conf={conf:.2f})"
    print(f"[PASS] test_guided_outer_edge_rejects_fore_edge_stack (x_mid={x_mid:.3f}, conf={conf:.2f})")


def test_consistent_x_3d_dewarp_horizontal_straightness() -> None:
    # Build a synthetic flat page with ruled lines & text bars, warp it with a realistic curved spine arch
    h, w = 800, 600
    flat = np.full((h, w, 3), (242, 242, 240), dtype=np.uint8)
    for y in range(110, 700, 48):
        cv2.line(flat, (60, y), (520, y), (40, 40, 40), 2)
        for x0 in range(60, 490, 44):
            cv2.rectangle(flat, (x0, y - 16), (x0 + 28, y - 5), (30, 30, 30), -1)
    # Apply asymmetric forward curvature warp: arch bends down toward right spine (x=540)
    ys_d, xs_d = np.mgrid[0:h, 0:w].astype(np.float32)
    u = np.clip((xs_d - 60.0) / 480.0, 0.0, 1.0)
    dy = 26.0 * (u ** 2) * (1.0 - 0.5 * (ys_d / h))
    src_y = ys_d - dy
    warped = cv2.remap(flat, xs_d, src_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(20, 20, 20))
    # Boundaries matching the warped page outer corners + peak
    six_norm = [
        [60.0 / w, 60.0 / h],
        [300.0 / w, 68.0 / h],
        [540.0 / w, 86.0 / h],
        [60.0 / w, 740.0 / h],
        [300.0 / w, 744.0 / h],
        [540.0 / w, 753.0 / h],
    ]
    b = BoundaryDetectionResult(layout="single", six_points_norm=six_norm, binding_side="right")
    out, _, _ = dewarp_single_page_from_boundary(warped, b, writing_mode="horizontal")
    from engine.uvdoc_dewarper import _extract_horizontal_text_lines
    sm = cv2.resize(out, (480, int(round(480 * out.shape[0] / out.shape[1]))), interpolation=cv2.INTER_AREA)
    lines = _extract_horizontal_text_lines(sm, min_span_frac=0.35, border_mask_x=0.03)
    assert len(lines) >= 4, f"expected >=4 detected ruled/text lines, got {len(lines)}"
    curves = [float(np.percentile(np.abs(ys - np.polyval(np.polyfit(xs, ys, 1), xs)), 95)) * 1000.0 for xs, ys in lines]
    tilts = [abs(float(np.polyfit(xs, ys, 1)[0])) * 1000.0 for xs, ys in lines]
    med_c, med_t = float(np.median(curves)), float(np.median(tilts))
    assert med_c < 3.0 and med_t < 5.0, f"dewarp residual too high: curve={med_c:.2f}px tilt={med_t:.2f}px"
    print(f"[PASS] test_consistent_x_3d_dewarp_horizontal_straightness (curve={med_c:.2f}px, tilt={med_t:.2f}px)")


def test_finger_remover_rejects_muted_pink_tabs_and_pale_flaps() -> None:
    # White page with a muted pink/coral protruding index tab on left border + pale grey flap on bottom-right
    h, w = 800, 600
    page = np.full((h, w, 3), (236, 235, 232), dtype=np.uint8)
    # Body text lines
    for y in range(120, 680, 40):
        cv2.rectangle(page, (90, y), (500, y + 12), (35, 35, 35), -1)
    # Muted pink/coral index tab touching left border (BGR: high R, lower G/B -> a_rel > 10, b_rel small)
    cv2.rectangle(page, (0, 140), (36, 240), (150, 145, 205), -1)
    # Pale pinkish-grey cover flap edge touching bottom-right border
    cv2.rectangle(page, (500, 660), (600, 800), (208, 210, 224), -1)
    res = remove_border_fingers(page, binding_side="right")
    assert res.finger_detected is False, f"false positive finger on pink tab/pale flap: {res}"
    print("[PASS] test_finger_remover_rejects_muted_pink_tabs_and_pale_flaps")


def test_wood_desk_does_not_flood_sheet_or_finger_mask() -> None:
    from engine.book_boundary_engine import (
        _augment_boxes_with_connected_ink,
        _build_connected_paper_sheet_mask,
        _build_small_work_cache,
        _detect_finger_mask_small,
        _estimate_paper_lab,
    )

    h, w = 480, 640
    # Warm tan wood desk (L~130, a~+7, b~+27 -> BGR ~(78, 118, 152)) with dark wood-grain streaks near y=0.01 & y=0.99
    img = np.full((h, w, 3), (78, 118, 152), dtype=np.uint8)
    cv2.line(img, (40, 5), (600, 6), (48, 82, 110), 2)
    cv2.line(img, (40, h - 6), (600, h - 5), (48, 82, 110), 2)
    # White book spread interior [x=0.10..0.90, y=0.10..0.90]
    cv2.rectangle(img, (int(w * 0.10), int(h * 0.10)), (int(w * 0.90), int(h * 0.90)), (232, 232, 230), -1)
    # Text lines inside right half
    ocr_boxes = []
    for y in range(int(h * 0.18), int(h * 0.84), 24):
        cv2.rectangle(img, (int(w * 0.55), y), (int(w * 0.85), y + 6), (30, 30, 30), -1)
        ocr_boxes.append((0.55, y / h, 0.85, (y + 6) / h))

    cache = _build_small_work_cache(img)
    pl = _estimate_paper_lab(img, ocr_boxes, x_range=(0.55, 0.85), cache=cache)
    sheet = _build_connected_paper_sheet_mask(img, pl, seed_x_range=(0.55, 0.85), cache=cache)
    top_cov = float(np.mean(sheet[: int(h * 0.05), int(w * 0.50) :] > 0))
    bot_cov = float(np.mean(sheet[int(h * 0.95) :, int(w * 0.50) :] > 0))
    assert top_cov < 0.05 and bot_cov < 0.05, f"Wood desk leaked into sheet_mask: top={top_cov:.2f}, bot={bot_cov:.2f}"

    fin = _detect_finger_mask_small(img, (pl[0], pl[1], pl[2]))
    fin_top = float(np.mean(fin[: int(h * 0.05), :] > 0))
    fin_bot = float(np.mean(fin[int(h * 0.95) :, :] > 0))
    assert fin_top < 0.05 and fin_bot < 0.05, f"Wood desk leaked into finger_mask: top={fin_top:.2f}, bot={fin_bot:.2f}"

    uv6 = [[0.50, 0.10], [0.70, 0.09], [0.90, 0.10], [0.50, 0.90], [0.70, 0.91], [0.90, 0.90]]
    prot = _augment_boxes_with_connected_ink(img, ocr_boxes, sheet, x_bounds=(0.50, 1.0), uv_six_norm=uv6, paper_lab=pl, cache=cache)
    off_sheet = [b for b in prot if b[1] < 0.05 or b[3] > 0.95]
    assert not off_sheet, f"Off-sheet wood-grain boxes leaked into protected ink: {off_sheet}"
    print("[PASS] test_wood_desk_does_not_flood_sheet_or_finger_mask")


def main() -> None:
    test_side_gutter_detects_facing_bleed_and_ignores_outer_shadow()
    test_side_gutter_ocr_gap_fallback_on_bright_facing_page()
    test_containment_guard_protects_non_spine_x_and_y()
    test_outer_side_line_detects_pale_desk_edge()
    test_clean_borders_preserves_sparse_page_aspect_ratio()
    test_colored_ink_preserved_under_deep_shadow()
    test_hybrid_ocr_fusion_improvements()
    test_shadowed_bottom_arch_does_not_collapse()
    test_guided_outer_edge_rejects_fore_edge_stack()
    test_consistent_x_3d_dewarp_horizontal_straightness()
    test_finger_remover_rejects_muted_pink_tabs_and_pale_flaps()
    test_wood_desk_does_not_flood_sheet_or_finger_mask()
    print("ALL SCAN ACCURACY REGRESSION TESTS PASSED!")


if __name__ == "__main__":
    main()
