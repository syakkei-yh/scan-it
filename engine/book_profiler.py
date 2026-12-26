"""Fast book profiler: probes the first 3-5 photos (<1.5s) to estimate writing direction,
binding direction, single vs 2-page spread layout, and closest Japanese book trim size."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from .aglaia_plugins.physical_paper_detector import detect_spread_gutter_x
from .image_io import collect_and_sort_photos_with_skipped, estimate_normalized_focal_length, load_image_bgr
from .page_pipeline import BOOK_SIZE_PRESETS_MM


def _estimate_vertical_text_score(bgr: np.ndarray) -> float:
    """Return > 1.0 when vertical text columns dominate over horizontal rows."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    h, w = gray.shape[:2]
    scale = min(1.0, 640.0 / float(max(h, w)))
    small = cv2.resize(gray, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    # Inspect central 70% to avoid desk edges
    sh, sw = small.shape[:2]
    roi = small[int(sh * 0.15) : int(sh * 0.85), int(sw * 0.15) : int(sw * 0.85)]
    bh = cv2.morphologyEx(roi, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11)))
    _, ink = cv2.threshold(bh, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    var_x = float(np.var(np.mean(ink > 0, axis=0)))
    var_y = float(np.var(np.mean(ink > 0, axis=1)))
    return var_x / (var_y + 1e-6)


def _closest_trim_preset(aspect_w_over_h: float) -> str:
    """Map observed page aspect ratio (w/h) to a trim preset.

    A5 (0.705), B5 (0.708), A4 (0.707), and Bunko (0.709) share nearly identical aspect ratios.
    Default ~0.68..0.78 (standard ISO/JIS + 3:4 iPhone photos) to A5 (1748x2480 @ 300dpi)
    instead of tiny Bunko (1240x1748); users can still pick Bunko manually in the import UI.
    """
    if 0.68 <= aspect_w_over_h <= 0.78:
        return "a5"
    if 0.52 <= aspect_w_over_h < 0.61:
        return "shinsho"
    if 0.61 <= aspect_w_over_h < 0.68:
        return "shiroku"
    return "auto"


def probe_book_profile(paths: Sequence[Path], max_samples: int = 5) -> dict[str, Any]:
    """Inspect up to max_samples photos to pre-fill the Import Confirmation Card."""
    metas, skipped = collect_and_sort_photos_with_skipped(paths)
    if not metas:
        if skipped:
            raise ValueError(
                f"読み込める画像ファイルがありませんでした（破損・未ダウンロード等のファイル {len(skipped)} 件を除外）。"
            )
        raise ValueError("対応する画像ファイルが見つかりませんでした。")

    # Skip the very first photo if >= 3 photos (often a cover page) when estimating body layout
    sample_metas = metas[1 : 1 + max_samples] if len(metas) >= 3 else metas[:max_samples]

    spread_votes = 0
    vertical_scores: list[float] = []
    single_aspects: list[float] = []
    focal_lengths: list[float] = []

    for m in sample_metas:
        if m.focal_length_35mm:
            focal_lengths.append(estimate_normalized_focal_length(m.focal_length_35mm))
        try:
            bgr = load_image_bgr(m.path)
        except Exception:
            continue
        h, w = bgr.shape[:2]
        aspect = w / float(max(1, h))
        _, gutter_conf = detect_spread_gutter_x(bgr)
        is_spread = bool(aspect > 1.15 or (aspect > 1.02 and gutter_conf > 0.45))
        if is_spread:
            spread_votes += 1
            single_aspects.append(aspect * 0.5)
            # Measure text orientation on one half so gutter shadow doesn't bias var_x
            half = bgr[:, : w // 2]
            vertical_scores.append(_estimate_vertical_text_score(half))
        else:
            single_aspects.append(aspect)
            vertical_scores.append(_estimate_vertical_text_score(bgr))

    is_spread_book = spread_votes > (len(sample_metas) / 2.0)
    med_v_score = float(np.median(vertical_scores)) if vertical_scores else 0.8
    writing_mode = "vertical" if med_v_score > 1.22 else "horizontal"
    binding_direction = "r2l" if writing_mode == "vertical" else "l2r"
    med_aspect = float(np.median(single_aspects)) if single_aspects else 0.705
    trim_preset = _closest_trim_preset(med_aspect)
    focal_norm = float(np.median(focal_lengths)) if focal_lengths else 1.3

    return {
        "photo_count": len(metas),
        "estimated_pages": len(metas) * 2 if is_spread_book else len(metas),
        "layout": "spread" if is_spread_book else "single",
        "writing_mode": writing_mode,
        "binding_direction": binding_direction,
        "page_size_preset": trim_preset,
        "focal_length_norm": round(focal_norm, 3),
        "vertical_score": round(med_v_score, 3),
        "sorted_paths": [str(m.path) for m in metas],
        "skipped_count": len(skipped),
        "skipped_files": [p.name for p in skipped[:10]],
    }
