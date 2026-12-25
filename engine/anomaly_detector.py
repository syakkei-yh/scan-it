"""Automatic anomaly scoring to flag only the ~3-8% pages that need human review."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class AnomalyReport:
    needs_review: bool
    reasons: list[str]
    severity: float  # 0.0 (clean) .. 1.0 (critical)


def evaluate_page_anomaly(
    *,
    fallback_used: bool,
    finger_detected: bool,
    curvature_score: float,
    sharpness_score: float,
    book_median_sharpness: Optional[float] = None,
    ocr_confidence: Optional[float] = None,
    ocr_char_count: Optional[int] = None,
    ink_density: Optional[float] = None,
    book_median_ink: Optional[float] = None,
    edge_residue_ratio: Optional[float] = None,
) -> AnomalyReport:
    reasons: list[str] = []
    severity = 0.0

    if fallback_used:
        reasons.append("文字少・図版ページ（紙端カーブ補間）")
        severity = max(severity, 0.55)

    if finger_detected:
        reasons.append("指・クリップ混入疑い（自動マスク済）")
        severity = max(severity, 0.65)

    if curvature_score > 0.14:
        reasons.append(f"強い湾曲・歪み ({curvature_score:.2f})")
        severity = max(severity, 0.70)

    sharp_thresh = 42.0
    if book_median_sharpness is not None and book_median_sharpness > 80.0:
        sharp_thresh = max(42.0, book_median_sharpness * 0.42)
    if sharpness_score < sharp_thresh:
        reasons.append("ピンボケ疑い（撮り直し推奨）")
        severity = max(severity, 0.85)

    if ink_density is not None:
        is_near_blank = ink_density < 0.008 or (
            book_median_ink is not None
            and book_median_ink >= 0.015
            and ink_density < 0.20 * book_median_ink
        )
        if is_near_blank:
            reasons.append(f"空白・文字極少ページ ({ink_density * 100:.2f}%)")
            severity = max(severity, 0.75)

    if edge_residue_ratio is not None and edge_residue_ratio > 0.28:
        reasons.append(f"紙端の黒影・枠残存 ({edge_residue_ratio * 100:.0f}%)")
        severity = max(severity, 0.65)

    if ocr_confidence is not None and (ocr_char_count or 0) >= 8 and ocr_confidence < 0.35:
        reasons.append(f"OCR低信頼度 ({ocr_confidence:.2f})")
        severity = max(severity, 0.75)

    return AnomalyReport(
        needs_review=bool(reasons),
        reasons=reasons,
        severity=round(severity, 2),
    )
