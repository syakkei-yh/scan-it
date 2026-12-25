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


def detect_spread_gutter_x(bgr: np.ndarray) -> tuple[float, float]:
    """Detect the central binding gutter X position in a 2-page spread.

    Returns (gutter_x_norm in [0.35, 0.65], confidence in [0, 1]).
    """
    gray = to_gray(bgr)
    h, w = gray.shape[:2]
    scale = min(1.0, 800.0 / float(max(h, w)))
    small = cv2.resize(gray, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    sh, sw = small.shape[:2]

    # Focus on the central band [38%..62%] horizontally and [10%..90%] vertically
    x0, x1 = int(sw * 0.38), int(sw * 0.62)
    y0, y1 = int(sh * 0.10), int(sh * 0.90)
    band = small[y0:y1, x0:x1].astype(np.float32)

    # Gutter is typically darker (shadow valley) AND has strong vertical gradient / low horizontal ink crossings
    col_mean = np.mean(band, axis=0)
    col_mean_smooth = cv2.GaussianBlur(col_mean.reshape(1, -1), (1, 15), 0).ravel()

    sobel_x = np.abs(cv2.Sobel(band, cv2.CV_32F, 1, 0, ksize=3))
    vert_edge = np.mean(sobel_x, axis=0)
    vert_edge_smooth = cv2.GaussianBlur(vert_edge.reshape(1, -1), (1, 11), 0).ravel()

    # Combine darkness score (inverted brightness) + vertical shadow edge + slight center prior
    dark_score = (np.max(col_mean_smooth) - col_mean_smooth) / (np.ptp(col_mean_smooth) + 1e-5)
    edge_score = vert_edge_smooth / (np.max(vert_edge_smooth) + 1e-5)
    center_prior = 1.0 - np.abs(np.linspace(-1.0, 1.0, len(col_mean_smooth))) * 0.25

    score = 0.65 * dark_score + 0.25 * edge_score + 0.10 * center_prior
    best_idx = int(np.argmax(score))
    gutter_x_norm = float(x0 + best_idx) / float(sw)

    # Confidence based on valley depth relative to surrounding page brightness
    valley_drop = float(np.percentile(col_mean_smooth, 85) - col_mean_smooth[best_idx])
    conf = float(np.clip(valley_drop / 35.0, 0.0, 1.0))
    return gutter_x_norm, conf


def split_spread_image(
    bgr: np.ndarray,
    *,
    binding_direction: str = "r2l",
    overlap_frac: float = 0.015,
) -> tuple[list[tuple[np.ndarray, str]], float]:
    """Split a 2-page spread into ordered single pages.

    binding_direction:
      - 'r2l': Japanese vertical right-bound book -> [Right Page, Left Page]
      - 'l2r': Horizontal left-bound book         -> [Left Page, Right Page]
    Each returned item is (page_bgr, binding_side) where binding_side is 'left' or 'right'.
    """
    h, w = bgr.shape[:2]
    gutter_norm, conf = detect_spread_gutter_x(bgr)
    gx = int(round(gutter_norm * w))
    pad = int(round(overlap_frac * w))

    left_page = bgr[:, 0 : min(w, gx + pad)].copy()
    right_page = bgr[:, max(0, gx - pad) : w].copy()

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
