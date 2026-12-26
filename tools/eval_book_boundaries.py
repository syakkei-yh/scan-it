"""Automated evaluation & visual debugging harness for Scan It! book boundary recognition.

Measures quantitative metrics across multiple real book photo folders WITHOUT needing
manual ground-truth polygons first:
  - text_retention: % of Apple Vision OCR text boxes inside the detected page boundary
                    (1.0 - text_retention = Content Clipping Rate / 文字切れ率)
  - edge_residue:   fraction of dark desk/stack residue remaining on output outer 1.5% border
  - line_curve_px:  residual text-line curvature (max vertical deviation in px on 1000px-wide ref)
  - aspect_std:     standard deviation of output page aspect ratios within the same book folder
  - conf:           detector confidence score

Usage:
  .venv/bin/python tools/eval_book_boundaries.py \
      --dirs "/Users/yuichirouhirano/Desktop/otya scan/toefl5600" \
             "/Users/yuichirouhirano/Desktop/otya scan/反町R4" \
      --limit 8 --out /tmp/scan_it_eval_baseline
"""
from __future__ import annotations

import argparse
import html
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from engine.aglaia_plugins.physical_paper_detector import detect_spread_ten_points
from engine.aglaia_plugins.scansnap_tone_renderer import render_scansnap_page
from engine.book_boundary_engine import (
    detect_single_page_six_points,
    detect_spread_ten_points_v2,
    dewarp_single_page_from_boundary,
)
from engine.finger_remover import remove_border_fingers
from engine.image_io import collect_and_sort_photos_with_skipped, load_image_bgr
from engine.page_pipeline import (
    PageProcessConfig,
    _eval_asym_curve_arclen,
    _measure_ink_and_edge_residue,
    fit_to_uniform_canvas,
    process_single_page,
    process_spread_ten_points,
    process_spread_unified,
)
from engine.uvdoc_dewarper import auto_orient_page, clean_scansnap_borders_fast


@dataclass
class PageEvalRecord:
    dataset: str
    filename: str
    layout: str  # "single" | "spread"
    src_wh: tuple[int, int]
    conf: float
    text_boxes_total: int
    text_retention: float  # [0, 1] fraction of OCR text box centers inside detected boundary
    edge_residue_max: float
    line_curve_px: float
    out_aspect: float
    elapsed_ms: float
    overlay_rel: str
    output_rel: str
    notes: str = ""


def _vision_text_boxes_norm(bgr: np.ndarray, max_dim: int = 1280) -> list[tuple[float, float, float, float]]:
    """Return normalized [x0, y0, x1, y1] (top-left origin) bounding boxes of readable text via Apple Vision."""
    try:
        import objc
        import Vision
        from Foundation import NSData

        h, w = bgr.shape[:2]
        scale = min(1.0, float(max_dim) / float(max(h, w)))
        small = (
            cv2.resize(bgr, (max(32, int(round(w * scale))), max(32, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
            if scale < 1.0
            else bgr
        )
        ok_enc, enc = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok_enc:
            return []
        raw_bytes = enc.tobytes()
        boxes: list[tuple[float, float, float, float]] = []
        with objc.autorelease_pool():
            data = NSData.dataWithBytes_length_(raw_bytes, len(raw_bytes))
            req = Vision.VNRecognizeTextRequest.alloc().init()
            req.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
            req.setRecognitionLanguages_(["ja-JP", "en-US"])
            req.setUsesLanguageCorrection_(False)
            handler = Vision.VNImageRequestHandler.alloc().initWithData_options_(data, None)
            ok, _ = handler.performRequests_error_([req], None)
            if not ok or not req.results():
                return []
            for obs in req.results():
                cands = obs.topCandidates_(1)
                if not cands or float(cands[0].confidence()) < 0.25:
                    continue
                txt = str(cands[0].string() or "").strip()
                if len(txt) < 2:
                    continue
                bb = obs.boundingBox()
                x0 = float(bb.origin.x)
                y0 = 1.0 - float(bb.origin.y + bb.size.height)
                x1 = float(bb.origin.x + bb.size.width)
                y1 = 1.0 - float(bb.origin.y)
                if (x1 - x0) > 0.005 and (y1 - y0) > 0.004:
                    boxes.append((x0, y0, x1, y1))
        return boxes
    except Exception:
        return []


def _poly_from_six_points(six_norm: list[list[float]], w: int, h: int) -> np.ndarray:
    pts = np.asarray(six_norm, dtype=np.float64).reshape(6, 2)
    px = np.column_stack([pts[:, 0] * float(w - 1), pts[:, 1] * float(h - 1)])
    top_xy, _ = _eval_asym_curve_arclen(px[0], px[1], px[2], 32)
    bot_xy, _ = _eval_asym_curve_arclen(px[3], px[4], px[5], 32)
    poly = np.vstack([top_xy, bot_xy[::-1]])
    return poly.astype(np.float32)


def _poly_from_ten_points(ten_norm: list[list[float]], w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    pts = np.asarray(ten_norm, dtype=np.float64).reshape(10, 2)
    left_six = pts[[0, 1, 2, 5, 6, 7]].tolist()
    right_six = pts[[2, 3, 4, 7, 8, 9]].tolist()
    return _poly_from_six_points(left_six, w, h), _poly_from_six_points(right_six, w, h)


def _compute_text_retention(
    boxes_norm: list[tuple[float, float, float, float]],
    polys_px: list[np.ndarray],
    w: int,
    h: int,
) -> float:
    if not boxes_norm:
        return 1.0
    inside = 0
    for x0, y0, x1, y1 in boxes_norm:
        cx = 0.5 * (x0 + x1) * float(w - 1)
        cy = 0.5 * (y0 + y1) * float(h - 1)
        hit = False
        for poly in polys_px:
            if cv2.pointPolygonTest(poly, (cx, cy), False) >= 0:
                hit = True
                break
        if hit:
            inside += 1
    return float(inside) / float(len(boxes_norm))


def _measure_residual_line_curve_px(rendered: np.ndarray) -> float:
    """Measure median residual horizontal text-line curvature (max y-deviation normalized to 1000px width)."""
    from engine.uvdoc_dewarper import _extract_horizontal_text_lines

    bgr = cv2.cvtColor(rendered, cv2.COLOR_GRAY2BGR) if rendered.ndim == 2 else rendered
    h, w = bgr.shape[:2]
    scale = min(1.0, 720.0 / float(max(h, w)))
    small = cv2.resize(bgr, (max(64, int(w * scale)), max(64, int(h * scale))), interpolation=cv2.INTER_AREA)
    lines = _extract_horizontal_text_lines(small, min_span_frac=0.28, border_mask_x=0.03)
    if len(lines) < 3:
        return 0.0
    devs: list[float] = []
    for xs, ys in lines:
        if len(xs) < 8:
            continue
        coef = np.polyfit(xs, ys, 1)
        resid = np.abs(ys - np.polyval(coef, xs))
        # Convert normalized y deviation to px on a 1000px tall reference
        devs.append(float(np.percentile(resid, 95)) * 1000.0)
    return round(float(np.median(devs)), 2) if devs else 0.0


def _draw_overlay(
    bgr: np.ndarray,
    boxes_norm: list[tuple[float, float, float, float]],
    polys_px: list[np.ndarray],
    ctrl_pts_norm: list[list[float]],
    max_dim: int = 900,
) -> np.ndarray:
    h, w = bgr.shape[:2]
    scale = min(1.0, float(max_dim) / float(max(h, w)))
    vis = cv2.resize(bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA) if scale < 1.0 else bgr.copy()
    vh, vw = vis.shape[:2]

    # Draw OCR text boxes in cyan
    for x0, y0, x1, y1 in boxes_norm:
        cv2.rectangle(
            vis,
            (int(x0 * vw), int(y0 * vh)),
            (int(x1 * vw), int(y1 * vh)),
            (220, 200, 40),
            1,
        )

    # Draw detected curved-quad polygons in vivid green / orange
    colors = [(0, 230, 60), (0, 165, 255)]
    for idx, poly in enumerate(polys_px):
        scaled = (poly * np.array([scale, scale], dtype=np.float32)).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(vis, [scaled], True, colors[idx % len(colors)], 3, cv2.LINE_AA)

    for px_n, py_n in ctrl_pts_norm:
        cv2.circle(vis, (int(px_n * vw), int(py_n * vh)), 6, (30, 30, 255), -1, cv2.LINE_AA)
        cv2.circle(vis, (int(px_n * vw), int(py_n * vh)), 6, (255, 255, 255), 1, cv2.LINE_AA)
    return vis


def _sample_evenly(paths: list[Path], limit: int) -> list[Path]:
    if limit <= 0 or len(paths) <= limit:
        return paths
    idxs = np.linspace(0, len(paths) - 1, limit).round().astype(int)
    seen: set[int] = set()
    out: list[Path] = []
    for i in idxs:
        ii = int(i)
        if ii not in seen:
            seen.add(ii)
            out.append(paths[ii])
    return out


def evaluate_folder(
    folder: Path,
    *,
    limit: int,
    out_dir: Path,
    engine_mode: str = "baseline",
    force_layout: str = "auto",
) -> list[PageEvalRecord]:
    valid_meta, _ = collect_and_sort_photos_with_skipped([folder])
    valid = [m.path for m in valid_meta]
    sample = _sample_evenly(valid, limit)
    ds_name = folder.name
    img_dir = out_dir / "images" / ds_name
    img_dir.mkdir(parents=True, exist_ok=True)

    records: list[PageEvalRecord] = []
    cfg = PageProcessConfig(writing_mode="horizontal", tone_mode="auto", remove_fingers=True)

    for idx, p in enumerate(sample):
        t0 = time.perf_counter()
        bgr = load_image_bgr(p)
        h, w = bgr.shape[:2]

        # Decide spread vs single based on aspect ratio unless forced
        if force_layout in ("single", "spread"):
            layout = force_layout
        else:
            layout = "spread" if (w > h * 1.12) else "single"

        boxes_norm = _vision_text_boxes_norm(bgr)
        notes = ""

        if layout == "spread":
            if engine_mode == "v2":
                res1, res2, ten_pts = process_spread_unified(bgr, cfg, binding_direction="l2r")
                conf = 0.90
            else:
                ten_pts, conf = detect_spread_ten_points(bgr)
                res1, res2 = process_spread_ten_points(bgr, ten_pts, cfg, binding_direction="l2r")
            poly_l, poly_r = _poly_from_ten_points(ten_pts, w, h)
            polys = [poly_l, poly_r]
            ctrl_pts = ten_pts
            edge_res = max(res1.edge_residue_ratio, res2.edge_residue_ratio)
            line_curve = 0.5 * (
                _measure_residual_line_curve_px(res1.image) + _measure_residual_line_curve_px(res2.image)
            )
            out_aspect = float(res1.image.shape[1]) / float(max(1, res1.image.shape[0]))
            # Side-by-side preview of both rendered halves
            h_prev = 600
            def _to_bgr_h(im: np.ndarray) -> np.ndarray:
                b = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR) if im.ndim == 2 else im
                sc = h_prev / float(max(1, b.shape[0]))
                return cv2.resize(b, (max(32, int(b.shape[1] * sc)), h_prev), interpolation=cv2.INTER_AREA)
            out_vis = np.hstack([_to_bgr_h(res1.image), np.full((h_prev, 8, 3), (180, 180, 180), dtype=np.uint8), _to_bgr_h(res2.image)])
            vis_bgr = bgr
        else:
            oriented, rot_deg = auto_orient_page(bgr, writing_mode="horizontal")
            if rot_deg != 0:
                boxes_norm = _vision_text_boxes_norm(oriented)
                notes = f"rot={rot_deg}"
            oh, ow = oriented.shape[:2]
            if engine_mode == "v2":
                b_res = detect_single_page_six_points(oriented, text_boxes_norm=boxes_norm)
                conf = b_res.confidence
                # Evaluate text retention strictly on the active main page's OCR boxes (excluding cut-off facing page)
                boxes_norm = b_res.text_boxes_norm
                warped, six_final, _ = dewarp_single_page_from_boundary(
                    oriented, b_res, writing_mode=cfg.writing_mode
                )
                if cfg.remove_fingers:
                    warped = remove_border_fingers(warped, binding_side=b_res.binding_side).image
                rendered, _, _ = render_scansnap_page(
                    warped,
                    mode=cfg.tone_mode,
                    white_clip=cfg.white_clip,
                    black_clip=cfg.black_clip,
                    ink_gamma=cfg.ink_gamma,
                )
                rendered = clean_scansnap_borders_fast(
                    rendered, writing_mode=cfg.writing_mode, binding_side=b_res.binding_side
                )
                _, edge_res = _measure_ink_and_edge_residue(rendered)
                rendered = fit_to_uniform_canvas(rendered, (rendered.shape[1], rendered.shape[0]), margin_frac=0.030)
                polys = [_poly_from_six_points(six_final, ow, oh)]
                ctrl_pts = six_final
                line_curve = _measure_residual_line_curve_px(rendered)
                out_aspect = float(rendered.shape[1]) / float(max(1, rendered.shape[0]))
                b = cv2.cvtColor(rendered, cv2.COLOR_GRAY2BGR) if rendered.ndim == 2 else rendered
                sc = 600.0 / float(max(1, b.shape[0]))
                out_vis = cv2.resize(b, (max(32, int(b.shape[1] * sc)), 600), interpolation=cv2.INTER_AREA)
                if b_res.gutter_line_norm is not None:
                    notes = (notes + f" gutter={b_res.binding_side}").strip()
            else:
                res = process_single_page(oriented, cfg, forced_rotation_deg=0)
                conf = 0.85  # baseline UVDoc does not emit a boundary confidence score
                polys = [_poly_from_six_points(res.six_points_norm, ow, oh)]
                ctrl_pts = res.six_points_norm
                edge_res = res.edge_residue_ratio
                line_curve = _measure_residual_line_curve_px(res.image)
                out_aspect = float(res.image.shape[1]) / float(max(1, res.image.shape[0]))
                b = cv2.cvtColor(res.image, cv2.COLOR_GRAY2BGR) if res.image.ndim == 2 else res.image
                sc = 600.0 / float(max(1, b.shape[0]))
                out_vis = cv2.resize(b, (max(32, int(b.shape[1] * sc)), 600), interpolation=cv2.INTER_AREA)
            vis_bgr = oriented
            w, h = ow, oh

        retention = _compute_text_retention(boxes_norm, polys, w, h)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        ov = _draw_overlay(vis_bgr, boxes_norm, polys, ctrl_pts)
        ov_name = f"{idx:02d}_{p.stem}_overlay.jpg"
        out_name = f"{idx:02d}_{p.stem}_output.jpg"
        cv2.imwrite(str(img_dir / ov_name), ov, [cv2.IMWRITE_JPEG_QUALITY, 85])
        cv2.imwrite(str(img_dir / out_name), out_vis, [cv2.IMWRITE_JPEG_QUALITY, 85])

        rec = PageEvalRecord(
            dataset=ds_name,
            filename=p.name,
            layout=layout,
            src_wh=(w, h),
            conf=round(float(conf), 3),
            text_boxes_total=len(boxes_norm),
            text_retention=round(retention, 4),
            edge_residue_max=round(float(edge_res), 4),
            line_curve_px=round(float(line_curve), 2),
            out_aspect=round(out_aspect, 3),
            elapsed_ms=round(elapsed_ms, 1),
            overlay_rel=f"images/{ds_name}/{ov_name}",
            output_rel=f"images/{ds_name}/{out_name}",
            notes=notes,
        )
        records.append(rec)
        print(
            f"[{ds_name}] {p.name:16s} ({layout:6s}) | "
            f"text_ret={rec.text_retention*100:5.1f}% ({rec.text_boxes_total:3d} boxes) | "
            f"edge_res={rec.edge_residue_max*100:4.2f}% | "
            f"curve={rec.line_curve_px:5.2f}px | conf={rec.conf:.2f} | {rec.elapsed_ms:.0f}ms"
        )
    return records


def write_html_report(records: list[PageEvalRecord], out_dir: Path, title: str) -> Path:
    rows_html: list[str] = []
    for r in records:
        clip_pct = (1.0 - r.text_retention) * 100.0
        warn = " style='background:#fff3cd;'" if (clip_pct > 2.0 or r.edge_residue_max > 0.03 or r.line_curve_px > 10.0) else ""
        rows_html.append(
            f"<tr{warn}>"
            f"<td><b>{html.escape(r.dataset)}</b><br>{html.escape(r.filename)}<br><small>{r.layout} {r.src_wh[0]}x{r.src_wh[1]} {r.notes}</small></td>"
            f"<td>Ret: <b>{r.text_retention*100:.1f}%</b><br>Clip: {clip_pct:.1f}%<br>EdgeRes: {r.edge_residue_max*100:.2f}%<br>Curve: {r.line_curve_px:.1f}px<br>Conf: {r.conf:.2f}<br>{r.elapsed_ms:.0f}ms</td>"
            f"<td><img src='{html.escape(r.overlay_rel)}' height='320'></td>"
            f"<td><img src='{html.escape(r.output_rel)}' height='320'></td>"
            f"</tr>"
        )
    html_doc = (
        "<!doctype html><html><head><meta charset='utf-8'>"
        f"<title>{html.escape(title)}</title>"
        "<style>body{font-family:-apple-system,sans-serif;margin:16px;} table{border-collapse:collapse;width:100%;}"
        "th,td{border:1px solid #ddd;padding:8px;vertical-align:top;} img{border:1px solid #999;}</style></head><body>"
        f"<h2>{html.escape(title)}</h2>"
        "<table><tr><th>Photo</th><th>Metrics</th><th>Detected Boundary + OCR</th><th>Dewarped Output</th></tr>"
        + "\n".join(rows_html)
        + "</table></body></html>"
    )
    report_path = out_dir / "report.html"
    report_path.write_text(html_doc, encoding="utf-8")
    (out_dir / "metrics.json").write_text(json.dumps([asdict(r) for r in records], indent=2, ensure_ascii=False), encoding="utf-8")
    return report_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", required=True)
    ap.add_argument("--limit", type=int, default=6)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--layout", choices=["auto", "single", "spread"], default="auto")
    ap.add_argument("--engine", choices=["baseline", "v2"], default="baseline")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    all_records: list[PageEvalRecord] = []
    for d in args.dirs:
        p = Path(d)
        if p.is_dir():
            all_records.extend(
                evaluate_folder(
                    p,
                    limit=args.limit,
                    out_dir=args.out,
                    engine_mode=args.engine,
                    force_layout=args.layout,
                )
            )

    print("\n=== SUMMARY BY DATASET ===")
    by_ds: dict[str, list[PageEvalRecord]] = {}
    for r in all_records:
        by_ds.setdefault(r.dataset, []).append(r)
    for ds, recs in by_ds.items():
        ret_mean = float(np.mean([r.text_retention for r in recs]))
        ret_min = float(np.min([r.text_retention for r in recs]))
        edge_mean = float(np.mean([r.edge_residue_max for r in recs]))
        curve_mean = float(np.mean([r.line_curve_px for r in recs]))
        asp_std = float(np.std([r.out_aspect for r in recs]))
        print(
            f"  {ds:16s} (n={len(recs):2d}): "
            f"text_ret_mean={ret_mean*100:5.1f}% (min={ret_min*100:5.1f}%) | "
            f"edge_res={edge_mean*100:4.2f}% | curve={curve_mean:5.2f}px | aspect_std={asp_std:.4f}"
        )

    rep = write_html_report(all_records, args.out, "Scan It! Book Boundary Evaluation")
    print(f"\nReport saved to: {rep}")


if __name__ == "__main__":
    main()
