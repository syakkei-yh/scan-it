#!/usr/bin/env python3
"""Book PDF Studio IPC Engine Server (Unix Domain Socket NDJSON RPC + M1 8GB Memory Watchdog).

Speaks newline-delimited JSON over a Unix domain socket to the SwiftUI macOS app:
  Request:  {"id": "req-1", "method": "run_batch", "params": {...}}
  Event:    {"event": "page_done", "project_id": "...", "page": {...}, "done": 3, "total": 120}
  Response: {"id": "req-1", "ok": true, "result": {...}}
"""
from __future__ import annotations

import argparse
import ctypes
import ctypes.util
import gc
import json
import os
import socket
import sys
import time
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Optional

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_ALLOCATOR", "platform")

from .project_store import DEFAULT_PROJECTS_ROOT, ProjectStore, list_all_projects

if TYPE_CHECKING:
    import numpy as np

MEMORY_LIMIT_MB = 3072.0  # Soft ceiling on M1 8GB RAM


def _ndlocr_available_fast() -> bool:
    import importlib.util
    try:
        return all(
            importlib.util.find_spec(mod) is not None
            for mod in ("deim", "model_download", "parseq", "tablecenternet")
        )
    except Exception:
        return False


def _vision_available_fast() -> bool:
    if sys.platform != "darwin":
        return False
    import importlib.util
    try:
        return importlib.util.find_spec("Vision") is not None
    except Exception:
        return False


class _RUsageInfoV0(ctypes.Structure):
    _fields_ = [
        ("ri_uuid", ctypes.c_uint8 * 16),
        ("ri_user_time", ctypes.c_uint64),
        ("ri_system_time", ctypes.c_uint64),
        ("ri_pkg_idle_wkups", ctypes.c_uint64),
        ("ri_interrupt_wkups", ctypes.c_uint64),
        ("ri_pageins", ctypes.c_uint64),
        ("ri_wired_size", ctypes.c_uint64),
        ("ri_resident_size", ctypes.c_uint64),
        ("ri_phys_footprint", ctypes.c_uint64),
        ("ri_proc_start_abstime", ctypes.c_uint64),
        ("ri_proc_exit_abstime", ctypes.c_uint64),
    ]


def current_phys_footprint_mb() -> float:
    """Measure process memory footprint cross-platform (libproc on macOS, psutil RSS elsewhere)."""
    if sys.platform == "darwin":
        try:
            lib_path = ctypes.util.find_library("proc") or "/usr/lib/libproc.dylib"
            lib = ctypes.CDLL(lib_path)
            fn = lib.proc_pid_rusage
            fn.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
            fn.restype = ctypes.c_int
            info = _RUsageInfoV0()
            if fn(os.getpid(), 0, ctypes.byref(info)) == 0:
                return round(info.ri_phys_footprint / (1024.0 * 1024.0), 1)
        except Exception:
            pass
    try:
        import psutil

        return round(psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0), 1)
    except Exception:
        return -1.0


def _write_jpeg(path: Path, img: np.ndarray, quality: int) -> None:
    """Write JPEG bytes safely even when Windows paths contain non-ASCII (Japanese) characters."""
    import cv2

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise IOError(f"JPEG エンコードに失敗しました: {path}")
    path.write_bytes(enc.tobytes())


def _save_page_outputs(img: np.ndarray, rendered_path: Path, thumb_path: Path) -> None:
    import cv2

    _write_jpeg(rendered_path, img, 92)
    h, w = img.shape[:2]
    scale = min(1.0, 420.0 / float(max(h, w)))
    thumb = cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    _write_jpeg(thumb_path, thumb, 82)


def _materialize_oriented_source(
    store: ProjectStore, page: dict[str, Any], src_bgr: np.ndarray, rotation_deg: int
) -> str:
    """Write an upright oriented source JPEG whenever rotation_deg != 0 or split_side != 'single'
    so CurveEditorCanvas always displays exact upright coordinates matching single-page replay."""
    deg = int(rotation_deg) % 360
    split_side = str(page.get("split_side") or "single")
    oriented_path = store.oriented_dir / f"{page['id']}.jpg"
    if deg == 0 and split_side == "single":
        if oriented_path.exists():
            oriented_path.unlink(missing_ok=True)
        return str(page["staged_path"])
    if deg != 0:
        from .uvdoc_dewarper import rotate_image_cw

        oriented_bgr = rotate_image_cw(src_bgr, deg)
    else:
        oriented_bgr = src_bgr
    _write_jpeg(oriented_path, oriented_bgr, 94)
    return str(oriented_path)


def _load_upright_spread(staged_path: Path, max_dim: Optional[int] = None) -> tuple[np.ndarray, int]:
    """Load an unsplit 2-page spread and ensure landscape (upright) orientation."""
    from .image_io import load_image_bgr

    bgr = load_image_bgr(Path(staged_path), max_dim=max_dim)
    h, w = bgr.shape[:2]
    if h > w:
        from .uvdoc_dewarper import rotate_image_cw

        return rotate_image_cw(bgr, 90), 90
    return bgr, 0


def _cleanup_calibration_tmp(cal_dir: Path, keep_latest: int = 6) -> None:
    """Keep _calibration_tmp lean by pruning old preview JPEGs."""
    try:
        files = sorted(
            (p for p in cal_dir.iterdir() if p.is_file()),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        now = time.time()
        for idx, p in enumerate(files):
            if idx >= keep_latest or (now - p.stat().st_mtime) > 7200.0:
                p.unlink(missing_ok=True)
    except Exception:
        pass


def _materialize_spread_source(
    store: ProjectStore,
    pair_key: str,
    spread_bgr: np.ndarray,
    staged_path: str,
    spread_rot: int,
) -> str:
    """Return the upright unsplit spread path; materialize in oriented_dir when rotated."""
    if int(spread_rot) % 360 == 0:
        return str(staged_path)
    out_path = store.oriented_dir / f"spread_{pair_key}.jpg"
    _write_jpeg(out_path, spread_bgr, 94)
    return str(out_path)


def _parse_calibration_meta(meta: dict[str, Any]) -> dict[str, Any]:
    raw = meta.get("calibration_json")
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass
    raw_alt = meta.get("calibration")
    if isinstance(raw_alt, dict):
        return raw_alt
    return {}


def _extract_book_prior(calibration: dict[str, Any]) -> Optional[dict[str, Any]]:
    if not calibration:
        return None
    prior = calibration.get("calibration_prior")
    if isinstance(prior, dict) and prior:
        return prior
    if any(k in calibration for k in ("gutter_x_top", "gutter_x_bot", "margin_lr", "curvature")):
        return calibration
    return None


def _load_split_source(
    page: dict[str, Any],
    binding_direction: str,
    max_dim: Optional[int] = None,
    spread_max_dim: Optional[int] = None,
) -> tuple[np.ndarray, str]:
    from .image_io import load_image_bgr

    split_side = page.get("split_side", "single")
    effective_max_dim = (
        spread_max_dim if split_side in ("spread_first", "spread_second") and spread_max_dim is not None else max_dim
    )
    bgr = load_image_bgr(Path(page["staged_path"]), max_dim=effective_max_dim)
    if split_side in ("spread_first", "spread_second"):
        from .aglaia_plugins.physical_paper_detector import split_spread_image

        halves, _ = split_spread_image(bgr, binding_direction=binding_direction)
        idx = 0 if split_side == "spread_first" else 1
        return halves[idx]
    return bgr, str(page.get("binding_side", "auto"))


class BookEngineHandler:
    def __init__(self, projects_root: Path = DEFAULT_PROJECTS_ROOT):
        self.projects_root = Path(projects_root)
        self.projects_root.mkdir(parents=True, exist_ok=True)

    def _store(self, project_id: str) -> ProjectStore:
        return ProjectStore(self.projects_root / project_id)

    def dispatch(
        self,
        method: str,
        params: dict[str, Any],
        emit: Callable[[dict[str, Any]], None],
    ) -> Any:
        if method == "health":
            return {
                "status": "ok",
                "pid": os.getpid(),
                "platform": sys.platform,
                "phys_footprint_mb": current_phys_footprint_mb(),
                "projects_root": str(self.projects_root),
                "ndlocr_available": _ndlocr_available_fast(),
                "vision_available": _vision_available_fast(),
            }

        if method == "probe_photos":
            from .book_profiler import probe_book_profile

            raw_paths = [Path(p) for p in (params.get("paths") or [])]
            return probe_book_profile(raw_paths)

        if method == "list_projects":
            return {"projects": list_all_projects(self.projects_root)}

        if method == "create_project":
            from .image_io import collect_and_sort_photos_with_skipped, stage_zero_copy

            raw_paths = [Path(p) for p in (params.get("paths") or [])]
            metas, skipped = collect_and_sort_photos_with_skipped(raw_paths)
            if not metas:
                if skipped:
                    raise ValueError(
                        f"取り込める有効な画像がありません（破損・未ダウンロード等のファイル {len(skipped)} 件を除外）。"
                    )
                raise ValueError("取り込む画像がありません。")

            project_id = params.get("project_id") or f"book_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
            store = self._store(project_id)
            title = str(params.get("title") or metas[0].path.parent.name or "無題の書籍")
            writing_mode = str(params.get("writing_mode") or "horizontal")
            binding_direction = str(params.get("binding_direction") or ("r2l" if writing_mode == "vertical" else "l2r"))
            layout = str(params.get("layout") or "single")
            page_size_preset = str(params.get("page_size_preset") or "auto")
            target_dpi = float(params.get("target_dpi") or 300.0)
            focal_norm = float(params.get("focal_length_norm") or 1.3)
            remove_fingers = bool(params.get("remove_fingers", True))
            book_profile = str(params.get("book_profile") or "reference")
            tone_mode = str(params.get("tone_mode") or "auto")
            calibration = params.get("calibration")

            meta_kwargs: dict[str, Any] = dict(
                project_id=project_id,
                title=title,
                writing_mode=writing_mode,
                binding_direction=binding_direction,
                layout=layout,
                page_size_preset=page_size_preset,
                book_profile=book_profile,
                tone_mode=tone_mode,
                target_dpi=target_dpi,
                focal_length_norm=focal_norm,
                remove_fingers=remove_fingers,
                created_at=time.time(),
                slimmed=False,
            )
            if isinstance(calibration, dict):
                meta_kwargs["calibration_json"] = json.dumps(calibration, ensure_ascii=False)
            store.set_meta(**meta_kwargs)

            staged = stage_zero_copy([m.path for m in metas], store.staged_dir)
            page_idx = 0
            for meta_obj, staged_p in zip(metas, staged):
                if layout == "spread":
                    first_id = store.add_page(
                        page_index=page_idx,
                        source_path=str(meta_obj.path),
                        staged_path=str(staged_p),
                        split_side="spread_first",
                        binding_side="left" if binding_direction == "r2l" else "right",
                    )
                    page_idx += 1
                    second_id = store.add_page(
                        page_index=page_idx,
                        source_path=str(meta_obj.path),
                        staged_path=str(staged_p),
                        split_side="spread_second",
                        binding_side="right" if binding_direction == "r2l" else "left",
                        paired_page_id=first_id,
                    )
                    store.update_page(first_id, paired_page_id=second_id)
                    page_idx += 1
                else:
                    store.add_page(
                        page_index=page_idx,
                        source_path=str(meta_obj.path),
                        staged_path=str(staged_p),
                        split_side="single",
                        binding_side="auto",
                    )
                    page_idx += 1

            return {
                "project_id": project_id,
                "project_dir": str(store.project_dir),
                "meta": store.get_meta(),
                "pages": store.list_pages(),
                "skipped_count": len(skipped),
                "skipped_files": [p.name for p in skipped[:10]],
            }

        if method == "get_project":
            store = self._store(str(params["project_id"]))
            return {
                "project_id": str(params["project_id"]),
                "meta": store.get_meta(),
                "pages": store.list_pages(only_needs_review=bool(params.get("only_needs_review", False))),
            }

        if method == "calibrate_preview":
            from .aglaia_plugins.physical_paper_detector import detect_spread_ten_points
            from .image_io import collect_and_sort_photos_with_skipped, load_image_bgr
            from .page_pipeline import (
                PageProcessConfig,
                extract_calibration_prior,
                process_single_page,
                process_spread_ten_points,
                process_spread_unified,
            )

            raw_paths = [Path(p) for p in (params.get("paths") or [])]
            metas, skipped = collect_and_sort_photos_with_skipped(raw_paths)
            if not metas:
                if skipped:
                    raise ValueError(
                        f"キャリブレーション可能な有効な画像がありません（破損・未ダウンロード等 {len(skipped)} 件を除外）。"
                    )
                raise ValueError("キャリブレーション対象の画像がありません。")

            layout = str(params.get("layout") or "single")
            writing_mode = str(params.get("writing_mode") or "horizontal")
            binding_direction = str(params.get("binding_direction") or ("r2l" if writing_mode == "vertical" else "l2r"))
            page_size_preset = str(params.get("page_size_preset") or "auto")
            remove_fingers = bool(params.get("remove_fingers", True))
            tone_mode = str(params.get("tone_mode") or "auto")
            target_dpi = float(params.get("target_dpi") or 300.0)
            focal_norm = float(params.get("focal_length_norm") or 1.3)

            raw_sample_idx = params.get("sample_index")
            if raw_sample_idx is None:
                chosen_idx = 1 if len(metas) >= 3 else 0
            else:
                chosen_idx = max(0, min(int(raw_sample_idx), len(metas) - 1))

            sample_path = metas[chosen_idx].path
            cal_dir = self.projects_root / "_calibration_tmp"
            cal_dir.mkdir(parents=True, exist_ok=True)
            _cleanup_calibration_tmp(cal_dir, keep_latest=6)
            token = uuid.uuid4().hex[:10]
            src_preview_path = cal_dir / f"src_{token}.jpg"

            cfg = PageProcessConfig(
                writing_mode=writing_mode,
                binding_side="auto",
                tone_mode=tone_mode,
                target_dpi=target_dpi,
                page_size_preset=page_size_preset,
                focal_length=focal_norm,
                remove_fingers=remove_fingers,
            )

            if layout == "spread":
                spread_bgr, _ = _load_upright_spread(sample_path)
                _write_jpeg(src_preview_path, spread_bgr, 92)

                req_ten = params.get("ten_points_norm")
                if isinstance(req_ten, list) and len(req_ten) == 10:
                    ten_pts = [[float(pt[0]), float(pt[1])] for pt in req_ten]
                    res_first, res_second = process_spread_ten_points(
                        spread_bgr,
                        ten_pts,
                        cfg,
                        binding_direction=binding_direction,
                    )
                else:
                    res_first, res_second, ten_pts_out = process_spread_unified(
                        spread_bgr,
                        cfg,
                        binding_direction=binding_direction,
                    )
                    ten_pts = [[float(pt[0]), float(pt[1])] for pt in ten_pts_out]
                p1 = cal_dir / f"prev_{token}_0.jpg"
                p2 = cal_dir / f"prev_{token}_1.jpg"
                _write_jpeg(p1, res_first.image, 90)
                _write_jpeg(p2, res_second.image, 90)
                prior = extract_calibration_prior(ten_pts, None, tone_mode, remove_fingers)
                return {
                    "source_image_path": str(src_preview_path),
                    "layout": "spread",
                    "ten_points_norm": ten_pts,
                    "six_points_norm": [],
                    "preview_paths": [str(p1), str(p2)],
                    "calibration_prior": prior,
                    "photo_count": len(metas),
                    "sample_index": chosen_idx,
                }

            src_bgr = load_image_bgr(sample_path)
            req_six = params.get("six_points_norm")
            overrides: dict[str, Any] = {}
            if isinstance(req_six, list) and len(req_six) == 6:
                overrides["six_points_norm"] = [[float(pt[0]), float(pt[1])] for pt in req_six]

            res = process_single_page(src_bgr, cfg, manual_overrides=overrides)
            if int(res.auto_rotation_deg) % 360 != 0:
                from .uvdoc_dewarper import rotate_image_cw

                oriented_src = rotate_image_cw(src_bgr, int(res.auto_rotation_deg) % 360)
            else:
                oriented_src = src_bgr
            _write_jpeg(src_preview_path, oriented_src, 92)

            p1 = cal_dir / f"prev_{token}_0.jpg"
            _write_jpeg(p1, res.image, 90)
            six_pts = [[float(pt[0]), float(pt[1])] for pt in (res.six_points_norm or [])]
            prior = extract_calibration_prior(None, six_pts, tone_mode, remove_fingers)
            return {
                "source_image_path": str(src_preview_path),
                "layout": "single",
                "ten_points_norm": [],
                "six_points_norm": six_pts,
                "preview_paths": [str(p1)],
                "calibration_prior": prior,
                "photo_count": len(metas),
                "sample_index": chosen_idx,
            }

        if method == "run_batch":
            import numpy as np
            from .aglaia_plugins.physical_paper_detector import detect_spread_ten_points
            from .anomaly_detector import evaluate_page_anomaly
            from .page_pipeline import (
                PageProcessConfig,
                process_single_page,
                process_spread_ten_points,
                process_spread_unified,
                resolve_target_canvas_px,
            )

            project_id = str(params["project_id"])
            run_ocr = bool(params.get("run_ocr", False))
            force = bool(params.get("force", False))
            store = self._store(project_id)
            meta = store.get_meta()
            pages = store.list_pages()
            total = len(pages)

            writing_mode = str(meta.get("writing_mode", "horizontal"))
            binding_direction = str(meta.get("binding_direction", "l2r"))
            layout = str(meta.get("layout", "single"))
            target_dpi = float(meta.get("target_dpi", 300.0))
            preset = str(meta.get("page_size_preset", "auto"))
            focal_norm = float(meta.get("focal_length_norm", 1.3))
            calibration = _parse_calibration_meta(meta)
            calibration_prior = _extract_book_prior(calibration)
            tone_mode = str(calibration.get("tone_mode") or meta.get("tone_mode") or "auto")
            if "remove_fingers" in calibration and calibration["remove_fingers"] is not None:
                remove_fingers = bool(calibration["remove_fingers"])
            else:
                remove_fingers = bool(meta.get("remove_fingers", True))

            fixed_canvas: Optional[tuple[int, int]] = None
            auto_canvas_samples: list[tuple[int, int]] = []
            if preset != "auto":
                fixed_canvas = resolve_target_canvas_px(preset, target_dpi, (1748, 2480))
            spread_max_dim = (
                max(3600, int(round(fixed_canvas[0] * 2 * 1.18)))
                if fixed_canvas is not None
                else 3800
            )
            single_max_dim = (
                max(2800, int(round(fixed_canvas[1] * 1.15)))
                if fixed_canvas is not None
                else 3000
            )

            def _maybe_lock_auto_canvas(w_px: int, h_px: int, ink_density: float) -> None:
                nonlocal fixed_canvas
                if preset != "auto" or fixed_canvas is not None:
                    return
                # Defer locking on sparse covers/chapter openers (<1.5% ink) so body pages dictate trim size
                if ink_density >= 0.015:
                    auto_canvas_samples.append((int(w_px), int(h_px)))
                    if len(auto_canvas_samples) >= 3:
                        med_w = int(round(float(np.median([s[0] for s in auto_canvas_samples]))))
                        med_h = int(round(float(np.median([s[1] for s in auto_canvas_samples]))))
                        fixed_canvas = (med_w, med_h)

            last_good_six_pts: Optional[list[list[float]]] = None
            spread_half_w_history: list[float] = []
            spread_height_history: list[float] = []
            sharpness_history: list[float] = []
            ink_history: list[float] = []
            error_count = 0

            def _is_done_cached(p: dict[str, Any]) -> bool:
                return (
                    not force
                    and p["status"] == "done"
                    and bool(p.get("rendered_path"))
                    and Path(str(p["rendered_path"])).is_file()
                )

            def _has_single_override(p: dict[str, Any]) -> bool:
                ov = p.get("overrides") or {}
                six = ov.get("six_points_norm")
                return isinstance(six, list) and len(six) == 6

            idx = 0
            while idx < total:
                page = pages[idx]
                next_page = pages[idx + 1] if (idx + 1) < total else None

                is_spread_pair = (
                    layout == "spread"
                    and next_page is not None
                    and page.get("split_side") in ("spread_first", "spread_second")
                    and next_page.get("split_side") in ("spread_first", "spread_second")
                    and page.get("staged_path") == next_page.get("staged_path")
                    and (
                        page.get("paired_page_id") in (None, next_page["id"])
                        or next_page.get("paired_page_id") in (None, page["id"])
                    )
                    and not _has_single_override(page)
                    and not _has_single_override(next_page)
                )

                if is_spread_pair and next_page is not None:
                    pair_pages = [page, next_page]
                    pair_done_indices = [idx + 1, idx + 2]
                    if _is_done_cached(page) and _is_done_cached(next_page):
                        for p_cached, done_i in zip(pair_pages, pair_done_indices):
                            if p_cached.get("sharpness_score"):
                                sharpness_history.append(float(p_cached["sharpness_score"]))
                            emit({
                                "event": "page_done",
                                "project_id": project_id,
                                "done": done_i,
                                "total": total,
                                "page": p_cached,
                            })
                        idx += 2
                        continue

                    try:
                        # Ensure spread_first is matched to res_first and spread_second to res_second
                        if page.get("split_side") == "spread_second" and next_page.get("split_side") == "spread_first":
                            first_p, second_p = next_page, page
                            done_map = {first_p["id"]: idx + 2, second_p["id"]: idx + 1}
                        else:
                            first_p, second_p = page, next_page
                            done_map = {first_p["id"]: idx + 1, second_p["id"]: idx + 2}

                        spread_bgr, spread_rot = _load_upright_spread(Path(first_p["staged_path"]), max_dim=spread_max_dim)
                        spread_src_path = _materialize_spread_source(
                            store, first_p["id"], spread_bgr, first_p["staged_path"], spread_rot
                        )
                        spread_cfg = PageProcessConfig(
                            writing_mode=writing_mode,
                            binding_side="auto",
                            tone_mode=tone_mode,
                            target_dpi=target_dpi,
                            page_size_preset=preset,
                            fixed_canvas_px=fixed_canvas,
                            focal_length=focal_norm,
                            remove_fingers=remove_fingers,
                        )
                        effective_prior: Optional[dict[str, Any]] = (
                            dict(calibration_prior) if isinstance(calibration_prior, dict) else None
                        )
                        if len(spread_half_w_history) >= 3:
                            if effective_prior is None:
                                effective_prior = {}
                            effective_prior["half_width_med"] = round(float(np.median(spread_half_w_history)), 5)
                            effective_prior["page_height_med"] = round(float(np.median(spread_height_history)), 5)
                        res_first, res_second, ten_pts_out = process_spread_unified(
                            spread_bgr,
                            spread_cfg,
                            binding_direction=binding_direction,
                            book_prior=effective_prior,
                        )
                        ten_pts = [[float(pt[0]), float(pt[1])] for pt in ten_pts_out]
                        if len(ten_pts) == 10:
                            tl_p, _, tm_p, _, tr_p, bl_p, _, bm_p, _, br_p = ten_pts
                            if tl_p[0] > 0.003 and bl_p[0] > 0.003 and tr_p[0] < 0.997 and br_p[0] < 0.997:
                                wl_s = 0.5 * ((tm_p[0] - tl_p[0]) + (bm_p[0] - bl_p[0]))
                                wr_s = 0.5 * ((tr_p[0] - tm_p[0]) + (br_p[0] - bm_p[0]))
                                h_s = 0.5 * ((bl_p[1] - tl_p[1]) + (bm_p[1] - tm_p[1]) + (br_p[1] - tr_p[1]) + (bm_p[1] - tm_p[1])) * 0.5
                                if 0.25 <= wl_s <= 0.48 and 0.25 <= wr_s <= 0.48 and 0.72 <= h_s <= 0.96:
                                    spread_half_w_history.append(0.5 * (wl_s + wr_s))
                                    spread_height_history.append(h_s)
                        pair_results = [(first_p, res_first), (second_p, res_second)]

                        for p_item, res in pair_results:
                            _maybe_lock_auto_canvas(res.image.shape[1], res.image.shape[0], res.ink_density)
                            sharpness_history.append(res.sharpness_score)
                            ink_history.append(res.ink_density)

                            rendered_path = store.rendered_dir / f"{p_item['id']}.jpg"
                            thumb_path = store.thumbs_dir / f"{p_item['id']}_thumb.jpg"
                            _save_page_outputs(res.image, rendered_path, thumb_path)

                            ocr_obj = None
                            if run_ocr:
                                from .hybrid_ocr import recognize_page

                                ocr_obj = recognize_page(res.image, writing_mode=writing_mode)

                            med_sharp = float(np.median(sharpness_history)) if len(sharpness_history) >= 3 else None
                            med_ink = float(np.median(ink_history)) if len(ink_history) >= 3 else None
                            anomaly = evaluate_page_anomaly(
                                fallback_used=res.fallback_used,
                                finger_detected=res.finger_detected,
                                curvature_score=res.curvature_score,
                                sharpness_score=res.sharpness_score,
                                book_median_sharpness=med_sharp,
                                ocr_confidence=ocr_obj.mean_confidence if ocr_obj else None,
                                ocr_char_count=len(ocr_obj.full_text) if ocr_obj else None,
                                ink_density=res.ink_density,
                                book_median_ink=med_ink,
                                edge_residue_ratio=res.edge_residue_ratio,
                            )

                            store.update_page(
                                p_item["id"],
                                status="done",
                                rendered_path=str(rendered_path),
                                thumb_path=str(thumb_path),
                                is_color=1 if res.is_color else 0,
                                dewarp_mode=res.dewarp_mode,
                                curvature_score=res.curvature_score,
                                sharpness_score=res.sharpness_score,
                                needs_review=1 if anomaly.needs_review else 0,
                                review_reasons_json=json.dumps(anomaly.reasons, ensure_ascii=False),
                                six_points_json=json.dumps(res.six_points_norm),
                                ten_points_json=json.dumps(ten_pts),
                                spread_source_path=spread_src_path,
                                rotation_deg=int(spread_rot) % 360,
                                finger_removed=1 if res.finger_removed else 0,
                                ocr_json=json.dumps(ocr_obj.to_dict(), ensure_ascii=False) if ocr_obj else None,
                            )
                            updated = store.get_page(p_item["id"])
                            emit({
                                "event": "page_done",
                                "project_id": project_id,
                                "done": done_map[p_item["id"]],
                                "total": total,
                                "page": updated,
                            })
                    except Exception as exc:
                        for p_item, done_i in zip(pair_pages, pair_done_indices):
                            error_count += 1
                            store.update_page(
                                p_item["id"],
                                status="error",
                                needs_review=1,
                                review_reasons_json=json.dumps([f"読み込み・処理エラー: {exc}"], ensure_ascii=False),
                            )
                            updated = store.get_page(p_item["id"])
                            emit({
                                "event": "page_done",
                                "project_id": project_id,
                                "done": done_i,
                                "total": total,
                                "page": updated,
                                "error": str(exc),
                            })

                    idx += 2
                    if idx % 20 == 0 or (idx - 1) % 20 == 0:
                        gc.collect()
                        mem_mb = current_phys_footprint_mb()
                        if mem_mb > MEMORY_LIMIT_MB:
                            emit({"event": "memory_high", "phys_footprint_mb": mem_mb})
                    continue

                # Single-page (or unpaired / manual-override) path
                i = idx + 1
                if _is_done_cached(page):
                    if page.get("sharpness_score"):
                        sharpness_history.append(float(page["sharpness_score"]))
                    emit({"event": "page_done", "project_id": project_id, "done": i, "total": total, "page": page})
                    idx += 1
                    continue

                try:
                    src_bgr, b_side = _load_split_source(
                        page,
                        binding_direction,
                        max_dim=single_max_dim,
                        spread_max_dim=spread_max_dim,
                    )
                    cfg = PageProcessConfig(
                        writing_mode=writing_mode,
                        binding_side=b_side,
                        tone_mode=tone_mode,
                        target_dpi=target_dpi,
                        page_size_preset=preset,
                        fixed_canvas_px=fixed_canvas,
                        focal_length=focal_norm,
                        remove_fingers=remove_fingers,
                    )
                    res = process_single_page(
                        src_bgr,
                        cfg,
                        manual_overrides=page.get("overrides"),
                        neighbor_six_points=last_good_six_pts,
                    )

                    _maybe_lock_auto_canvas(res.image.shape[1], res.image.shape[0], res.ink_density)
                    if not res.fallback_used and res.six_points_norm:
                        last_good_six_pts = res.six_points_norm
                    sharpness_history.append(res.sharpness_score)
                    ink_history.append(res.ink_density)

                    rendered_path = store.rendered_dir / f"{page['id']}.jpg"
                    thumb_path = store.thumbs_dir / f"{page['id']}_thumb.jpg"
                    _save_page_outputs(res.image, rendered_path, thumb_path)
                    oriented_source_path = _materialize_oriented_source(store, page, src_bgr, res.auto_rotation_deg)

                    ocr_obj = None
                    if run_ocr:
                        from .hybrid_ocr import recognize_page

                        ocr_obj = recognize_page(res.image, writing_mode=writing_mode)

                    med_sharp = float(np.median(sharpness_history)) if len(sharpness_history) >= 3 else None
                    med_ink = float(np.median(ink_history)) if len(ink_history) >= 3 else None
                    anomaly = evaluate_page_anomaly(
                        fallback_used=res.fallback_used,
                        finger_detected=res.finger_detected,
                        curvature_score=res.curvature_score,
                        sharpness_score=res.sharpness_score,
                        book_median_sharpness=med_sharp,
                        ocr_confidence=ocr_obj.mean_confidence if ocr_obj else None,
                        ocr_char_count=len(ocr_obj.full_text) if ocr_obj else None,
                        ink_density=res.ink_density,
                        book_median_ink=med_ink,
                        edge_residue_ratio=res.edge_residue_ratio,
                    )

                    store.update_page(
                        page["id"],
                        status="done",
                        rendered_path=str(rendered_path),
                        thumb_path=str(thumb_path),
                        is_color=1 if res.is_color else 0,
                        dewarp_mode=res.dewarp_mode,
                        curvature_score=res.curvature_score,
                        sharpness_score=res.sharpness_score,
                        needs_review=1 if anomaly.needs_review else 0,
                        review_reasons_json=json.dumps(anomaly.reasons, ensure_ascii=False),
                        six_points_json=json.dumps(res.six_points_norm),
                        rotation_deg=int(res.auto_rotation_deg) % 360,
                        oriented_source_path=oriented_source_path,
                        finger_removed=1 if res.finger_removed else 0,
                        ocr_json=json.dumps(ocr_obj.to_dict(), ensure_ascii=False) if ocr_obj else None,
                    )

                    updated = store.get_page(page["id"])
                    emit({"event": "page_done", "project_id": project_id, "done": i, "total": total, "page": updated})
                except Exception as exc:
                    error_count += 1
                    store.update_page(
                        page["id"],
                        status="error",
                        needs_review=1,
                        review_reasons_json=json.dumps([f"読み込み・処理エラー: {exc}"], ensure_ascii=False),
                    )
                    updated = store.get_page(page["id"])
                    emit({
                        "event": "page_done",
                        "project_id": project_id,
                        "done": i,
                        "total": total,
                        "page": updated,
                        "error": str(exc),
                    })

                idx += 1
                # Memory hygiene every 20 pages on 8GB M1 Mac
                if i % 20 == 0:
                    gc.collect()
                    mem_mb = current_phys_footprint_mb()
                    if mem_mb > MEMORY_LIMIT_MB:
                        emit({"event": "memory_high", "phys_footprint_mb": mem_mb})

            return {
                "project_id": project_id,
                "total_pages": total,
                "error_count": error_count,
                "needs_review_count": len(store.list_pages(only_needs_review=True)),
                "phys_footprint_mb": current_phys_footprint_mb(),
            }

        if method == "replay_spread":
            from .page_pipeline import PageProcessConfig, process_spread_ten_points

            project_id = str(params["project_id"])
            page_id = str(params["page_id"])
            raw_ten = params.get("ten_points_norm")
            if not isinstance(raw_ten, list) or len(raw_ten) != 10:
                raise ValueError("ten_points_norm は10点の [x, y] 配列である必要があります。")
            ten_pts = [[float(pt[0]), float(pt[1])] for pt in raw_ten]
            re_ocr = bool(params.get("re_ocr", False))

            store = self._store(project_id)
            meta = store.get_meta()
            page = store.get_page(page_id)
            if not page:
                raise ValueError(f"ページが見つかりません: {page_id}")

            # Find paired spread sibling via paired_page_id or matching staged_path
            sibling = None
            paired_id = page.get("paired_page_id")
            if paired_id:
                sibling = store.get_page(str(paired_id))
            if sibling is None:
                for cand in store.list_pages():
                    if cand["id"] != page_id and cand.get("staged_path") == page.get("staged_path"):
                        sibling = cand
                        break

            if sibling is not None:
                if page.get("split_side") == "spread_first" or sibling.get("split_side") == "spread_second":
                    first_page, second_page = page, sibling
                elif page.get("split_side") == "spread_second" or sibling.get("split_side") == "spread_first":
                    first_page, second_page = sibling, page
                elif int(page["page_index"]) <= int(sibling["page_index"]):
                    first_page, second_page = page, sibling
                else:
                    first_page, second_page = sibling, page
            else:
                first_page, second_page = page, None

            writing_mode = str(meta.get("writing_mode", "horizontal"))
            binding_direction = str(meta.get("binding_direction", "l2r"))
            target_dpi = float(meta.get("target_dpi", 300.0))
            preset = str(meta.get("page_size_preset", "auto"))
            calibration = _parse_calibration_meta(meta)

            tone_mode = str(params.get("tone_mode") or calibration.get("tone_mode") or meta.get("tone_mode") or "auto")
            if params.get("remove_fingers") is not None:
                remove_fingers = bool(params["remove_fingers"])
            elif "remove_fingers" in calibration and calibration["remove_fingers"] is not None:
                remove_fingers = bool(calibration["remove_fingers"])
            else:
                remove_fingers = bool(meta.get("remove_fingers", True))

            spread_bgr, spread_rot = _load_upright_spread(Path(first_page["staged_path"]))
            spread_src_path = _materialize_spread_source(
                store, first_page["id"], spread_bgr, first_page["staged_path"], spread_rot
            )

            cfg = PageProcessConfig(
                writing_mode=writing_mode,
                binding_side="auto",
                tone_mode=tone_mode,
                target_dpi=target_dpi,
                page_size_preset=preset,
                focal_length=float(meta.get("focal_length_norm", 1.3)),
                remove_fingers=remove_fingers,
            )
            res_first, res_second = process_spread_ten_points(
                spread_bgr,
                ten_pts,
                cfg,
                binding_direction=binding_direction,
            )

            targets: list[tuple[dict[str, Any], Any]] = [(first_page, res_first)]
            if second_page is not None:
                targets.append((second_page, res_second))

            updated_pages: list[dict[str, Any]] = []
            for p_item, res in targets:
                pid = p_item["id"]
                rendered_path = store.rendered_dir / f"{pid}.jpg"
                thumb_path = store.thumbs_dir / f"{pid}_thumb.jpg"
                _save_page_outputs(res.image, rendered_path, thumb_path)

                ocr_obj = None
                if re_ocr:
                    from .hybrid_ocr import recognize_page

                    ocr_obj = recognize_page(res.image, writing_mode=writing_mode)

                store.update_page(
                    pid,
                    status="done",
                    rendered_path=str(rendered_path),
                    thumb_path=str(thumb_path),
                    is_color=1 if res.is_color else 0,
                    dewarp_mode=res.dewarp_mode,
                    curvature_score=res.curvature_score,
                    sharpness_score=res.sharpness_score,
                    needs_review=0,
                    review_reasons_json="[]",
                    six_points_json=json.dumps(res.six_points_norm),
                    ten_points_json=json.dumps(ten_pts),
                    spread_source_path=spread_src_path,
                    rotation_deg=int(spread_rot) % 360,
                    finger_removed=1 if res.finger_removed else 0,
                    ocr_json=json.dumps(ocr_obj.to_dict(), ensure_ascii=False) if ocr_obj else None,
                )
                updated = store.get_page(pid)
                if updated is not None:
                    updated_pages.append(updated)

            return {"pages": updated_pages, "ten_points_norm": ten_pts}

        if method == "replay_page":
            from .page_pipeline import PageProcessConfig, process_single_page

            project_id = str(params["project_id"])
            page_id = str(params["page_id"])
            overrides = dict(params.get("overrides") or {})
            re_ocr = bool(params.get("re_ocr", False))

            store = self._store(project_id)
            meta = store.get_meta()
            page = store.get_page(page_id)
            if not page:
                raise ValueError(f"ページが見つかりません: {page_id}")

            writing_mode = str(meta.get("writing_mode", "horizontal"))
            binding_direction = str(meta.get("binding_direction", "l2r"))
            target_dpi = float(meta.get("target_dpi", 300.0))
            preset = str(meta.get("page_size_preset", "auto"))

            # Resolve rotation_deg: explicit param > overrides > existing stored page rotation
            if params.get("rotation_deg") is not None:
                target_rot = int(params["rotation_deg"]) % 360
                overrides["rotation_deg"] = target_rot
            elif overrides.get("rotation_deg") is not None:
                target_rot = int(overrides["rotation_deg"]) % 360
                overrides["rotation_deg"] = target_rot
            else:
                target_rot = int(page.get("rotation_deg") or 0) % 360

            meta_rf = bool(meta.get("remove_fingers", True))
            default_tone = str(meta.get("tone_mode") or "auto")
            src_bgr, b_side = _load_split_source(page, binding_direction)
            cfg = PageProcessConfig(
                writing_mode=writing_mode,
                binding_side=b_side,
                tone_mode=str(overrides.get("tone_mode") or default_tone),
                target_dpi=target_dpi,
                page_size_preset=preset,
                focal_length=float(meta.get("focal_length_norm", 1.3)),
                remove_fingers=meta_rf,
            )
            res = process_single_page(
                src_bgr,
                cfg,
                manual_overrides=overrides,
                forced_rotation_deg=target_rot,
            )
            rendered_path = store.rendered_dir / f"{page_id}.jpg"
            thumb_path = store.thumbs_dir / f"{page_id}_thumb.jpg"
            _save_page_outputs(res.image, rendered_path, thumb_path)
            oriented_source_path = _materialize_oriented_source(store, page, src_bgr, res.auto_rotation_deg)

            if re_ocr:
                from .hybrid_ocr import recognize_page

                ocr_obj = recognize_page(res.image, writing_mode=writing_mode)
            else:
                ocr_obj = None
            store.update_page(
                page_id,
                status="done",
                rendered_path=str(rendered_path),
                thumb_path=str(thumb_path),
                is_color=1 if res.is_color else 0,
                dewarp_mode=res.dewarp_mode,
                curvature_score=res.curvature_score,
                needs_review=0,
                review_reasons_json="[]",
                six_points_json=json.dumps(res.six_points_norm),
                overrides_json=json.dumps(overrides, ensure_ascii=False),
                rotation_deg=int(res.auto_rotation_deg) % 360,
                oriented_source_path=oriented_source_path,
                finger_removed=1 if res.finger_removed else 0,
                ocr_json=json.dumps(ocr_obj.to_dict(), ensure_ascii=False) if ocr_obj else None,
            )
            return {"page": store.get_page(page_id)}

        if method == "replace_page":
            from .image_io import stage_zero_copy

            project_id = str(params["project_id"])
            page_id = str(params["page_id"])
            new_source = Path(str(params["new_source_path"]))
            store = self._store(project_id)
            page = store.get_page(page_id)
            if not page:
                raise ValueError(f"ページが見つかりません: {page_id}")
            staged = stage_zero_copy([new_source], store.staged_dir / f"swap_{page_id}")[0]
            old_oriented = store.oriented_dir / f"{page_id}.jpg"
            if old_oriented.exists():
                old_oriented.unlink(missing_ok=True)
            if page.get("paired_page_id"):
                store.update_page(str(page["paired_page_id"]), paired_page_id=None)
            store.update_page(
                page_id,
                source_path=str(new_source),
                staged_path=str(staged),
                split_side="single",
                paired_page_id=None,
                ten_points_json="[]",
                spread_source_path=None,
                status="pending",
                overrides_json="{}",
                rotation_deg=0,
                oriented_source_path=None,
            )
            return self.dispatch("replay_page", {"project_id": project_id, "page_id": page_id, "overrides": {}}, emit)

        if method == "reorder_pages":
            store = self._store(str(params["project_id"]))
            store.reorder_pages(list(params["ordered_page_ids"]))
            return {"ok": True, "pages": store.list_pages()}

        if method == "update_project_meta":
            project_id = str(params["project_id"])
            store = self._store(project_id)
            updates: dict[str, Any] = {}
            if "title" in params and params["title"] is not None:
                new_title = str(params["title"]).strip()
                if new_title:
                    updates["title"] = new_title
            if "writing_mode" in params and params["writing_mode"] in ("horizontal", "vertical"):
                updates["writing_mode"] = str(params["writing_mode"])
            if "binding_direction" in params and params["binding_direction"] in ("l2r", "r2l"):
                updates["binding_direction"] = str(params["binding_direction"])
            if updates:
                store.set_meta(**updates)
            return {"project_id": project_id, "meta": store.get_meta()}

        if method == "delete_project":
            import shutil

            project_id = str(params["project_id"]).strip()
            if not project_id or "/" in project_id or "\\" in project_id or project_id in (".", ".."):
                raise ValueError("無効なプロジェクトIDです。")
            target_dir = (self.projects_root / project_id).resolve()
            root_resolved = self.projects_root.resolve()
            if root_resolved not in target_dir.parents:
                raise ValueError("プロジェクトディレクトリの検証に失敗しました。")
            if target_dir.exists():
                shutil.rmtree(target_dir)
            return {"ok": True, "project_id": project_id}

        if method == "mark_page_reviewed":
            project_id = str(params["project_id"])
            page_id = str(params["page_id"])
            store = self._store(project_id)
            if not store.get_page(page_id):
                raise ValueError(f"ページが見つかりません: {page_id}")
            store.update_page(page_id, needs_review=0, review_reasons_json="[]")
            return {"page": store.get_page(page_id)}

        if method == "delete_page":
            project_id = str(params["project_id"])
            page_id = str(params["page_id"])
            store = self._store(project_id)
            if not store.delete_page(page_id):
                raise ValueError(f"ページが見つかりません: {page_id}")
            return {"ok": True, "pages": store.list_pages()}

        if method == "run_ocr_batch":
            import cv2
            from .hybrid_ocr import recognize_page, release_ocr_models

            project_id = str(params["project_id"])
            force = bool(params.get("force", params.get("force_re_ocr", False)))
            ocr_engine = str(params.get("ocr_engine") or "best")
            normalize_variants = bool(params.get("normalize_variants", False))
            store = self._store(project_id)
            meta = store.get_meta()
            pages = store.list_pages()
            total = len(pages)
            writing_mode = str(meta.get("writing_mode", "horizontal"))
            processed = 0

            try:
                for i, p in enumerate(pages, start=1):
                    cached_ocr = p.get("ocr")
                    cache_ok = (
                        not force
                        and cached_ocr is not None
                        and str(cached_ocr.get("engine_used") or "vision") == ocr_engine
                        and bool(cached_ocr.get("normalize_variants", False)) == normalize_variants
                    )
                    if cache_ok:
                        emit({
                            "event": "ocr_progress",
                            "project_id": project_id,
                            "page_id": p["id"],
                            "done": i,
                            "total": total,
                            "cached": True,
                        })
                        continue

                    rpath = p.get("rendered_path")
                    if not rpath or not Path(rpath).is_file():
                        self.dispatch(
                            "replay_page",
                            {
                                "project_id": project_id,
                                "page_id": p["id"],
                                "overrides": p.get("overrides") or {},
                                "re_ocr": False,
                            },
                            emit,
                        )
                        p = store.get_page(p["id"]) or p
                        rpath = p["rendered_path"]

                    import numpy as np

                    raw_bytes = np.fromfile(str(rpath), dtype=np.uint8)
                    img = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR if p["is_color"] else cv2.IMREAD_GRAYSCALE)
                    ocr_obj = recognize_page(
                        img,
                        writing_mode=writing_mode,
                        ocr_engine=ocr_engine,
                        normalize_variants=normalize_variants,
                    )
                    del img
                    store.update_page(p["id"], ocr_json=json.dumps(ocr_obj.to_dict(), ensure_ascii=False))
                    processed += 1
                    emit({
                        "event": "ocr_progress",
                        "project_id": project_id,
                        "page_id": p["id"],
                        "done": i,
                        "total": total,
                        "cached": False,
                    })
                    if i % 20 == 0:
                        gc.collect()
                        mem_mb = current_phys_footprint_mb()
                        if mem_mb > MEMORY_LIMIT_MB:
                            release_ocr_models()
                            emit({"event": "memory_high", "phys_footprint_mb": mem_mb})
            finally:
                release_ocr_models()

            return {
                "project_id": project_id,
                "total_pages": total,
                "ocr_processed": processed,
                "ocr_engine": ocr_engine,
                "normalize_variants": normalize_variants,
                "phys_footprint_mb": current_phys_footprint_mb(),
            }

        if method == "export_book":
            import cv2
            import numpy as np
            from .cjk_pdf_exporter import PdfPageInput, export_cjk_searchable_pdf
            from .hybrid_ocr import recognize_page, release_ocr_models
            from .markdown_exporter import export_book_markdown
            from .vision_ocr import OcrPageResult

            project_id = str(params["project_id"])
            export_md = bool(params.get("export_markdown", True))
            auto_slim = bool(params.get("auto_slim", False))
            include_outlines = bool(params.get("include_outlines", True))
            ocr_engine = str(params.get("ocr_engine") or "best")
            normalize_variants = bool(params.get("normalize_variants", False))
            force_re_ocr = bool(params.get("force_re_ocr", False))
            store = self._store(project_id)
            meta = store.get_meta()
            pages = store.list_pages()
            if not pages:
                raise ValueError("書き出すページがありません。")

            title = str(params.get("title") or meta.get("title") or project_id)
            writing_mode = str(meta.get("writing_mode", "horizontal"))
            binding_direction = str(meta.get("binding_direction", "l2r"))
            target_dpi = float(meta.get("target_dpi", 300.0))

            pdf_inputs: list[PdfPageInput] = []
            ocr_list: list[OcrPageResult] = []
            total = len(pages)
            try:
                for i, p in enumerate(pages, start=1):
                    rpath = p.get("rendered_path")
                    if not rpath or not Path(rpath).is_file():
                        # Re-render on the fly if previously slimmed
                        self.dispatch(
                            "replay_page",
                            {
                                "project_id": project_id,
                                "page_id": p["id"],
                                "overrides": p.get("overrides") or {},
                                "re_ocr": False,
                            },
                            emit,
                        )
                        p = store.get_page(p["id"]) or p
                        rpath = p["rendered_path"]

                    cached_ocr = p.get("ocr")
                    cache_ok = (
                        not force_re_ocr
                        and cached_ocr is not None
                        and str(cached_ocr.get("engine_used") or "vision") == ocr_engine
                        and bool(cached_ocr.get("normalize_variants", False)) == normalize_variants
                    )
                    if cache_ok:
                        ocr_obj = OcrPageResult.from_dict(cached_ocr)
                        cached = True
                    else:
                        raw_bytes = np.fromfile(str(rpath), dtype=np.uint8)
                        img = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR if p["is_color"] else cv2.IMREAD_GRAYSCALE)
                        ocr_obj = recognize_page(
                            img,
                            writing_mode=writing_mode,
                            ocr_engine=ocr_engine,
                            normalize_variants=normalize_variants,
                        )
                        del img
                        store.update_page(p["id"], ocr_json=json.dumps(ocr_obj.to_dict(), ensure_ascii=False))
                        cached = False
                    emit({
                        "event": "ocr_progress",
                        "project_id": project_id,
                        "page_id": p["id"],
                        "done": i,
                        "total": total,
                        "cached": cached,
                        "ocr_engine": ocr_obj.engine_used,
                    })
                    ocr_list.append(ocr_obj)
                    pdf_inputs.append(
                        PdfPageInput(
                            image=None,
                            image_path=Path(str(rpath)),
                            is_color=bool(p["is_color"]),
                            ocr=ocr_obj,
                            dpi=target_dpi,
                        )
                    )
                    if i % 20 == 0:
                        gc.collect()
                        mem_mb = current_phys_footprint_mb()
                        if mem_mb > MEMORY_LIMIT_MB:
                            release_ocr_models()
                            emit({"event": "memory_high", "phys_footprint_mb": mem_mb})
            finally:
                release_ocr_models()

            safe_name = "".join(c for c in title if c not in '/\\:*?"<>|').strip() or project_id
            out_dir = Path(str(params["output_dir"])) if params.get("output_dir") else store.exports_dir
            pdf_path = out_dir / f"{safe_name}.pdf"
            pdf_res = export_cjk_searchable_pdf(
                pdf_inputs,
                pdf_path,
                title=title,
                binding_direction=binding_direction,
                include_outlines=include_outlines,
            )

            md_res = None
            if export_md:
                md_path = out_dir / f"{safe_name}.md"
                md_res = export_book_markdown(ocr_list, md_path, title=title)

            slim_res = store.slim_project() if auto_slim else None
            result = {"pdf": pdf_res, "markdown": md_res, "slim": slim_res}
            emit({"event": "export_done", "project_id": project_id, **result})
            return result

        if method == "slim_project":
            store = self._store(str(params["project_id"]))
            return store.slim_project()

        raise ValueError(f"未知のメソッドです: {method}")


def _serve_connections(server: socket.socket, handler: BookEngineHandler) -> None:
    while True:
        conn, _ = server.accept()
        with conn:
            rfile = conn.makefile("r", encoding="utf-8")
            wfile = conn.makefile("w", encoding="utf-8")
            disconnected = False

            def _emit(payload: dict[str, Any]) -> None:
                nonlocal disconnected
                if disconnected:
                    return
                try:
                    wfile.write(json.dumps(payload, ensure_ascii=False) + "\n")
                    wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    disconnected = True

            try:
                for line in rfile:
                    line = line.strip()
                    if not line:
                        continue
                    req_id = None
                    try:
                        req = json.loads(line)
                        req_id = req.get("id")
                        method = str(req.get("method") or "")
                        params = req.get("params") or {}
                        if method == "shutdown":
                            _emit({"id": req_id, "ok": True, "result": {"bye": True}})
                            return
                        res = handler.dispatch(method, params, _emit)
                        _emit({"id": req_id, "ok": True, "result": res})
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        disconnected = True
                        break
                    except Exception as exc:
                        _emit({"id": req_id, "ok": False, "error": str(exc)})
                    if disconnected:
                        break
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            finally:
                try:
                    rfile.close()
                except OSError:
                    pass
                try:
                    wfile.close()
                except OSError:
                    pass


def serve_unix_socket(sock_path: Path, projects_root: Path = DEFAULT_PROJECTS_ROOT) -> None:
    if not hasattr(socket, "AF_UNIX"):
        raise RuntimeError("AF_UNIX sockets are not supported on this platform. Use --host/--port instead.")
    sock_path = Path(sock_path)
    sock_path.parent.mkdir(parents=True, exist_ok=True)
    if sock_path.exists():
        sock_path.unlink()

    handler = BookEngineHandler(projects_root=projects_root)
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(str(sock_path))
    server.listen(8)
    print(f"[book-pdf-studio-engine] listening on {sock_path}", flush=True)

    try:
        _serve_connections(server, handler)
    finally:
        server.close()
        if sock_path.exists():
            sock_path.unlink(missing_ok=True)


def serve_tcp(host: str, port: int, projects_root: Path = DEFAULT_PROJECTS_ROOT) -> None:
    handler = BookEngineHandler(projects_root=projects_root)
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((host, port))
    server.listen(8)
    bound_host, bound_port = server.getsockname()[:2]
    print(f"[book-pdf-studio-engine] listening on {bound_host}:{bound_port}", flush=True)

    try:
        _serve_connections(server, handler)
    finally:
        server.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Scan It! IPC Engine")
    parser.add_argument("--socket", type=Path, default=None)
    parser.add_argument("--host", type=str, default=None)
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--projects-root", type=Path, default=DEFAULT_PROJECTS_ROOT)
    args = parser.parse_args()
    if args.host or not hasattr(socket, "AF_UNIX"):
        serve_tcp(args.host or "127.0.0.1", int(args.port), args.projects_root)
    else:
        serve_unix_socket(args.socket or Path("/tmp/book_pdf_studio.sock"), args.projects_root)


if __name__ == "__main__":
    main()
