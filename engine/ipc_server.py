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
    """Write an upright oriented source JPEG when rotation_deg != 0 so CurveEditorCanvas
    always displays upright book coordinates; reuse staged_path when rotation_deg == 0."""
    deg = int(rotation_deg) % 360
    oriented_path = store.oriented_dir / f"{page['id']}.jpg"
    if deg == 0:
        if oriented_path.exists():
            oriented_path.unlink(missing_ok=True)
        return str(page["staged_path"])
    from .uvdoc_dewarper import rotate_image_cw

    oriented_bgr = rotate_image_cw(src_bgr, deg)
    _write_jpeg(oriented_path, oriented_bgr, 94)
    return str(oriented_path)


def _load_split_source(page: dict[str, Any], binding_direction: str) -> tuple[np.ndarray, str]:
    from .image_io import load_image_bgr

    bgr = load_image_bgr(Path(page["staged_path"]))
    split_side = page.get("split_side", "single")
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
            from .image_io import collect_and_sort_photos, stage_zero_copy

            raw_paths = [Path(p) for p in (params.get("paths") or [])]
            metas = collect_and_sort_photos(raw_paths)
            if not metas:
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

            store.set_meta(
                project_id=project_id,
                title=title,
                writing_mode=writing_mode,
                binding_direction=binding_direction,
                layout=layout,
                page_size_preset=page_size_preset,
                target_dpi=target_dpi,
                focal_length_norm=focal_norm,
                created_at=time.time(),
                slimmed=False,
            )

            staged = stage_zero_copy([m.path for m in metas], store.staged_dir)
            page_idx = 0
            for meta_obj, staged_p in zip(metas, staged):
                if layout == "spread":
                    store.add_page(
                        page_index=page_idx,
                        source_path=str(meta_obj.path),
                        staged_path=str(staged_p),
                        split_side="spread_first",
                        binding_side="left" if binding_direction == "r2l" else "right",
                    )
                    page_idx += 1
                    store.add_page(
                        page_index=page_idx,
                        source_path=str(meta_obj.path),
                        staged_path=str(staged_p),
                        split_side="spread_second",
                        binding_side="right" if binding_direction == "r2l" else "left",
                    )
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
            }

        if method == "get_project":
            store = self._store(str(params["project_id"]))
            return {
                "project_id": str(params["project_id"]),
                "meta": store.get_meta(),
                "pages": store.list_pages(only_needs_review=bool(params.get("only_needs_review", False))),
            }

        if method == "run_batch":
            import numpy as np
            from .anomaly_detector import evaluate_page_anomaly
            from .page_pipeline import PageProcessConfig, process_single_page, resolve_target_canvas_px

            project_id = str(params["project_id"])
            run_ocr = bool(params.get("run_ocr", False))
            force = bool(params.get("force", False))
            store = self._store(project_id)
            meta = store.get_meta()
            pages = store.list_pages()
            total = len(pages)

            writing_mode = str(meta.get("writing_mode", "horizontal"))
            binding_direction = str(meta.get("binding_direction", "l2r"))
            target_dpi = float(meta.get("target_dpi", 300.0))
            preset = str(meta.get("page_size_preset", "auto"))
            focal_norm = float(meta.get("focal_length_norm", 1.3))

            fixed_canvas: Optional[tuple[int, int]] = None
            if preset != "auto":
                fixed_canvas = resolve_target_canvas_px(preset, target_dpi, (1748, 2480))

            last_good_six_pts: Optional[list[list[float]]] = None
            sharpness_history: list[float] = []
            ink_history: list[float] = []

            for i, page in enumerate(pages, start=1):
                if not force and page["status"] == "done" and page.get("rendered_path") and Path(page["rendered_path"]).is_file():
                    if page.get("sharpness_score"):
                        sharpness_history.append(float(page["sharpness_score"]))
                    emit({"event": "page_done", "project_id": project_id, "done": i, "total": total, "page": page})
                    continue

                src_bgr, b_side = _load_split_source(page, binding_direction)
                cfg = PageProcessConfig(
                    writing_mode=writing_mode,
                    binding_side=b_side,
                    tone_mode="auto",
                    target_dpi=target_dpi,
                    page_size_preset=preset,
                    fixed_canvas_px=fixed_canvas,
                    focal_length=focal_norm,
                )
                res = process_single_page(
                    src_bgr,
                    cfg,
                    manual_overrides=page.get("overrides"),
                    neighbor_six_points=last_good_six_pts,
                )

                if fixed_canvas is None:
                    fixed_canvas = (res.image.shape[1], res.image.shape[0])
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
                    ocr_json=json.dumps(ocr_obj.to_dict(), ensure_ascii=False) if ocr_obj else None,
                )

                updated = store.get_page(page["id"])
                emit({"event": "page_done", "project_id": project_id, "done": i, "total": total, "page": updated})

                # Memory hygiene every 20 pages on 8GB M1 Mac
                if i % 20 == 0:
                    gc.collect()
                    mem_mb = current_phys_footprint_mb()
                    if mem_mb > MEMORY_LIMIT_MB:
                        emit({"event": "memory_high", "phys_footprint_mb": mem_mb})

            return {
                "project_id": project_id,
                "total_pages": total,
                "needs_review_count": len(store.list_pages(only_needs_review=True)),
                "phys_footprint_mb": current_phys_footprint_mb(),
            }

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

            src_bgr, b_side = _load_split_source(page, binding_direction)
            cfg = PageProcessConfig(
                writing_mode=writing_mode,
                binding_side=b_side,
                tone_mode=str(overrides.get("tone_mode") or "auto"),
                target_dpi=target_dpi,
                page_size_preset=preset,
                focal_length=float(meta.get("focal_length_norm", 1.3)),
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
            store.update_page(
                page_id,
                source_path=str(new_source),
                staged_path=str(staged),
                split_side="single",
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
