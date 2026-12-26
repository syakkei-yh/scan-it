"""Comprehensive tests for 10-point spread geometry, ProjectStore migration, and IPC spread RPCs.

Runnable with:
    .venv/bin/python tests/test_spread_geometry.py
"""
from __future__ import annotations

import json
import sqlite3
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from engine.aglaia_plugins.physical_paper_detector import detect_spread_ten_points
from engine.image_io import collect_and_sort_photos_with_skipped, load_image_bgr
from engine.ipc_server import BookEngineHandler, _materialize_oriented_source
from engine.page_pipeline import (
    PageProcessConfig,
    extract_calibration_prior,
    process_spread_ten_points,
)
from engine.project_store import ProjectStore

REAL_SPREAD_SAMPLE = Path("/Users/yuichirouhirano/Desktop/otya scan/toefl5600/IMG_5680.HEIC")


def _make_synthetic_spread(width: int = 2000, height: int = 1400) -> np.ndarray:
    """Create a realistic curved 2-page book spread on a dark desk with gutter text."""
    # Dark desk background
    canvas = np.full((height, width, 3), (38, 36, 34), dtype=np.uint8)

    # Book paper region with margin around desk
    x0, x1 = int(width * 0.08), int(width * 0.92)
    y0, y1 = int(height * 0.08), int(height * 0.92)
    pw, ph = x1 - x0, y1 - y0
    mid = pw // 2

    pil = Image.new("RGB", (pw, ph), (244, 240, 232))
    draw = ImageDraw.Draw(pil)

    # Draw horizontal text-like dark bars across both left and right pages,
    # including close to the center gutter so gutter preservation is verifiable.
    for row in range(18):
        y = 70 + row * 56
        # Left page lines (from outer margin right up near the gutter)
        draw.rectangle([70, y, mid - 26, y + 18], fill=(28, 28, 28))
        # Right page lines (starting close to the gutter)
        draw.rectangle([mid + 26, y, pw - 70, y + 18], fill=(28, 28, 28))

    # Add a small colored accent box on the left page so left != right
    draw.rectangle([120, ph - 260, 420, ph - 100], fill=(220, 70, 60), outline=(40, 40, 40), width=4)

    paper_bgr = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR).astype(np.float32)

    # Apply V-shaped spine shadow in the center of the spread
    xs = np.linspace(0.0, 1.0, pw, dtype=np.float32)
    dist_center = np.abs(xs - 0.5)
    spine_shade = 0.52 + 0.48 * np.clip(dist_center / 0.14, 0.0, 1.0)
    paper_bgr *= spine_shade[None, :, None]
    paper_bgr = np.clip(paper_bgr, 0, 255).astype(np.uint8)

    canvas[y0:y1, x0:x1] = paper_bgr
    return canvas


def _save_jpeg(path: Path, bgr: np.ndarray) -> None:
    ok, enc = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
    assert ok
    path.write_bytes(enc.tobytes())


def test_collect_skips_corrupted_bplist_heic() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        spread = _make_synthetic_spread(1200, 840)
        _save_jpeg(d / "01_good.jpg", spread)
        _save_jpeg(d / "02_good.jpg", spread)

        # 135-byte macOS Photos/iCloud placeholder bplist stub with .heic extension
        bplist_stub = b"bplist00" + (b"\x00" * (135 - 8))
        assert len(bplist_stub) == 135
        bad_heic = d / "03_placeholder.heic"
        bad_heic.write_bytes(bplist_stub)

        valid, skipped = collect_and_sort_photos_with_skipped([d])
        assert len(valid) == 2, f"expected 2 valid photos, got {len(valid)}"
        assert len(skipped) == 1, f"expected 1 skipped photo, got {len(skipped)}"
        assert skipped[0].name == "03_placeholder.heic"
    print("[PASS] test_collect_skips_corrupted_bplist_heic")


def test_detect_and_process_spread_ten_points_synthetic() -> None:
    spread = _make_synthetic_spread(2000, 1400)
    ten_pts, conf = detect_spread_ten_points(spread)
    assert len(ten_pts) == 10, f"expected 10 points, got {len(ten_pts)}"
    assert 0.0 <= float(conf) <= 1.0

    # Check coordinates are normalized and monotonically ordered along top and bottom
    for pt in ten_pts:
        assert 0.0 <= pt[0] <= 1.0 and 0.0 <= pt[1] <= 1.0, f"point out of [0,1]: {pt}"
    top_xs = [ten_pts[i][0] for i in range(5)]
    bot_xs = [ten_pts[i][0] for i in range(5, 10)]
    assert top_xs == sorted(top_xs), f"top X not sorted: {top_xs}"
    assert bot_xs == sorted(bot_xs), f"bottom X not sorted: {bot_xs}"
    assert 0.35 <= ten_pts[2][0] <= 0.65, f"spine top X out of range: {ten_pts[2][0]}"
    assert 0.35 <= ten_pts[7][0] <= 0.65, f"spine bot X out of range: {ten_pts[7][0]}"

    cfg = PageProcessConfig(writing_mode="horizontal", tone_mode="auto", remove_fingers=True)
    res_l, res_r = process_spread_ten_points(spread, ten_pts, cfg, binding_direction="l2r")
    assert res_l.image.size > 0 and res_r.image.size > 0
    assert res_l.ink_density > 0.01 and res_r.ink_density > 0.01

    # Verify r2l swaps page order (left page has red box -> is_color=True)
    res_r2l_1, res_r2l_2 = process_spread_ten_points(spread, ten_pts, cfg, binding_direction="r2l")
    assert res_r2l_1.image.size > 0 and res_r2l_2.image.size > 0
    assert res_l.is_color == res_r2l_2.is_color

    prior = extract_calibration_prior(ten_pts, None, "auto", True)
    assert isinstance(prior, dict) and len(prior) > 0
    # Re-detect with prior
    ten_pts_prior, _ = detect_spread_ten_points(spread, book_prior=prior)
    assert len(ten_pts_prior) == 10
    print("[PASS] test_detect_and_process_spread_ten_points_synthetic")


def test_detect_and_process_real_img_5680() -> None:
    if not REAL_SPREAD_SAMPLE.is_file():
        print(f"[SKIP] test_detect_and_process_real_img_5680 (sample not found at {REAL_SPREAD_SAMPLE})")
        return

    spread_bgr = load_image_bgr(REAL_SPREAD_SAMPLE)
    h, w = spread_bgr.shape[:2]
    assert w > h, f"expected landscape spread, got {w}x{h}"

    ten_pts, conf = detect_spread_ten_points(spread_bgr)
    assert len(ten_pts) == 10
    assert 0.35 <= ten_pts[2][0] <= 0.65
    assert 0.35 <= ten_pts[7][0] <= 0.65

    cfg = PageProcessConfig(writing_mode="horizontal", tone_mode="auto", remove_fingers=True)
    res1, res2 = process_spread_ten_points(spread_bgr, ten_pts, cfg, binding_direction="l2r")
    assert res1.image.shape[0] > 400 and res1.image.shape[1] > 300
    assert res2.image.shape[0] > 400 and res2.image.shape[1] > 300
    assert res1.ink_density > 0.005 and res2.ink_density > 0.005
    print(f"[PASS] test_detect_and_process_real_img_5680 (conf={conf:.2f}, ink1={res1.ink_density:.4f}, ink2={res2.ink_density:.4f})")


def test_project_store_migration_and_fields() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        pdir = Path(tmp) / "legacy_proj"
        pdir.mkdir(parents=True, exist_ok=True)
        db_path = pdir / "project.db"

        # Create a legacy pages table without ten_points_json / paired_page_id / spread_source_path
        conn = sqlite3.connect(str(db_path))
        conn.executescript(
            """
            CREATE TABLE project_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE pages (
                id TEXT PRIMARY KEY,
                page_index INTEGER NOT NULL,
                source_path TEXT NOT NULL,
                staged_path TEXT NOT NULL,
                split_side TEXT NOT NULL DEFAULT 'single',
                binding_side TEXT NOT NULL DEFAULT 'auto',
                status TEXT NOT NULL DEFAULT 'pending',
                rendered_path TEXT,
                thumb_path TEXT,
                is_color INTEGER NOT NULL DEFAULT 0,
                dewarp_mode TEXT,
                curvature_score REAL DEFAULT 0.0,
                sharpness_score REAL DEFAULT 0.0,
                needs_review INTEGER NOT NULL DEFAULT 0,
                review_reasons_json TEXT NOT NULL DEFAULT '[]',
                six_points_json TEXT NOT NULL DEFAULT '[]',
                overrides_json TEXT NOT NULL DEFAULT '{}',
                ocr_json TEXT,
                updated_at REAL NOT NULL
            );
            """
        )
        conn.close()

        store = ProjectStore(pdir)
        p1 = store.add_page(
            page_index=0,
            source_path="/tmp/s.jpg",
            staged_path="/tmp/staged_s.jpg",
            split_side="spread_first",
            binding_side="right",
        )
        p2 = store.add_page(
            page_index=1,
            source_path="/tmp/s.jpg",
            staged_path="/tmp/staged_s.jpg",
            split_side="spread_second",
            binding_side="left",
            paired_page_id=p1,
        )
        p3 = store.add_page(
            page_index=2,
            source_path="/tmp/single.jpg",
            staged_path="/tmp/staged_single.jpg",
            split_side="single",
            binding_side="auto",
        )
        sample_ten = [[0.1 * i, 0.1] for i in range(5)] + [[0.1 * i, 0.9] for i in range(5)]
        store.update_page(p1, paired_page_id=p2, ten_points_json=json.dumps(sample_ten))

        got1 = store.get_page(p1)
        got2 = store.get_page(p2)
        got3 = store.get_page(p3)
        assert got1 is not None and got2 is not None and got3 is not None
        assert got1["paired_page_id"] == p2
        assert got2["paired_page_id"] == p1
        assert got1["ten_points_norm"] == sample_ten
        assert got2["ten_points_norm"] == []
        assert got1["spread_source_path"] == "/tmp/staged_s.jpg"
        assert got2["spread_source_path"] == "/tmp/staged_s.jpg"
        assert got3["spread_source_path"] is None
    print("[PASS] test_project_store_migration_and_fields")


def test_ipc_calibrate_create_batch_resilience_and_replay_spread() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        inputs_dir = root / "inputs"
        projects_root = root / "projects"
        inputs_dir.mkdir()

        spread = _make_synthetic_spread(1600, 1120)
        p_cover = inputs_dir / "01_cover.jpg"
        p_s1 = inputs_dir / "02_spread1.jpg"
        p_s2 = inputs_dir / "03_spread2.jpg"
        _save_jpeg(p_cover, spread)
        _save_jpeg(p_s1, spread)
        _save_jpeg(p_s2, spread)
        # Also drop a corrupted .heic stub into the input folder
        (inputs_dir / "04_corrupt.heic").write_bytes(b"bplist00" + b"\x00" * 127)

        handler = BookEngineHandler(projects_root=projects_root)
        events: list[dict] = []

        # 1. calibrate_preview (spread, default sample_index picks index 1 when len >= 3)
        cal = handler.dispatch(
            "calibrate_preview",
            {
                "paths": [str(inputs_dir)],
                "layout": "spread",
                "writing_mode": "horizontal",
                "binding_direction": "l2r",
                "book_profile": "reference",
                "remove_fingers": True,
                "tone_mode": "auto",
            },
            events.append,
        )
        assert cal["layout"] == "spread"
        assert cal["photo_count"] == 3
        assert cal["sample_index"] == 1
        assert len(cal["ten_points_norm"]) == 10
        assert len(cal["preview_paths"]) == 2
        assert Path(cal["source_image_path"]).is_file()
        assert all(Path(p).is_file() for p in cal["preview_paths"])
        assert isinstance(cal["calibration_prior"], dict)

        # 2. calibrate_preview (single mode)
        cal_single = handler.dispatch(
            "calibrate_preview",
            {
                "paths": [str(p_s1)],
                "layout": "single",
                "writing_mode": "horizontal",
                "tone_mode": "gray",
                "remove_fingers": False,
                "sample_index": 0,
            },
            events.append,
        )
        assert cal_single["layout"] == "single"
        assert len(cal_single["preview_paths"]) == 1
        assert len(cal_single["six_points_norm"]) == 6
        assert Path(cal_single["preview_paths"][0]).is_file()

        # 3. create_project with spread layout + calibration
        created = handler.dispatch(
            "create_project",
            {
                "paths": [str(p_s1), str(p_s2)],
                "title": "テスト見開き書籍",
                "writing_mode": "horizontal",
                "binding_direction": "l2r",
                "layout": "spread",
                "book_profile": "reference",
                "tone_mode": "auto",
                "remove_fingers": True,
                "calibration": {
                    "calibration_prior": cal["calibration_prior"],
                    "tone_mode": "auto",
                    "remove_fingers": True,
                },
            },
            events.append,
        )
        pid = created["project_id"]
        pages = created["pages"]
        assert len(pages) == 4
        assert pages[0]["paired_page_id"] == pages[1]["id"]
        assert pages[1]["paired_page_id"] == pages[0]["id"]
        assert pages[2]["paired_page_id"] == pages[3]["id"]
        assert pages[3]["paired_page_id"] == pages[2]["id"]
        assert pages[0]["spread_source_path"] == pages[0]["staged_path"]
        assert created["meta"]["book_profile"] == "reference"
        assert "calibration_json" in created["meta"]

        # Verify _materialize_oriented_source bug fix: for split_side != 'single',
        # always write oriented_dir/{page_id}.jpg even when rotation_deg == 0
        store = ProjectStore(projects_root / pid)
        half_bgr = spread[:, : spread.shape[1] // 2]
        mat_path = _materialize_oriented_source(store, pages[0], half_bgr, rotation_deg=0)
        assert mat_path != pages[0]["staged_path"], "spread page must not reuse unsplit staged_path for oriented_source_path"
        assert Path(mat_path).is_file()

        # Corrupt the 2nd spread's staged file to verify batch resilience
        Path(pages[2]["staged_path"]).write_bytes(b"corrupted_not_an_image")

        # 4. run_batch
        events.clear()
        batch_res = handler.dispatch(
            "run_batch",
            {"project_id": pid, "run_ocr": False, "force": True},
            events.append,
        )
        assert batch_res["total_pages"] == 4
        assert batch_res["error_count"] == 2
        page_done_events = [e for e in events if e.get("event") == "page_done"]
        assert len(page_done_events) == 4

        after = store.list_pages()
        assert after[0]["status"] == "done" and after[1]["status"] == "done"
        assert len(after[0]["ten_points_norm"]) == 10
        assert after[0]["ten_points_norm"] == after[1]["ten_points_norm"]
        assert Path(after[0]["rendered_path"]).is_file()
        assert Path(after[1]["rendered_path"]).is_file()
        assert after[2]["status"] == "error" and after[2]["needs_review"] is True
        assert after[3]["status"] == "error" and after[3]["needs_review"] is True

        # 5. replay_spread on first spread pair
        tweaked_ten = [
            [0.09, 0.09], [0.29, 0.09], [0.50, 0.09], [0.71, 0.09], [0.91, 0.09],
            [0.09, 0.91], [0.29, 0.91], [0.50, 0.91], [0.71, 0.91], [0.91, 0.91],
        ]
        replayed = handler.dispatch(
            "replay_spread",
            {
                "project_id": pid,
                "page_id": after[1]["id"],  # pass second page to verify sibling lookup works both ways
                "ten_points_norm": tweaked_ten,
                "tone_mode": "gray",
                "remove_fingers": False,
                "re_ocr": False,
            },
            events.append,
        )
        assert len(replayed["pages"]) == 2
        assert replayed["ten_points_norm"] == tweaked_ten
        for rp in replayed["pages"]:
            assert rp["status"] == "done"
            assert rp["needs_review"] is False
            assert rp["ten_points_norm"] == tweaked_ten
            assert Path(rp["rendered_path"]).is_file()
            assert Path(rp["thumb_path"]).is_file()

    print("[PASS] test_ipc_calibrate_create_batch_resilience_and_replay_spread")


if __name__ == "__main__":
    test_collect_skips_corrupted_bplist_heic()
    test_detect_and_process_spread_ten_points_synthetic()
    test_detect_and_process_real_img_5680()
    test_project_store_migration_and_fields()
    test_ipc_calibrate_create_batch_resilience_and_replay_spread()
    print("\nALL SPREAD GEOMETRY & IPC TESTS PASSED!")
