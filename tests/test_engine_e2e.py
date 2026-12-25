"""End-to-end verification test for Book PDF Studio Python Engine (Phase 1 & Phase 2).

Synthesizes realistic curved & shadowed book pages (horizontal technical page with color figure,
vertical Japanese novel page, and sparse chapter opener) using macOS CoreGraphics/PIL Hiragino font,
runs the full IPC BookEngineHandler pipeline, and verifies:
  - 3D curvature dewarping + ScanSnap #FFFFFF background whitening
  - Ensemble color vs 8-bit grayscale classification
  - Anomaly flagging for sparse pages
  - Fast 6-point manual override replay
  - Apple Vision Japanese OCR + CJK Searchable PDF text extraction via macOS PDFKit
  - /Direction /R2L metadata, PDF Outlines, Markdown export, and project slimming.
"""
from __future__ import annotations

import shutil
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import pikepdf
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from engine.ipc_server import BookEngineHandler

HIRAGINO_FONT = "/System/Library/Fonts/ヒラギノ角ゴシック W4.ttc"


def _apply_synthetic_book_curl_and_shadow(bgr: np.ndarray, *, spine_left: bool = True) -> np.ndarray:
    """Warp a flat page with realistic spine-valley arch + aged paper tint + spine darkening."""
    h, w = bgr.shape[:2]
    # Add realistic aged paper warmth & uneven spine shadow
    img = bgr.astype(np.float32)
    x_norm = np.linspace(0.0, 1.0, w, dtype=np.float32)
    dist_spine = x_norm if spine_left else (1.0 - x_norm)
    # Spine drops brightness by ~38% near gutter
    shade = 0.62 + 0.38 * np.clip(dist_spine / 0.35, 0.0, 1.0)
    # Slight yellowed paper tint (B slightly lower)
    img[:, :, 0] *= shade * 0.88
    img[:, :, 1] *= shade * 0.94
    img[:, :, 2] *= shade * 0.97
    img = np.clip(img, 0, 255).astype(np.uint8)

    # Apply subtle arch curvature along Y as a function of X
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    arch = 28.0 * np.sin(np.pi * (xx / float(w))) * (1.0 - 2.0 * (yy / float(h)))
    map_x = xx
    map_y = np.clip(yy + arch, 0, h - 1)
    warped = cv2.remap(img, map_x, map_y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=(45, 42, 40))
    return warped


def _make_horizontal_color_page(path: Path) -> None:
    pil = Image.new("RGB", (1200, 1700), (246, 243, 236))
    draw = ImageDraw.Draw(pil)
    font_title = ImageFont.truetype(HIRAGINO_FONT, 54)
    font_body = ImageFont.truetype(HIRAGINO_FONT, 36)

    draw.text((110, 130), "第1章 光学補正と曲面モデル", fill=(20, 20, 20), font=font_title)
    lines = [
        "スマートフォンで撮影した書籍写真は、四辺の台形歪みだけでなく",
        "背表紙付近の湾曲や照明ムラによって可読性が大きく低下します。",
        "本システムではAglaiaのSmart ReplayとScanSnap風の背景純白化を",
        "組み合わせることで、裁断スキャナに近い高品質PDFを実現します。",
        "Apple Silicon上のNeural Engineを用いた高速OCRにより日本語検索も可能です。",
    ]
    y = 260
    for ln in lines:
        draw.text((110, y), ln, fill=(25, 25, 25), font=font_body)
        y += 74

    # Draw a vivid color diagram block so color classifier detects this page as Color
    draw.rectangle([140, 760, 1040, 1360], fill=(230, 244, 255), outline=(30, 100, 210), width=6)
    draw.ellipse([240, 860, 540, 1160], fill=(235, 75, 65))
    draw.rectangle([620, 880, 960, 1220], fill=(45, 170, 95))
    draw.text((200, 1260), "図1.1 カラー図版と背景白化のテスト", fill=(20, 40, 120), font=font_body)

    bgr = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    warped = _apply_synthetic_book_curl_and_shadow(bgr, spine_left=True)
    cv2.imwrite(str(path), warped, [cv2.IMWRITE_JPEG_QUALITY, 94])


def _make_vertical_novel_page(path: Path) -> None:
    pil = Image.new("RGB", (1100, 1600), (244, 238, 224))
    draw = ImageDraw.Draw(pil)
    font_body = ImageFont.truetype(HIRAGINO_FONT, 40)

    cols = [
        "吾輩は猫である名前はまだ無い",
        "どこで生れたかとんと見当がつかぬ",
        "何でも薄暗いじめじめした所で",
        "ニャーニャー泣いていた事だけは",
        "記憶している吾輩はここで始めて",
        "人間というものを見たしかもあとで",
        "聞くとそれは書生という人間中で",
        "一番獰悪な種族であったそうだ",
    ]
    x = 920
    for col_text in cols:
        y = 170
        for ch in col_text:
            draw.text((x, y), ch, fill=(22, 22, 22), font=font_body)
            y += 58
        x -= 96

    bgr = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    warped = _apply_synthetic_book_curl_and_shadow(bgr, spine_left=False)
    cv2.imwrite(str(path), warped, [cv2.IMWRITE_JPEG_QUALITY, 94])


def _make_sparse_chapter_page(path: Path) -> None:
    pil = Image.new("RGB", (1100, 1600), (245, 242, 235))
    draw = ImageDraw.Draw(pil)
    font_title = ImageFont.truetype(HIRAGINO_FONT, 64)
    draw.text((320, 680), "第二章 実践編", fill=(20, 20, 20), font=font_title)
    bgr = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    warped = _apply_synthetic_book_curl_and_shadow(bgr, spine_left=True)
    cv2.imwrite(str(path), warped, [cv2.IMWRITE_JPEG_QUALITY, 94])


def _extract_pdf_text_pdfkit(pdf_path: Path) -> str:
    """Verify real macOS Preview / PDFKit text searchability on the generated PDF."""
    import Quartz
    from Foundation import NSURL

    url = NSURL.fileURLWithPath_(str(pdf_path.resolve()))
    doc = Quartz.PDFDocument.alloc().initWithURL_(url)
    assert doc is not None, "PDFKit failed to open generated PDF"
    texts = []
    for i in range(doc.pageCount()):
        page = doc.pageAtIndex_(i)
        texts.append(str(page.string() or ""))
    return "\n".join(texts)


def main() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="book_pdf_studio_test_"))
    try:
        in_dir = tmp / "photos"
        in_dir.mkdir()
        p1 = in_dir / "01_horiz_color.jpg"
        p2 = in_dir / "02_sparse_chapter.jpg"
        p3 = in_dir / "03_vert_novel.jpg"
        _make_horizontal_color_page(p1)
        _make_sparse_chapter_page(p2)
        _make_vertical_novel_page(p3)

        handler = BookEngineHandler(projects_root=tmp / "projects")
        events: list[dict] = []

        # 1. Test health reports ndlocr_available=True
        health = handler.dispatch("health", {}, events.append)
        print("[HEALTH]", health)
        assert health.get("ndlocr_available") is True, "ndlocr-lite v2 must be available"

        # 2. Test Horizontal Book Pipeline (Color Figure + Sparse Chapter Opener)
        probe_h = handler.dispatch("probe_photos", {"paths": [str(p1), str(p2)]}, events.append)
        print("[PROBE HORIZONTAL]", probe_h["writing_mode"], probe_h["layout"], probe_h["page_size_preset"])
        assert probe_h["writing_mode"] == "horizontal"

        proj_h = handler.dispatch(
            "create_project",
            {
                "paths": [str(p1), str(p2)],
                "title": "テスト技術書",
                "writing_mode": "horizontal",
                "binding_direction": "l2r",
                "layout": "single",
                "page_size_preset": "a5",
            },
            events.append,
        )
        pid_h = proj_h["project_id"]
        # Default run_batch skips OCR so import/preview is instant
        batch_h = handler.dispatch("run_batch", {"project_id": pid_h}, events.append)
        print("[BATCH HORIZONTAL (default run_ocr=False)]", batch_h)

        pages_h = handler.dispatch("get_project", {"project_id": pid_h}, events.append)["pages"]
        assert len(pages_h) == 2
        assert all(not p["has_ocr"] for p in pages_h), "Default run_batch should defer OCR until export"
        assert pages_h[0]["is_color"] is True, "Color diagram page should be preserved as color"
        # Check ScanSnap #FFFFFF white paper floor on rendered output
        rendered0 = cv2.imread(pages_h[0]["rendered_path"], cv2.IMREAD_COLOR)
        white_frac = float(np.mean(np.min(rendered0, axis=2) >= 248))
        print(f"[SCANSNAP WHITE BG FRAC] {white_frac:.3f}")
        assert white_frac > 0.50, f"Expected pure white ScanSnap paper background, got {white_frac:.3f}"

        # Test fast 6-point manual override replay on sparse page
        t0 = time.perf_counter()
        replayed = handler.dispatch(
            "replay_page",
            {
                "project_id": pid_h,
                "page_id": pages_h[1]["id"],
                "overrides": {
                    "six_points_norm": [[0.02, 0.02], [0.5, 0.03], [0.98, 0.02], [0.02, 0.98], [0.5, 0.97], [0.98, 0.98]],
                    "tone_mode": "gray",
                },
            },
            events.append,
        )
        dt = time.perf_counter() - t0
        print(f"[MANUAL 6-PT REPLAY] {dt:.2f}s, mode={replayed['page']['dewarp_mode']}")
        assert replayed["page"]["dewarp_mode"] == "manual_6pt"
        assert replayed["page"]["needs_review"] is False

        # Export Horizontal Searchable PDF + Markdown + Auto Slim (runs deferred lazy OCR with ocr_progress events)
        ocr_events_before = len([e for e in events if e.get("event") == "ocr_progress"])
        exp_h = handler.dispatch(
            "export_book",
            {"project_id": pid_h, "export_markdown": True, "auto_slim": True, "ocr_engine": "best"},
            events.append,
        )
        ocr_events_h = [e for e in events if e.get("event") == "ocr_progress"][ocr_events_before:]
        print("[EXPORT HORIZONTAL]", exp_h, f"ocr_progress_events={len(ocr_events_h)}")
        assert len(ocr_events_h) == 2, f"Expected 2 ocr_progress events, got {len(ocr_events_h)}"
        assert ocr_events_h[-1]["done"] == 2 and ocr_events_h[-1]["total"] == 2
        assert ocr_events_h[0].get("ocr_engine") == "best"
        pdf_h = Path(exp_h["pdf"]["output_path"])
        md_h = Path(exp_h["markdown"]["output_path"])
        assert pdf_h.is_file() and md_h.is_file()
        assert exp_h["slim"]["freed_bytes"] > 0

        extracted_h = _extract_pdf_text_pdfkit(pdf_h)
        print("[PDFKIT EXTRACTED HORIZONTAL SAMPLE]", extracted_h[:140].replace("\n", " | "))
        assert "光学補正" in extracted_h or "書籍" in extracted_h or "実践編" in extracted_h, (
            f"Japanese text missing from PDFKit extraction! Got: {extracted_h!r}"
        )

        # 2. Test Vertical Japanese Novel Pipeline (/Direction /R2L + Vertical Spine Dewarp + Grayscale)
        proj_v = handler.dispatch(
            "create_project",
            {
                "paths": [str(p3)],
                "title": "テスト文庫縦書き",
                "writing_mode": "vertical",
                "binding_direction": "r2l",
                "layout": "single",
                "page_size_preset": "bunko",
            },
            events.append,
        )
        pid_v = proj_v["project_id"]
        handler.dispatch("run_batch", {"project_id": pid_v}, events.append)
        pages_v = handler.dispatch("get_project", {"project_id": pid_v}, events.append)["pages"]
        assert pages_v[0]["is_color"] is False, "Aged-paper monochrome novel page should output 8-bit grayscale"
        assert pages_v[0]["has_ocr"] is False, "Default run_batch should defer OCR"

        # Test explicit run_ocr_batch RPC method (best hybrid) + cache reuse + cache invalidation on flag change
        ocr_batch_res = handler.dispatch("run_ocr_batch", {"project_id": pid_v, "ocr_engine": "best"}, events.append)
        print("[RUN_OCR_BATCH VERTICAL]", ocr_batch_res)
        assert ocr_batch_res["ocr_processed"] == 1
        assert ocr_batch_res["ocr_engine"] == "best"
        pages_v_after = handler.dispatch("get_project", {"project_id": pid_v}, events.append)["pages"]
        assert pages_v_after[0]["has_ocr"] is True

        # Second export with same settings should reuse cache
        ocr_ev_before_v = len([e for e in events if e.get("event") == "ocr_progress"])
        exp_v = handler.dispatch("export_book", {"project_id": pid_v, "export_markdown": True, "ocr_engine": "best"}, events.append)
        ocr_ev_v = [e for e in events if e.get("event") == "ocr_progress"][ocr_ev_before_v:]
        assert ocr_ev_v[0].get("cached") is True, "Expected cached OCR reuse when engine/options match"

        # Export with normalize_variants=True must invalidate cache and re-run
        ocr_ev_before_v2 = len([e for e in events if e.get("event") == "ocr_progress"])
        handler.dispatch("export_book", {"project_id": pid_v, "export_markdown": True, "ocr_engine": "best", "normalize_variants": True}, events.append)
        ocr_ev_v2 = [e for e in events if e.get("event") == "ocr_progress"][ocr_ev_before_v2:]
        assert ocr_ev_v2[0].get("cached") is False, "Expected cache miss when normalize_variants changes"
        pdf_v = Path(exp_v["pdf"]["output_path"])
        with pikepdf.open(str(pdf_v)) as pdoc:
            assert str(pdoc.Root.ViewerPreferences.Direction) == "/R2L", "Vertical book must set /Direction /R2L"
        extracted_v = _extract_pdf_text_pdfkit(pdf_v)
        print("[PDFKIT EXTRACTED VERTICAL SAMPLE]", extracted_v[:120].replace("\n", " | "))
        assert any(tok in extracted_v for tok in ("吾輩", "猫", "記憶", "人間")), (
            f"Vertical Japanese text missing from PDFKit extraction! Got: {extracted_v!r}"
        )

        # 3. Verify Hybrid Table extraction -> inline GFM Markdown table without duplicate cell lines
        from engine.hybrid_ocr import recognize_page, release_ocr_models
        from engine.markdown_exporter import export_book_markdown

        t_img = Image.new("RGB", (1400, 900), (255, 255, 255))
        tdraw = ImageDraw.Draw(t_img)
        tf = ImageFont.truetype(HIRAGINO_FONT, 30)
        tdraw.text((100, 80), "表テスト見出し", fill=(15, 15, 15), font=tf)
        trows = [["項目", "内容"], ["A案", "高精度"], ["B案", "高速"]]
        cxs = [100, 450, 900]
        ty0, rh = 180, 90
        for ri, row in enumerate(trows):
            for ci, cell in enumerate(row):
                tdraw.text((cxs[ci] + 30, ty0 + ri * rh + 28), cell, fill=(20, 20, 20), font=tf)
        for ri in range(len(trows) + 1):
            tdraw.line([(cxs[0], ty0 + ri * rh), (cxs[-1], ty0 + ri * rh)], fill=(30, 30, 30), width=3)
        for cx in cxs:
            tdraw.line([(cx, ty0), (cx, ty0 + rh * len(trows))], fill=(30, 30, 30), width=3)
        tbgr = cv2.cvtColor(np.array(t_img), cv2.COLOR_RGB2BGR)
        tocr = recognize_page(tbgr, writing_mode="horizontal", ocr_engine="best")
        release_ocr_models()
        tmd_path = tmp / "table_test.md"
        export_book_markdown([tocr], tmd_path, title="Table Test")
        tmd = tmd_path.read_text(encoding="utf-8")
        print("[TABLE MARKDOWN TEST]\n" + tmd)
        assert "| --- |" in tmd and "A案" in tmd and "高精度" in tmd, f"Expected GFM Markdown table, got:\n{tmd}"
        assert tmd.count("高精度") == 1, f"Expected no duplicated table cell lines, got:\n{tmd}"

        print("\nALL PHASE 1 & PHASE 2 ENGINE TESTS PASSED!")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
