"""Structured Markdown exporter from Hybrid OCR (Vision + NDLOCR-Lite v2 + TableCenterNet).

Removes running headers/footers (柱・ノンブル / page numbers), preserves logical paragraph
boundaries (block_id), joins wrapped lines cleanly, and emits GFM Markdown tables inline
without duplicating flattened cell lines.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Sequence

from .vision_ocr import OcrPageResult, _matches_heading_pattern

_PAGE_NUM_RE = re.compile(r"^[\-\—\s]*\d{1,4}[\-\—\s]*$")


def _is_running_header_or_footer(
    text: str,
    bbox: tuple[float, float, float, float],
    page_h: int,
    headings_set: set[str] | None = None,
) -> bool:
    if page_h <= 0:
        return False
    stripped = text.strip()
    # Never strip detected chapter/section headings even when positioned near the top margin
    if headings_set and stripped in headings_set:
        return False
    if _matches_heading_pattern(stripped) and not _PAGE_NUM_RE.match(stripped):
        return False
    y_center = 0.5 * (bbox[1] + bbox[3]) / float(page_h)
    if (y_center < 0.065 or y_center > 0.935) and (_PAGE_NUM_RE.match(stripped) or len(stripped) <= 18):
        return True
    return False


def _find_containing_table_index(
    bbox: tuple[float, float, float, float],
    tables: Sequence,
) -> int:
    cx = 0.5 * (bbox[0] + bbox[2])
    cy = 0.5 * (bbox[1] + bbox[3])
    for ti, tb in enumerate(tables):
        tx0, ty0, tx1, ty1 = tb.bbox
        # Small slack so edge cell lines stay captured inside the table block
        pad_x = max(6.0, (tx1 - tx0) * 0.015)
        pad_y = max(6.0, (ty1 - ty0) * 0.015)
        if (tx0 - pad_x) <= cx <= (tx1 + pad_x) and (ty0 - pad_y) <= cy <= (ty1 + pad_y):
            return ti
    return -1


def export_book_markdown(
    ocr_pages: Sequence[OcrPageResult],
    output_path: Path,
    *,
    title: str = "Scanned Book",
    include_page_markers: bool = True,
) -> dict[str, int | str]:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    parts: list[str] = [f"# {title}\n"]
    total_chars = 0

    for idx, ocr in enumerate(ocr_pages, start=1):
        if not ocr or not ocr.lines:
            continue
        if include_page_markers:
            parts.append(f"\n<!-- Page {idx} -->\n")

        headings_set = set(ocr.headings or [])
        tables = [tb for tb in (ocr.tables or []) if tb.markdown.strip()]
        emitted_tables: set[int] = set()
        body_buf: list[str] = []
        prev_block_id: int = -1

        def _flush_body() -> None:
            if not body_buf:
                return
            joined = ""
            for seg in body_buf:
                if not joined:
                    joined = seg
                elif joined.endswith("-"):
                    joined = joined[:-1] + seg
                elif ord(joined[-1]) < 128 and ord(seg[0]) < 128:
                    joined += " " + seg
                else:
                    joined += seg
            parts.append(joined + "\n")
            body_buf.clear()

        for ln in ocr.lines:
            txt = ln.text.strip()
            if not txt or _is_running_header_or_footer(txt, ln.bbox, ocr.page_h, headings_set):
                continue

            # Replace lines belonging to a detected table with the GFM Markdown table once
            t_idx = _find_containing_table_index(ln.bbox, tables) if tables else -1
            if t_idx >= 0:
                if t_idx not in emitted_tables:
                    _flush_body()
                    tbl_md = tables[t_idx].markdown.strip()
                    parts.append(f"\n{tbl_md}\n\n")
                    total_chars += len(tbl_md)
                    emitted_tables.add(t_idx)
                    prev_block_id = -1
                continue

            cur_block_id = int(getattr(ln, "block_id", -1))
            if prev_block_id >= 0 and cur_block_id >= 0 and cur_block_id != prev_block_id:
                _flush_body()
                if parts and not parts[-1].endswith("\n\n"):
                    parts.append("\n")

            total_chars += len(txt)
            if txt in headings_set:
                _flush_body()
                parts.append(f"\n## {txt}\n\n")
                prev_block_id = -1
            else:
                body_buf.append(txt)
                prev_block_id = cur_block_id
                if txt.endswith(("。", "！", "？", ".", "!", "?")):
                    _flush_body()
        _flush_body()

        # Emit any detected table whose lines didn't fall inside its bbox (safety net)
        for ti, tb in enumerate(tables):
            if ti not in emitted_tables:
                tbl_md = tb.markdown.strip()
                parts.append(f"\n{tbl_md}\n\n")
                total_chars += len(tbl_md)

    md_text = "".join(parts)
    output_path.write_text(md_text, encoding="utf-8")
    return {
        "output_path": str(output_path),
        "pages": len(ocr_pages),
        "chars": total_chars,
    }
