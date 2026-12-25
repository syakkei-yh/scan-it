"""Japanese CJK Searchable PDF Exporter (Horizontal & Vertical Text Layer + /R2L + Outlines).

Solves Aglaia's stock pdf_export.py limitation (WinAnsi/Helvetica drops all Japanese text)
by constructing a true PDF Type0 CIDFont (/Identity-H) with a per-book ToUnicode CMap
(UTF-16BE) and invisible rendering mode (3 Tr), supporting:
  - Horizontal lines (横書き) accurately scaled via Tz
  - Vertical columns (縦書き) placed per-glyph top-to-bottom for natural Preview/GoodNotes selection
  - ViewerPreferences /Direction /R2L for right-bound vertical Japanese books
  - Automatic PDF Outlines (しおり / Table of Contents)
  - 300 DPI mixed DeviceGray (text pages) / DeviceRGB (color figure pages) DCTDecode compression.
"""
from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import cv2
import numpy as np
import pikepdf
from pikepdf import Array, Dictionary, Name, Stream
from PIL import Image

from .vision_ocr import OcrPageResult


@dataclass
class PdfPageInput:
    image: Optional[np.ndarray] = None      # Grayscale (H,W) or BGR (H,W,3); optional if image_path set
    is_color: bool = False
    ocr: Optional[OcrPageResult] = None
    dpi: float = 300.0
    chapter_title: Optional[str] = None
    image_path: Optional[Path] = None       # Streamed on demand for O(1) RAM on 300+ page books


def _encode_jpeg(img: np.ndarray, is_color: bool, quality: int = 84) -> tuple[bytes, int, int, Name]:
    h, w = img.shape[:2]
    if is_color and img.ndim == 3:
        ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
        if ok:
            return enc.tobytes(), w, h, Name.DeviceRGB
        buf = io.BytesIO()
        Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).save(buf, format="JPEG", quality=quality, optimize=True)
        return buf.getvalue(), w, h, Name.DeviceRGB
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    ok, enc = cv2.imencode(".jpg", gray, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if ok:
        return enc.tobytes(), w, h, Name.DeviceGray
    buf = io.BytesIO()
    Image.fromarray(gray, mode="L").save(buf, format="JPEG", quality=quality, optimize=True)
    return buf.getvalue(), w, h, Name.DeviceGray


def _build_tounicode_cmap(chars: set[str]) -> bytes:
    """Build a standard PDF ToUnicode CMap mapping 2-byte UTF-16BE CIDs to Unicode codepoints."""
    # Filter to BMP characters (fits cleanly in 2-byte Identity-H CID)
    bmp_codes = sorted({ord(ch) for ch in chars if 0x0020 <= ord(ch) <= 0xFFFF})
    header = (
        "/CIDInit /ProcSet findresource begin\n"
        "12 dict begin\n"
        "begincmap\n"
        "/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n"
        "/CMapName /Adobe-Identity-UCS def\n"
        "/CMapType 2 def\n"
        "1 begincodespacerange\n"
        "<0000> <FFFF>\n"
        "endcodespacerange\n"
    )
    chunks: list[str] = [header]
    for i in range(0, len(bmp_codes), 100):
        batch = bmp_codes[i : i + 100]
        chunks.append(f"{len(batch)} beginbfchar\n")
        for cp in batch:
            chunks.append(f"<{cp:04X}> <{cp:04X}>\n")
        chunks.append("endbfchar\n")
    chunks.append(
        "endcmap\n"
        "CMapName currentdict /CMap defineresource pop\n"
        "end\n"
        "end\n"
    )
    return "".join(chunks).encode("ascii")


def _encode_cid_hex(text: str) -> bytes:
    """Encode BMP characters as <XXXX...> hex string for Identity-H Type0 CIDFont."""
    parts = [f"{ord(ch):04X}" for ch in text if 0x0020 <= ord(ch) <= 0xFFFF]
    if not parts:
        return b""
    return ("<" + "".join(parts) + ">").encode("ascii")


def _create_invisible_cjk_font(pdf: pikepdf.Pdf, all_chars: set[str]) -> pikepdf.Object:
    """Create a lightweight Type0 CIDFont with ToUnicode CMap for invisible (3 Tr) CJK OCR text."""
    tounicode_stream = pdf.make_indirect(Stream(pdf, _build_tounicode_cmap(all_chars)))
    font_desc = pdf.make_indirect(
        Dictionary(
            Type=Name.FontDescriptor,
            FontName=Name("/BookPDFStudioCJK"),
            Flags=4,
            FontBBox=Array([0, -200, 1000, 900]),
            ItalicAngle=0,
            Ascent=880,
            Descent=-120,
            CapHeight=750,
            StemV=80,
        )
    )
    cid_font = pdf.make_indirect(
        Dictionary(
            Type=Name.Font,
            Subtype=Name.CIDFontType2,
            BaseFont=Name("/BookPDFStudioCJK"),
            CIDSystemInfo=Dictionary(
                Registry="Adobe",
                Ordering="Identity",
                Supplement=0,
            ),
            FontDescriptor=font_desc,
            CIDToGIDMap=Name.Identity,
            DW=1000,
            # Half-width ASCII characters advance ~500 units; CJK defaults to 1000 units
            W=Array([32, 126, 500]),
        )
    )
    type0 = pdf.make_indirect(
        Dictionary(
            Type=Name.Font,
            Subtype=Name.Type0,
            BaseFont=Name("/BookPDFStudioCJK"),
            Encoding=Name("/Identity-H"),
            DescendantFonts=Array([cid_font]),
            ToUnicode=tounicode_stream,
        )
    )
    return type0


def _build_ocr_content_stream(ocr: OcrPageResult, page_w_pt: float, page_h_pt: float) -> bytes:
    """Generate PDF content stream operators for invisible (3 Tr) Japanese horizontal & vertical text."""
    if not ocr or not ocr.lines or ocr.page_w <= 0 or ocr.page_h <= 0:
        return b""

    sx = page_w_pt / float(ocr.page_w)
    sy = page_h_pt / float(ocr.page_h)

    buf = io.BytesIO()
    buf.write(b"q\n")
    for ln in ocr.lines:
        text = ln.text.strip()
        if not text:
            continue
        x0, y0, x1, y1 = ln.bbox
        bw = max(1.0, (x1 - x0) * sx)
        bh = max(1.0, (y1 - y0) * sy)

        if ln.is_vertical and len(text) >= 2:
            # Place each character vertically top-to-bottom along the column box
            # so Preview / GoodNotes vertical drag-selection tracks naturally.
            chars = [ch for ch in text if 0x0020 <= ord(ch) <= 0xFFFF]
            if not chars:
                continue
            step_y = bh / float(len(chars))
            fs = max(3.0, min(bw * 0.92, step_y * 0.95))
            pdf_x = x0 * sx + max(0.0, (bw - fs) * 0.5)
            for idx, ch in enumerate(chars):
                hex_str = _encode_cid_hex(ch)
                if not hex_str:
                    continue
                # PDF origin is bottom-left; image y runs top-to-bottom
                char_top_pt = page_h_pt - (y0 * sy + idx * step_y)
                pdf_y = char_top_pt - fs * 0.85
                buf.write(b"BT\n")
                buf.write(f"/F0 {fs:.2f} Tf\n3 Tr\n100 Tz\n".encode("ascii"))
                buf.write(f"1 0 0 1 {pdf_x:.2f} {pdf_y:.2f} Tm\n".encode("ascii"))
                buf.write(hex_str + b" Tj\nET\n")
        else:
            hex_str = _encode_cid_hex(text)
            if not hex_str:
                continue
            fs = max(3.0, bh * 0.85)
            # Estimate natural width using DW=1000 for CJK and 500 for ASCII
            em_sum = sum(0.5 if ord(c) < 128 else 1.0 for c in text if 0x0020 <= ord(c) <= 0xFFFF)
            natural_w = max(1.0, fs * em_sum)
            tz = max(15.0, min(350.0, 100.0 * bw / natural_w))
            pdf_x = x0 * sx
            pdf_y = page_h_pt - (y1 * sy) + 0.15 * bh
            buf.write(b"BT\n")
            buf.write(f"/F0 {fs:.2f} Tf\n3 Tr\n{tz:.1f} Tz\n".encode("ascii"))
            buf.write(f"1 0 0 1 {pdf_x:.2f} {pdf_y:.2f} Tm\n".encode("ascii"))
            buf.write(hex_str + b" Tj\nET\n")
    buf.write(b"Q\n")
    return buf.getvalue()


def export_cjk_searchable_pdf(
    pages: Sequence[PdfPageInput],
    output_path: Path,
    *,
    title: str = "Scanned Book",
    binding_direction: str = "l2r",    # l2r | r2l (right-bound vertical Japanese)
    jpeg_quality: int = 88,
    include_outlines: bool = True,
) -> dict[str, int | str]:
    """Assemble a Searchable PDF with Japanese/English invisible text, /R2L metadata, and Outlines."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Collect all unique characters across pages for compact ToUnicode CMap
    all_chars: set[str] = set()
    for p in pages:
        if p.ocr:
            for ln in p.ocr.lines:
                all_chars.update(ln.text)

    pdf = pikepdf.Pdf.new()
    font_obj = _create_invisible_cjk_font(pdf, all_chars) if all_chars else None

    outlines_entries: list[tuple[str, int]] = []
    ocr_pages_written = 0

    for idx, p in enumerate(pages):
        img = p.image
        if img is None and p.image_path is not None:
            raw_bytes = np.fromfile(str(p.image_path), dtype=np.uint8)
            img = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR if p.is_color else cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError(f"PDF書き出し用画像を読み込めませんでした (page {idx + 1})")
        jpg_bytes, img_w, img_h, color_space = _encode_jpeg(img, p.is_color, quality=jpeg_quality)
        del img
        dpi = float(p.dpi) if p.dpi > 0 else 300.0
        w_pt = img_w * 72.0 / dpi
        h_pt = img_h * 72.0 / dpi

        img_xobj = Stream(
            pdf,
            jpg_bytes,
            Type=Name.XObject,
            Subtype=Name.Image,
            Width=img_w,
            Height=img_h,
            ColorSpace=color_space,
            BitsPerComponent=8,
            Filter=Name.DCTDecode,
        )

        # Draw image first, then invisible OCR text layer
        stream_parts = [f"q\n{w_pt:.3f} 0 0 {h_pt:.3f} 0 0 cm\n/Im0 Do\nQ\n".encode("ascii")]
        res_dict = Dictionary(
            XObject=Dictionary(Im0=img_xobj),
            ProcSet=Array([Name.PDF, Name.Text, Name.ImageC, Name.ImageB]),
        )

        if font_obj is not None and p.ocr and p.ocr.lines:
            ocr_stream = _build_ocr_content_stream(p.ocr, w_pt, h_pt)
            if ocr_stream:
                stream_parts.append(ocr_stream)
                res_dict.Font = Dictionary(F0=font_obj)
                ocr_pages_written += 1

        page = pdf.add_blank_page(page_size=(w_pt, h_pt))
        page.Contents = Stream(pdf, b"".join(stream_parts))
        page.Resources = res_dict

        # Record bookmark (Outline) from explicit chapter_title or auto-detected heading
        heading = p.chapter_title or (p.ocr.headings[0] if (p.ocr and p.ocr.headings) else None)
        if heading:
            outlines_entries.append((heading, idx))

    # ViewerPreferences for Japanese right-bound books (/Direction /R2L)
    pdf.Root.ViewerPreferences = Dictionary(
        Direction=Name.R2L if binding_direction.lower() == "r2l" else Name.L2R
    )
    pdf.docinfo["/Title"] = title
    pdf.docinfo["/Creator"] = "Book PDF Studio (Aglaia + Hybrid Vision/NDLOCR-Lite v2)"

    # Write PDF Outlines (しおり / TOC)
    written_outlines = 0
    if include_outlines and outlines_entries:
        with pdf.open_outline() as outline:
            for heading, page_idx in outlines_entries:
                outline.root.append(pikepdf.OutlineItem(heading, page_idx))
        written_outlines = len(outlines_entries)

    pdf.save(str(output_path), linearize=False, compress_streams=True)
    return {
        "output_path": str(output_path),
        "pages": len(pages),
        "ocr_pages": ocr_pages_written,
        "outlines": written_outlines,
        "size_bytes": output_path.stat().st_size,
    }
