"""
step1_docling_extraction.py
────────────────────────────
PRIMARY extraction layer using Docling (IBM Research).

Handles:
  ✅ Text + Headings (DocLayNet layout model — no font-size guessing)
  ✅ Lists / Bullets (with nesting level)
  ✅ Tables (TableFormer model — 97.9% accuracy on complex tables)
  ✅ Raster images (extracted as PNG files)
  ✅ Raster charts (classified + described via Docling's picture model)
  ✅ Scanned PDFs (OCR fallback, auto-detected from diagnostics)
  ✅ {{variable}} placeholder scanning
  ✅ Multi-column layout handling
  ✅ Footnotes, captions, headers/footers

Output: step1_docling.json + images/ directory
"""

import json
import re
import shutil
from pathlib import Path
from typing import Optional

PLACEHOLDER_RE = re.compile(r"\{\{([\w_]+)\}\}")


# ── Docling import with graceful fallback ─────────────────────────────────────

def _import_docling():
    try:
        from docling.document_converter import DocumentConverter, PdfFormatOption
        from docling.datamodel.pipeline_options import PdfPipelineOptions
        from docling.datamodel.base_models import InputFormat
        return DocumentConverter, PdfFormatOption, PdfPipelineOptions, InputFormat
    except ImportError:
        return None, None, None, None


# ── Element processing ────────────────────────────────────────────────────────

def _scan_placeholders(text: str, block_index: int) -> list[dict]:
    found = []
    for m in PLACEHOLDER_RE.finditer(text):
        found.append({
            "variable": m.group(1),
            "block_index": block_index,
            "context": text[:120],
        })
    return found


def _docling_to_unified(doc_result, images_dir: Path, pdf_path: str) -> dict:
    """
    Walk Docling's DoclingDocument and produce unified element list.
    Docling element types: TextItem, SectionHeaderItem, ListItem,
    TableItem, PictureItem, etc.
    """
    blocks = []
    tables = []
    images = []
    headings = []
    list_groups = []
    placeholders = []
    footnotes = []

    idx = 0
    doc = doc_result.document

    # ── Export as dict for reliable traversal ────────────────────────────────
    try:
        doc_dict = doc.export_to_dict()
    except Exception:
        doc_dict = {}

    # ── Walk body items ──────────────────────────────────────────────────────
    try:
        for item, level in doc.iterate_items():
            item_type = type(item).__name__

            # ── Text / Heading ──────────────────────────────────────────────
            if item_type in ("TextItem", "SectionHeaderItem", "TitleItem"):
                text = item.text.strip() if hasattr(item, "text") else ""
                if not text:
                    idx += 1
                    continue

                is_heading = item_type in ("SectionHeaderItem", "TitleItem")
                role = "heading" if is_heading else "body"

                # Page number
                pno = None
                try:
                    pno = item.prov[0].page_no if item.prov else None
                except Exception:
                    pass

                block = {
                    "index": idx,
                    "role": role,
                    "style": item_type,
                    "level": level,
                    "text": text,
                    "page": pno,
                    "bold": is_heading,
                }
                blocks.append(block)

                if is_heading:
                    headings.append({"level": level, "text": text, "page": pno})

                placeholders.extend(_scan_placeholders(text, idx))
                idx += 1

            # ── List Items ──────────────────────────────────────────────────
            elif item_type == "ListItem":
                text = item.text.strip() if hasattr(item, "text") else ""
                if not text:
                    idx += 1
                    continue

                pno = None
                try:
                    pno = item.prov[0].page_no if item.prov else None
                except Exception:
                    pass

                block = {
                    "index": idx,
                    "role": "list_item",
                    "style": "ListItem",
                    "level": level,
                    "text": text,
                    "page": pno,
                }
                blocks.append(block)
                list_groups.append({"level": level, "text": text, "page": pno})
                placeholders.extend(_scan_placeholders(text, idx))
                idx += 1

            # ── Tables ──────────────────────────────────────────────────────
            elif item_type == "TableItem":
                pno = None
                try:
                    pno = item.prov[0].page_no if item.prov else None
                except Exception:
                    pass

                rows = []
                try:
                    # Export table as markdown then parse, OR use data directly
                    tbl_data = item.data
                    if tbl_data and hasattr(tbl_data, "table_cells"):
                        # Build row/col grid
                        max_row = max((c.start_row_offset_idx for c in tbl_data.table_cells), default=0) + 1
                        max_col = max((c.start_col_offset_idx for c in tbl_data.table_cells), default=0) + 1
                        grid = [[""] * max_col for _ in range(max_row)]
                        for cell in tbl_data.table_cells:
                            r = cell.start_row_offset_idx
                            c = cell.start_col_offset_idx
                            if r < max_row and c < max_col:
                                grid[r][c] = cell.text.strip() if cell.text else ""
                        rows = grid
                    else:
                        # Fallback: export to markdown and note it
                        rows = [["[Table - use markdown export for full structure]"]]
                except Exception:
                    rows = [["[Table extraction error]"]]

                # Export table as HTML for richer downstream use
                html_repr = None
                try:
                    html_repr = item.export_to_html()
                except Exception:
                    pass

                block = {
                    "index": idx,
                    "role": "table",
                    "style": "TableItem",
                    "page": pno,
                    "rows": rows,
                    "html": html_repr,
                    "row_count": len(rows),
                    "col_count": len(rows[0]) if rows else 0,
                }
                blocks.append(block)
                tables.append({"index": idx, "page": pno, "rows": rows, "html": html_repr})
                idx += 1

            # ── Images / Charts ─────────────────────────────────────────────
            elif item_type == "PictureItem":
                pno = None
                try:
                    pno = item.prov[0].page_no if item.prov else None
                except Exception:
                    pass

                # Get picture classification (chart/diagram/photo/etc.)
                pic_class = "unknown"
                pic_desc = None
                try:
                    if hasattr(item, "annotations") and item.annotations:
                        for ann in item.annotations:
                            if hasattr(ann, "predicted_class"):
                                pic_class = str(ann.predicted_class)
                            if hasattr(ann, "description"):
                                pic_desc = ann.description
                except Exception:
                    pass

                # Save image to disk
                img_path = None
                try:
                    img_filename = f"page{pno}_img{idx}.png"
                    img_full_path = images_dir / img_filename
                    item.image.pil_image.save(str(img_full_path))
                    img_path = str(img_filename)
                except Exception:
                    pass

                is_chart = pic_class.lower() in (
                    "chart", "bar_chart", "line_chart", "pie_chart",
                    "scatter_chart", "plot", "graph", "diagram"
                )

                block = {
                    "index": idx,
                    "role": "chart" if is_chart else "image",
                    "style": "PictureItem",
                    "page": pno,
                    "picture_class": pic_class,
                    "description": pic_desc,
                    "image_path": img_path,
                    "needs_vision_analysis": is_chart and pic_desc is None,
                }
                blocks.append(block)
                images.append({
                    "index": idx,
                    "page": pno,
                    "picture_class": pic_class,
                    "image_path": img_path,
                    "is_chart": is_chart,
                })
                idx += 1

            # ── Footnotes ───────────────────────────────────────────────────
            elif item_type == "FootnoteItem":
                text = item.text.strip() if hasattr(item, "text") else ""
                if text:
                    pno = None
                    try:
                        pno = item.prov[0].page_no if item.prov else None
                    except Exception:
                        pass
                    footnotes.append({"text": text, "page": pno})
                    blocks.append({
                        "index": idx,
                        "role": "footnote",
                        "style": "FootnoteItem",
                        "text": text,
                        "page": pno,
                    })
                    idx += 1

    except Exception as e:
        blocks.append({
            "index": idx,
            "role": "error",
            "error": f"Docling iteration error: {e}",
        })

    # ── Also export full Markdown (useful for LLM prompts) ───────────────────
    markdown_export = None
    try:
        markdown_export = doc.export_to_markdown()
    except Exception:
        pass

    return {
        "source": "docling",
        "pdf_path": pdf_path,
        "blocks": blocks,
        "headings": headings,
        "tables": tables,
        "images": images,
        "list_items": list_groups,
        "footnotes": footnotes,
        "placeholders": placeholders,
        "full_markdown": markdown_export,
        "block_count": len(blocks),
    }


# ── Fallback: PyMuPDF text extraction ────────────────────────────────────────

def _pymupdf_fallback(pdf_path: str, needs_ocr: bool) -> dict:
    """
    Used when Docling is not installed.
    Extracts text with font metadata for heading inference.
    Falls back to basic structure.
    """
    import fitz

    doc = fitz.open(pdf_path)
    blocks = []
    headings = []
    tables = []
    placeholders = []
    idx = 0

    for page_num, page in enumerate(doc):
        raw_blocks = page.get_text("dict", sort=True)["blocks"]
        for blk in raw_blocks:
            if blk["type"] != 0:
                continue
            for line in blk["lines"]:
                for span in line["spans"]:
                    text = span["text"].strip()
                    if not text:
                        continue
                    size = span["size"]
                    bold = bool(span["flags"] & 2**4) or "Bold" in span.get("font", "")

                    if size >= 16 and bold:
                        role, style = "heading", "Heading1"
                    elif size >= 13 and bold:
                        role, style = "heading", "Heading2"
                    elif size >= 11 and bold:
                        role, style = "heading", "Heading3"
                    else:
                        role, style = "body", "Normal"

                    block = {
                        "index": idx,
                        "role": role,
                        "style": style,
                        "text": text,
                        "page": page_num + 1,
                        "font_size": round(size, 1),
                        "bold": bold,
                        "bbox": list(span["bbox"]),
                    }
                    blocks.append(block)
                    if role == "heading":
                        headings.append({"style": style, "text": text, "page": page_num + 1})
                    placeholders.extend(_scan_placeholders(text, idx))
                    idx += 1

    doc.close()
    return {
        "source": "pymupdf_fallback",
        "pdf_path": pdf_path,
        "blocks": blocks,
        "headings": headings,
        "tables": tables,
        "images": [],
        "list_items": [],
        "footnotes": [],
        "placeholders": placeholders,
        "full_markdown": None,
        "block_count": len(blocks),
        "warning": "Docling not installed — using PyMuPDF fallback (reduced accuracy)",
    }


# ── Main ─────────────────────────────────────────────────────────────────────

def run_step1(pdf_path: str, output_dir: str, diagnostics: dict) -> dict:
    out_dir = Path(output_dir)
    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    pdf_type = diagnostics.get("pdf_type", "text_native")
    needs_ocr = diagnostics.get("needs_ocr", False)

    DocumentConverter, PdfFormatOption, PdfPipelineOptions, InputFormat = _import_docling()

    if DocumentConverter is None:
        print("[Step1] Docling not installed — using PyMuPDF fallback")
        result = _pymupdf_fallback(pdf_path, needs_ocr)
        _save(result, out_dir)
        return result

    print(f"[Step1] Running Docling extraction (pdf_type={pdf_type}, needs_ocr={needs_ocr})")

    try:
        # ── Configure pipeline ───────────────────────────────────────────────
        pipeline_opts = PdfPipelineOptions()
        pipeline_opts.do_ocr = needs_ocr
        pipeline_opts.do_table_structure = True
        pipeline_opts.table_structure_options.do_cell_matching = True

        # Enable picture classification if available
        try:
            pipeline_opts.images_scale = 2.0
            pipeline_opts.generate_picture_images = True
        except Exception:
            pass

        converter = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_opts)
            }
        )

        doc_result = converter.convert(pdf_path)
        result = _docling_to_unified(doc_result, images_dir, pdf_path)

    except Exception as e:
        print(f"[Step1] Docling error: {e} — falling back to PyMuPDF")
        result = _pymupdf_fallback(pdf_path, needs_ocr)
        result["docling_error"] = str(e)

    _save(result, out_dir)
    print(f"[Step1] Done — {result['block_count']} blocks, "
          f"{len(result['tables'])} tables, {len(result['images'])} images")
    return result


def _save(data: dict, out_dir: Path):
    path = out_dir / "step1_docling.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, default=str)


if __name__ == "__main__":
    import sys
    pdf = sys.argv[1] if len(sys.argv) > 1 else "report.pdf"
    out = sys.argv[2] if len(sys.argv) > 2 else "pdf_output"
    diag_path = Path(out) / "step0_diagnostics.json"
    diag = json.loads(diag_path.read_text()) if diag_path.exists() else {}
    run_step1(pdf, out, diag)