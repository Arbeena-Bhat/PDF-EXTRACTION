"""
pdf_extractor_pipeline.py
──────────────────────────
Main orchestrator — runs all 5 steps in order and produces unified_structure.json.

Usage:
  python pdf_extractor_pipeline.py report.pdf
  python pdf_extractor_pipeline.py report.pdf --output ./my_output
  python pdf_extractor_pipeline.py report.pdf --skip-vision
  python pdf_extractor_pipeline.py report.pdf --vision-provider groq
  python pdf_extractor_pipeline.py report.pdf --show-schema
  python pdf_extractor_pipeline.py report.pdf --fastapi   # start API server

Pipeline Steps:
  Step 0  Diagnostics      → classify PDF type, detect encryption/corruption
  Step 1  Docling           → text, headings, lists, tables, raster images/charts
  Step 2  PyMuPDF           → vector chart detection + rasterization
  Step 3  Vision LLM        → analyze chart PNGs (Gemini / Groq / Ollama)
  Step 4  pdfplumber        → table enrichment (catches tables Docling misses)
  Step 5  Merge             → unified_structure.json

Output folder structure:
  pdf_output/
  ├── unified_structure.json    ← PRIMARY OUTPUT
  ├── step0_diagnostics.json
  ├── step1_docling.json
  ├── step2_vector_charts.json
  ├── step3_vision.json
  ├── step4_tables.json
  ├── images/                   ← raster images from Docling
  └── charts/                   ← rasterized vector chart PNGs
"""

import argparse
import json
import sys
import time
from pathlib import Path

import pytesseract   # 👈 ADD THIS

# 👇 ADD THIS RIGHT AFTER IMPORTS
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

from step0_diagnostics import run_diagnostics
from step1_docling_extraction import run_step1
from step2_vector_charts import run_step2
from step3_vision_analysis import run_step3
from step4_table_enrichment import run_step4
from step5_merge import run_step5


SCHEMA_REFERENCE = """
╔══════════════════════════════════════════════════════════════════════════╗
║              unified_structure.json — Full Schema Reference              ║
╚══════════════════════════════════════════════════════════════════════════╝

ROOT KEYS
─────────
meta              dict    Extraction metadata (filename, date, page_count, etc.)
quality_score     dict    Extraction quality per dimension (text/tables/charts/overall)
warnings          list    Any issues encountered during extraction
blocks            list    ★ PRIMARY — All content elements in page order
headings          list    Document outline (all heading elements)
tables            list    All tables (Docling + pdfplumber enriched)
charts.raster     list    Raster charts (from Docling) + vision analysis
charts.vector     list    Vector charts (from PyMuPDF) + vision analysis
charts.total      int     Total chart count
images            list    Non-chart raster images
list_items        list    All bullet/numbered list items
footnotes         list    Footnotes
placeholders      list    All {{variable}} occurrences with context
full_markdown     str     Entire document as Markdown (from Docling)
statistics        dict    Counts of all element types

BLOCK ROLES (blocks[].role)
────────────────────────────
"heading"         Section heading (with .level for nesting depth)
"body"            Narrative paragraph
"list_item"       Bullet or numbered item (with .level)
"table"           Table (with .rows, .html, .col_types)
"chart"           Chart — raster or vector (with .vision_result)
"image"           Non-chart image (with .image_path)
"footnote"        Footnote text
"error"           Extraction error on this element

BLOCK FIELDS
────────────
index         int     Sequential position in document
role          str     Content type (see above)
style         str     Docling type or CSS-like style name
page          int     Page number (1-based)
text          str     Text content (for text elements)
level         int     Heading/list nesting level
bold          bool    Font weight
rows          list    2D array of strings (for tables)
html          str     HTML representation (for tables)
col_types     list    "numeric"|"text" per column
image_path    str     Relative path to extracted PNG
vision_result dict    Chart data from vision LLM (see below)
bbox          list    [x0, y0, x1, y1] bounding box
source        str     "docling"|"pymupdf_fallback"|"pymupdf_vector"|"pdfplumber"

VISION RESULT FIELDS (blocks[].vision_result)
──────────────────────────────────────────────
chart_type    str     "bar"|"line"|"pie"|"scatter"|"heatmap"|"waterfall"|...
title         str     Chart title
x_axis_label  str     X axis label
y_axis_label  str     Y axis label
legend_items  list    Series names
series        list    [{name, data: [{label, value}]}]
summary       str     One-sentence description of chart insight
confidence    str     "high"|"medium"|"low"

PLACEHOLDER FIELDS (placeholders[])
─────────────────────────────────────
variable      str     Variable name inside {{...}}
block_index   int     Which block contains this placeholder
context       str     Surrounding text (first 120 chars)

QUALITY SCORES
───────────────
overall       "high"|"medium"|"low"
text          "high"|"medium"|"low"
tables        "high"|"medium"|"low"|"not_applicable"
charts        "high"|"medium"|"low"|"not_applicable"
"""


# ── CLI Pipeline ──────────────────────────────────────────────────────────────

def run_pipeline(
    pdf_path: str,
    output_dir: str = "pdf_output",
    skip_vision: bool = False,
    vision_provider: str = "auto",
    resume: bool = False,
) -> dict:
    """
    Run the full 5-step extraction pipeline.
    resume=True: skip steps whose JSON output already exists.
    """
    t_start = time.time()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    print(f"\n{'═'*60}")
    print(f"  PDF Extraction Pipeline v2.0")
    print(f"  Input : {pdf_path}")
    print(f"  Output: {output_dir}")
    print(f"{'═'*60}\n")

    def _load_or_run(step_file: str, fn, *args, **kwargs):
        step_path = out / step_file
        if resume and step_path.exists():
            print(f"[Resume] Loading cached {step_file}")
            return json.loads(step_path.read_text())
        return fn(*args, **kwargs)

    # ── Step 0: Diagnostics ──────────────────────────────────────────────────
    print("▶ Step 0: Diagnostics")
    diagnostics = _load_or_run(
        "step0_diagnostics.json", run_diagnostics, pdf_path, output_dir
    )

    if diagnostics.get("status") == "error":
        print(f"\n❌ Cannot proceed: {diagnostics['error']}")
        return diagnostics

    # ── Step 1: Docling ──────────────────────────────────────────────────────
    print("\n▶ Step 1: Docling extraction (text, headings, tables, images)")
    step1 = _load_or_run(
        "step1_docling.json", run_step1, pdf_path, output_dir, diagnostics
    )

    # ── Step 2: Vector charts ────────────────────────────────────────────────
    print("\n▶ Step 2: Vector chart detection (PyMuPDF)")
    step2 = _load_or_run(
        "step2_vector_charts.json", run_step2, pdf_path, output_dir, diagnostics
    )

    # ── Step 3: Vision analysis ──────────────────────────────────────────────
    print("\n▶ Step 3: Vision LLM analysis (charts)")
    step3 = _load_or_run(
        "step3_vision.json", run_step3,
        output_dir, step1, step2,
        provider=vision_provider,
        skip_vision=skip_vision,
    )

    # ── Step 4: Table enrichment ─────────────────────────────────────────────
    print("\n▶ Step 4: Table enrichment (pdfplumber)")
    step4 = _load_or_run(
        "step4_tables.json", run_step4, pdf_path, output_dir, step1
    )

    # ── Step 5: Merge ────────────────────────────────────────────────────────
    print("\n▶ Step 5: Merge → unified_structure.json")
    unified = run_step5(output_dir, pdf_path, diagnostics, step1, step2, step3, step4)

    elapsed = time.time() - t_start
    print(f"\n{'═'*60}")
    print(f"  ✅ Pipeline complete in {elapsed:.1f}s")
    print(f"  Output: {out / 'unified_structure.json'}")
    print(f"{'═'*60}\n")

    return unified


# ── FastAPI endpoint ──────────────────────────────────────────────────────────

def start_api(host: str = "0.0.0.0", port: int = 8000):
    try:
        from fastapi import FastAPI, UploadFile, File, BackgroundTasks, HTTPException
        from fastapi.responses import JSONResponse
        import uvicorn
        import tempfile
        import os
    except ImportError:
        print("FastAPI/uvicorn not installed. Run: pip install fastapi uvicorn python-multipart")
        sys.exit(1)

    app = FastAPI(
        title="PDF Extraction Pipeline API",
        description="Extracts structured content from PDFs — text, tables, charts, images",
        version="2.0.0",
    )

    @app.post("/extract-pdf")
    async def extract_pdf(
        file: UploadFile = File(...),
        skip_vision: bool = False,
        vision_provider: str = "auto",
    ):
        """
        Upload a PDF and get back unified_structure.json.
        """
        if not file.filename.lower().endswith(".pdf"):
            raise HTTPException(400, "Only PDF files accepted")

        with tempfile.TemporaryDirectory() as tmpdir:
            pdf_path = os.path.join(tmpdir, file.filename)
            out_dir = os.path.join(tmpdir, "output")

            # Save upload
            content = await file.read()
            with open(pdf_path, "wb") as f:
                f.write(content)

            try:
                result = run_pipeline(
                    pdf_path=pdf_path,
                    output_dir=out_dir,
                    skip_vision=skip_vision,
                    vision_provider=vision_provider,
                )
                return JSONResponse(content=result)
            except Exception as e:
                raise HTTPException(500, f"Extraction failed: {e}")

    @app.get("/health")
    def health():
        return {"status": "ok", "pipeline_version": "2.0.0"}

    print(f"\n🚀 API running at http://{host}:{port}")
    print(f"   POST /extract-pdf  — upload a PDF, get unified JSON")
    print(f"   GET  /health\n")
    uvicorn.run(app, host=host, port=port)


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="PDF Extraction Pipeline — handles text, tables, charts, images",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("pdf", nargs="?", help="Path to PDF file")
    parser.add_argument("--output", "-o", default="pdf_output", help="Output directory")
    parser.add_argument("--skip-vision", action="store_true",
                        help="Skip vision LLM chart analysis (faster, dev mode)")
    parser.add_argument("--vision-provider", default="auto",
                        choices=["auto", "gemini", "groq", "ollama"],
                        help="Which vision provider to use")
    parser.add_argument("--resume", action="store_true",
                        help="Skip steps whose output already exists (resume interrupted run)")
    parser.add_argument("--show-schema", action="store_true",
                        help="Print the unified_structure.json schema and exit")
    parser.add_argument("--fastapi", action="store_true",
                        help="Start as a FastAPI server instead of CLI")
    parser.add_argument("--port", type=int, default=8000)

    args = parser.parse_args()

    if args.show_schema:
        print(SCHEMA_REFERENCE)
        return

    if args.fastapi:
        start_api(port=args.port)
        return

    if not args.pdf:
        parser.print_help()
        sys.exit(1)

    pdf_path = Path(args.pdf)
    if not pdf_path.exists():
        print(f"❌ File not found: {args.pdf}")
        sys.exit(1)

    run_pipeline(
        pdf_path=str(pdf_path),
        output_dir=args.output,
        skip_vision=args.skip_vision,
        vision_provider=args.vision_provider,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()