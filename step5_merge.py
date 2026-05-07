"""
step5_merge.py
───────────────
Merges outputs from all previous steps into a single unified_structure.json.

Final JSON schema:
{
  "meta": { filename, page_count, pdf_type, extraction_date, pipeline_version },
  "blocks": [ ordered list of all content elements ],
  "headings": [ document outline ],
  "tables": [ enriched table list — Docling + pdfplumber ],
  "charts": {
    "raster": [ from Docling — with vision analysis ],
    "vector": [ from PyMuPDF — with vision analysis ]
  },
  "images": [ non-chart raster images ],
  "list_items": [ all bullet/numbered list items ],
  "footnotes": [ footnotes ],
  "placeholders": [ all {{variable}} occurrences ],
  "full_markdown": "entire document as markdown string",
  "warnings": [ any issues encountered ],
  "quality_score": { overall, text, tables, charts }
}

The blocks[] array is the primary output — ordered by page then position,
with every element tagged by role, page, and source.
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Optional

PIPELINE_VERSION = "2.0.0"


# ── Quality scoring ───────────────────────────────────────────────────────────

def _quality_score(
    diagnostics: dict,
    step1: dict,
    step2: dict,
    step3: dict,
    step4: dict,
) -> dict:
    scores = {}

    # Text quality
    text_cov = diagnostics.get("text_coverage", 0)
    font_ok = diagnostics.get("font_health", {}).get("status", "ok") == "ok"
    src = step1.get("source", "")
    scores["text"] = (
        "high" if text_cov >= 0.85 and font_ok and src == "docling"
        else "medium" if text_cov >= 0.5
        else "low"
    )

    # Table quality
    total_tbl = step4.get("total_tables", 0)
    scores["tables"] = (
        "high" if total_tbl > 0
        else "not_applicable"
    )

    # Chart quality
    vector_charts = len(step2.get("charts", []))
    raster_charts = sum(1 for img in step1.get("images", []) if img.get("is_chart"))
    analyzed = step3.get("analyzed_count", 0)
    total_charts = vector_charts + raster_charts
    scores["charts"] = (
        "high" if total_charts > 0 and analyzed == total_charts
        else "medium" if total_charts > 0 and analyzed > 0
        else "not_applicable" if total_charts == 0
        else "low"
    )

    # Overall
    score_map = {"high": 3, "medium": 2, "low": 1, "not_applicable": 3}
    vals = [score_map[v] for v in scores.values()]
    avg = sum(vals) / len(vals) if vals else 0
    scores["overall"] = "high" if avg >= 2.5 else "medium" if avg >= 1.5 else "low"

    return scores


# ── Vision result injection ───────────────────────────────────────────────────

def _build_vision_map(step3: dict) -> dict:
    """Map: img_path → vision_result"""
    vm = {}
    for item in step3.get("analyzed", []):
        p = item.get("img_path")
        v = item.get("vision_result")
        if p and v:
            vm[Path(p).name] = v
    return vm


# ── Block merge ───────────────────────────────────────────────────────────────

def _merge_blocks(
    step1: dict,
    step4: dict,
    step2: dict,
    vision_map: dict,
) -> list[dict]:
    """
    Produce final ordered block list.
    Order: page number → original block index within page.
    """
    blocks = []

    # ── Step 1 blocks (text, headings, lists, images) ────────────────────────
    for blk in step1.get("blocks", []):
        b = {**blk, "source": step1.get("source", "docling")}

        # Inject vision result for images/charts
        if blk.get("role") in ("image", "chart") and blk.get("image_path"):
            vr = vision_map.get(blk["image_path"])
            if vr:
                b["vision_result"] = vr
                if vr.get("chart_type") not in (None, "unknown", "not_a_chart", "error"):
                    b["role"] = "chart"

        blocks.append(b)

    # ── Step 4 new tables (missed by Docling) ────────────────────────────────
    max_idx = max((b.get("index", 0) for b in blocks), default=0)
    for i, tbl in enumerate(step4.get("enriched_tables", [])):
        if tbl.get("source") != "pdfplumber":
            continue  # Docling tables already in blocks via step1
        max_idx += 1
        blocks.append({
            "index": max_idx,
            "role": "table",
            "style": "Table",
            "source": "pdfplumber",
            "page": tbl.get("page"),
            "rows": tbl.get("rows", []),
            "row_count": tbl.get("row_count", 0),
            "col_count": tbl.get("col_count", 0),
            "col_types": tbl.get("col_types", []),
            "is_new_vs_docling": True,
        })

    # ── Step 2 vector charts ─────────────────────────────────────────────────
    for chart in step2.get("charts", []):
        max_idx += 1
        vr = vision_map.get(chart.get("image_path", ""))
        blocks.append({
            "index": max_idx,
            "role": "chart",
            "style": "VectorChart",
            "source": "pymupdf_vector",
            "page": chart.get("page"),
            "bbox": chart.get("bbox"),
            "image_path": chart.get("image_path"),
            "vision_result": vr,
        })

    # ── Sort by page, then index ─────────────────────────────────────────────
    blocks.sort(key=lambda b: (b.get("page") or 0, b.get("index", 0)))

    return blocks


# ── Main ─────────────────────────────────────────────────────────────────────

def run_step5(
    output_dir: str,
    pdf_path: str,
    diagnostics: dict,
    step1: dict,
    step2: dict,
    step3: dict,
    step4: dict,
) -> dict:
    out_dir = Path(output_dir)

    print("[Step5] Merging all passes into unified_structure.json")

    vision_map = _build_vision_map(step3)
    blocks = _merge_blocks(step1, step4, step2, vision_map)

    # ── Charts (combined raster + vector) ────────────────────────────────────
    raster_charts = []
    for img in step1.get("images", []):
        if img.get("is_chart") or img.get("picture_class", "").lower() in (
            "chart", "bar_chart", "line_chart", "pie_chart", "scatter_chart", "plot"
        ):
            vr = vision_map.get(img.get("image_path", ""))
            raster_charts.append({**img, "vision_result": vr})

    vector_charts = []
    for chart in step2.get("charts", []):
        vr = vision_map.get(chart.get("image_path", ""))
        vector_charts.append({**chart, "vision_result": vr})

    # ── Non-chart images ─────────────────────────────────────────────────────
    images = [
        img for img in step1.get("images", [])
        if not img.get("is_chart")
        and img.get("picture_class", "").lower() not in (
            "chart", "bar_chart", "line_chart", "pie_chart", "plot"
        )
    ]

    # ── Warnings ──────────────────────────────────────────────────────────────
    warnings = []
    if step1.get("source") == "pymupdf_fallback":
        warnings.append("Docling not installed — used PyMuPDF fallback (reduced accuracy)")
    if diagnostics.get("pdf_type") == "scanned":
        warnings.append("Scanned PDF detected — text accuracy depends on OCR quality")
    if diagnostics.get("font_health", {}).get("status") == "degraded":
        broken = diagnostics["font_health"].get("broken_fonts", [])
        warnings.append(f"Non-embedded fonts detected ({broken[:3]}) — text may be garbled in places")
    if step2.get("charts") and step3.get("skipped"):
        warnings.append("Vector charts detected but vision analysis was skipped")
    if diagnostics.get("has_embedded_files"):
        warnings.append(f"Embedded files not extracted: {diagnostics['has_embedded_files']}")
    if step1.get("docling_error"):
        warnings.append(f"Docling error (fallback used): {step1['docling_error']}")

    # ── Quality score ─────────────────────────────────────────────────────────
    quality = _quality_score(diagnostics, step1, step2, step3, step4)

    # ── Final unified document ────────────────────────────────────────────────
    unified = {
        "meta": {
            "filename": diagnostics.get("filename", Path(pdf_path).name),
            "pdf_path": pdf_path,
            "page_count": diagnostics.get("page_count", 0),
            "pdf_type": diagnostics.get("pdf_type", "unknown"),
            "extraction_date": datetime.now().isoformat(),
            "pipeline_version": PIPELINE_VERSION,
            "extraction_source": step1.get("source", "unknown"),
        },
        "quality_score": quality,
        "warnings": warnings,
        "blocks": blocks,
        "headings": step1.get("headings", []),
        "tables": step4.get("enriched_tables", []),
        "charts": {
            "raster": raster_charts,
            "vector": vector_charts,
            "total": len(raster_charts) + len(vector_charts),
        },
        "images": images,
        "list_items": step1.get("list_items", []),
        "footnotes": step1.get("footnotes", []),
        "placeholders": step1.get("placeholders", []),
        "full_markdown": step1.get("full_markdown"),
        "statistics": {
            "total_blocks": len(blocks),
            "text_blocks": sum(1 for b in blocks if b.get("role") == "body"),
            "heading_count": len(step1.get("headings", [])),
            "table_count": step4.get("total_tables", 0),
            "chart_count": len(raster_charts) + len(vector_charts),
            "image_count": len(images),
            "placeholder_count": len(step1.get("placeholders", [])),
        },
    }

    out_path = out_dir / "unified_structure.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(unified, f, indent=2, ensure_ascii=False, default=str)

    print(f"[Step5] ✅ unified_structure.json written")
    print(f"        Blocks: {unified['statistics']['total_blocks']} | "
          f"Tables: {unified['statistics']['table_count']} | "
          f"Charts: {unified['statistics']['chart_count']} | "
          f"Quality: {quality['overall']}")
    if warnings:
        for w in warnings:
            print(f"  ⚠️  {w}")

    return unified


if __name__ == "__main__":
    import sys
    out = sys.argv[1] if len(sys.argv) > 1 else "pdf_output"
    base = Path(out)
    run_step5(
        output_dir=out,
        pdf_path="report.pdf",
        diagnostics=json.loads((base / "step0_diagnostics.json").read_text()),
        step1=json.loads((base / "step1_docling.json").read_text()),
        step2=json.loads((base / "step2_vector_charts.json").read_text()),
        step3=json.loads((base / "step3_vision.json").read_text()),
        step4=json.loads((base / "step4_tables.json").read_text()),
    )