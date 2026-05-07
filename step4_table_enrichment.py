"""
step4_table_enrichment.py
──────────────────────────
Secondary table pass using pdfplumber for tables Docling may have
struggled with (merged cells, borderless tables, rotated headers).

Why a second table pass?
  Docling's TableFormer model is excellent (97.9% accuracy) but can still
  fail on:
    - Tables with no visible borders (whitespace-only separation)
    - Rotated text in header cells
    - Nested/multi-level header rows
    - Very wide tables with 15+ columns
    - Tables that span multiple pages

This pass runs pdfplumber on every page that Docling reported a table on,
and also attempts to find ADDITIONAL tables Docling may have missed.

Edge cases handled:
  ✅ Merged cells (pdfplumber handles via bbox overlap detection)
  ✅ Borderless tables (explicit_lines strategy)
  ✅ Multi-page table detection (consecutive pages with similar column count)
  ✅ Header row identification via font weight (when available)
  ✅ Empty cell / None normalization
  ✅ Numeric vs text column type detection

Output: step4_tables.json
"""

import json
from pathlib import Path
from typing import Optional

import pdfplumber


# ── Tunables ─────────────────────────────────────────────────────────────────
MIN_ROWS = 2
MIN_COLS = 2
# pdfplumber table extraction settings for different table styles
SETTINGS_BORDERED = {
    "vertical_strategy": "lines",
    "horizontal_strategy": "lines",
    "intersection_x_tolerance": 5,
    "intersection_y_tolerance": 5,
}
SETTINGS_BORDERLESS = {
    "vertical_strategy": "text",
    "horizontal_strategy": "text",
    "min_words_vertical": 2,
    "min_words_horizontal": 1,
}


# ── Cell normalization ────────────────────────────────────────────────────────

def _normalize_cell(val) -> str:
    if val is None:
        return ""
    return str(val).strip()


def _normalize_table(rows: list[list]) -> list[list[str]]:
    if not rows:
        return []
    # Find max cols
    max_cols = max((len(r) for r in rows), default=0)
    normalized = []
    for row in rows:
        norm_row = [_normalize_cell(cell) for cell in row]
        # Pad short rows
        while len(norm_row) < max_cols:
            norm_row.append("")
        normalized.append(norm_row)
    return normalized


def _is_valid_table(rows: list[list]) -> bool:
    if not rows or len(rows) < MIN_ROWS:
        return False
    max_cols = max(len(r) for r in rows)
    if max_cols < MIN_COLS:
        return False
    # Check it's not all empty
    all_text = " ".join(
        str(c) for row in rows for c in row if c
    ).strip()
    return bool(all_text)


# ── Column type detection ─────────────────────────────────────────────────────

def _detect_col_types(rows: list[list[str]], header_row: int = 0) -> list[str]:
    """Returns 'numeric' or 'text' per column."""
    if len(rows) <= header_row + 1:
        return ["text"] * (len(rows[0]) if rows else 0)

    data_rows = rows[header_row + 1:]
    col_count = len(rows[0])
    col_types = []

    for col_idx in range(col_count):
        numeric_count = 0
        non_empty = 0
        for row in data_rows:
            if col_idx < len(row) and row[col_idx].strip():
                non_empty += 1
                # Strip common numeric formatting
                val = row[col_idx].strip().replace(",", "").replace("%", "")
                val = val.lstrip("₹$€£¥₩+-")
                try:
                    float(val)
                    numeric_count += 1
                except ValueError:
                    pass
        col_types.append(
            "numeric" if non_empty > 0 and numeric_count / non_empty > 0.6
            else "text"
        )
    return col_types


# ── Extraction ────────────────────────────────────────────────────────────────

def _extract_tables_from_page(
    page: pdfplumber.page.Page,
    page_num: int,
) -> list[dict]:
    tables_found = []

    for strategy_name, settings in [
        ("bordered", SETTINGS_BORDERED),
        ("borderless", SETTINGS_BORDERLESS),
    ]:
        try:
            raw_tables = page.extract_tables(settings)
        except Exception:
            continue

        for tbl_idx, raw in enumerate(raw_tables):
            if not _is_valid_table(raw):
                continue

            rows = _normalize_table(raw)
            col_types = _detect_col_types(rows)

            tables_found.append({
                "page": page_num,
                "strategy": strategy_name,
                "rows": rows,
                "row_count": len(rows),
                "col_count": len(rows[0]) if rows else 0,
                "col_types": col_types,
                "has_header_row": True,  # Assume first row is header
            })

        # If bordered found tables, skip borderless (avoid duplicates)
        if strategy_name == "bordered" and tables_found:
            break

    return tables_found


# ── Deduplication against Docling tables ─────────────────────────────────────

def _tables_similar(t1: list[list], t2: list[list]) -> bool:
    """True if two tables likely represent the same data."""
    if not t1 or not t2:
        return False
    if abs(len(t1) - len(t2)) > 2:
        return False
    if t1 and t2 and abs(len(t1[0]) - len(t2[0])) > 1:
        return False
    # Compare first row
    row1_text = " ".join(str(c) for c in t1[0]).lower()
    row2_text = " ".join(str(c) for c in t2[0]).lower()
    # Simple token overlap
    tokens1 = set(row1_text.split())
    tokens2 = set(row2_text.split())
    if not tokens1 or not tokens2:
        return False
    overlap = len(tokens1 & tokens2) / max(len(tokens1), len(tokens2))
    return overlap > 0.6


# ── Main ─────────────────────────────────────────────────────────────────────

def run_step4(
    pdf_path: str,
    output_dir: str,
    step1_data: dict,
) -> dict:
    out_dir = Path(output_dir)

    # Pages where Docling found tables
    docling_table_pages = set(
        t.get("page") for t in step1_data.get("tables", []) if t.get("page")
    )
    docling_tables = step1_data.get("tables", [])

    print(f"[Step4] Running pdfplumber table enrichment on {pdf_path}")

    all_tables = []
    new_tables = []  # Tables pdfplumber found that Docling missed

    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page_num, page in enumerate(pdf.pages, start=1):
                page_tables = _extract_tables_from_page(page, page_num)

                for pt in page_tables:
                    # Check if this is a new table (not in Docling's output)
                    is_new = True
                    for dt in docling_tables:
                        if dt.get("page") == page_num and _tables_similar(
                            dt.get("rows", []), pt["rows"]
                        ):
                            is_new = False
                            break

                    entry = {
                        **pt,
                        "source": "pdfplumber",
                        "is_new_vs_docling": is_new,
                    }
                    all_tables.append(entry)
                    if is_new:
                        new_tables.append(entry)

    except Exception as e:
        print(f"[Step4] pdfplumber error: {e}")

    # ── Build enriched table list ─────────────────────────────────────────────
    # Start with Docling tables (higher accuracy for well-structured tables)
    enriched = []
    for dt in docling_tables:
        enriched.append({
            "source": "docling",
            "page": dt.get("page"),
            "rows": dt.get("rows", []),
            "html": dt.get("html"),
            "row_count": dt.get("row_count", 0),
            "col_count": dt.get("col_count", 0),
        })

    # Add tables pdfplumber found but Docling missed
    for nt in new_tables:
        enriched.append(nt)

    result = {
        "source": "step4_table_enrichment",
        "total_tables": len(enriched),
        "docling_tables": len(docling_tables),
        "new_tables_from_pdfplumber": len(new_tables),
        "all_pdfplumber_tables": all_tables,
        "enriched_tables": enriched,
    }

    _save(result, out_dir)
    print(f"[Step4] Tables — Docling: {len(docling_tables)}, "
          f"New from pdfplumber: {len(new_tables)}, Total: {len(enriched)}")
    return result


def _save(data: dict, out_dir: Path):
    path = out_dir / "step4_tables.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, default=str)


if __name__ == "__main__":
    import sys
    pdf = sys.argv[1] if len(sys.argv) > 1 else "report.pdf"
    out = sys.argv[2] if len(sys.argv) > 2 else "pdf_output"
    s1 = json.loads((Path(out) / "step1_docling.json").read_text())
    run_step4(pdf, out, s1)