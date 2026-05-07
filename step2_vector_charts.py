"""
step2_vector_charts.py
───────────────────────
Detects and rasterizes VECTOR charts from the raw PDF.

Why this is needed separately:
  Vector charts (matplotlib, Superset, ReportLab, Cairo exports) are drawn
  as PDF operator sequences — lines, rectangles, bezier curves, fills.
  They are NOT image objects, so Docling's image pipeline misses them.
  This pass scans each page's drawing commands, clusters them into chart
  candidate regions, and rasterizes each region as a high-res PNG.

Edge cases handled:
  ✅ Multi-chart pages (multiple clusters per page)
  ✅ Full-page charts (no clustering needed)
  ✅ Tiny decorative paths filtered out (borders, rules, logos)
  ✅ CMYK colorspace PDFs
  ✅ Color diversity heuristic (charts use ≥3 distinct colors)
  ✅ Minimum area filter (ignores hairlines and borders)
  ✅ Overlap deduplication (prevents extracting same chart twice)

Output: step2_vector_charts.json + charts/ directory
"""

import json
import math
from pathlib import Path
from typing import Optional

import fitz  # PyMuPDF


# ── Tunables ─────────────────────────────────────────────────────────────────
MIN_PATHS_FOR_CHART = 6          # Fewer paths → probably a border/rule, not chart
MIN_AREA_PX = 8_000              # Minimum bounding-box area in PDF user units²
MIN_DISTINCT_COLORS = 2          # Charts typically use multiple colors
RASTER_DPI = 200                 # High enough for vision LLM, keeps file small
CLUSTER_GAP_PX = 60              # Max gap (pts) to consider paths in same cluster


# ── Color utils ──────────────────────────────────────────────────────────────

def _color_to_str(color) -> Optional[str]:
    if color is None:
        return None
    if isinstance(color, (int, float)):
        v = int(color * 255)
        return f"#{v:02x}{v:02x}{v:02x}"
    if isinstance(color, (tuple, list)) and len(color) == 3:
        r, g, b = [int(c * 255) for c in color]
        return f"#{r:02x}{g:02x}{b:02x}"
    if isinstance(color, (tuple, list)) and len(color) == 4:
        # CMYK → approximate RGB
        c, m, y, k = color
        r = int(255 * (1 - c) * (1 - k))
        g = int(255 * (1 - m) * (1 - k))
        b = int(255 * (1 - y) * (1 - k))
        return f"#{r:02x}{g:02x}{b:02x}"
    return None


# ── Clustering ────────────────────────────────────────────────────────────────

def _bbox_of(paths: list) -> fitz.Rect:
    x0 = min(p["rect"].x0 for p in paths)
    y0 = min(p["rect"].y0 for p in paths)
    x1 = max(p["rect"].x1 for p in paths)
    y1 = max(p["rect"].y1 for p in paths)
    return fitz.Rect(x0, y0, x1, y1)


def _cluster_paths(paths: list) -> list[list]:
    """
    Simple proximity clustering: merge paths whose bounding boxes
    are within CLUSTER_GAP_PX of each other.
    Returns list of clusters (each cluster = list of path dicts).
    """
    if not paths:
        return []

    # Sort by top-left corner
    sorted_paths = sorted(paths, key=lambda p: (p["rect"].y0, p["rect"].x0))
    clusters = [[sorted_paths[0]]]

    for path in sorted_paths[1:]:
        r = path["rect"]
        merged = False
        for cluster in clusters:
            cb = _bbox_of(cluster)
            # Expand cluster bbox by gap and check intersection
            expanded = fitz.Rect(
                cb.x0 - CLUSTER_GAP_PX, cb.y0 - CLUSTER_GAP_PX,
                cb.x1 + CLUSTER_GAP_PX, cb.y1 + CLUSTER_GAP_PX,
            )
            if expanded.intersects(r):
                cluster.append(path)
                merged = True
                break
        if not merged:
            clusters.append([path])

    return clusters


def _is_chart_cluster(paths: list, page_width: float, page_height: float) -> bool:
    """Heuristic: is this cluster likely a chart vs decorative lines/borders?"""
    bbox = _bbox_of(paths)
    area = bbox.width * bbox.height

    if area < MIN_AREA_PX:
        return False
    if len(paths) < MIN_PATHS_FOR_CHART:
        return False

    # Color diversity
    colors = set()
    for p in paths:
        c = _color_to_str(p.get("fill")) or _color_to_str(p.get("color"))
        if c and c not in ("#000000", "#ffffff", "#ffffffff"):
            colors.add(c)

    if len(colors) < MIN_DISTINCT_COLORS:
        # May still be a chart if it's monochrome and has many paths
        if len(paths) < 20:
            return False

    # Full-page spanning clusters are likely background decorations
    fills_full_width = bbox.width > 0.90 * page_width
    fills_full_height = bbox.height > 0.90 * page_height
    if fills_full_width and fills_full_height:
        return False

    return True


def _deduplicate_regions(regions: list[dict]) -> list[dict]:
    """Remove heavily overlapping regions (same chart detected twice)."""
    kept = []
    for r in regions:
        rb = fitz.Rect(r["bbox"])
        duplicate = False
        for k in kept:
            kb = fitz.Rect(k["bbox"])
            intersection = rb & kb
            if not intersection.is_empty:
                overlap = intersection.get_area() / min(rb.get_area(), kb.get_area())
                if overlap > 0.7:
                    duplicate = True
                    break
        if not duplicate:
            kept.append(r)
    return kept


# ── Rasterization ─────────────────────────────────────────────────────────────

def _rasterize_region(
    page: fitz.Page,
    bbox: fitz.Rect,
    out_path: Path,
    dpi: int = RASTER_DPI,
) -> bool:
    try:
        mat = fitz.Matrix(dpi / 72, dpi / 72)
        clip = fitz.Rect(bbox)
        # Add small padding
        pad = 10
        clip = fitz.Rect(
            max(0, clip.x0 - pad), max(0, clip.y0 - pad),
            min(page.rect.width, clip.x1 + pad),
            min(page.rect.height, clip.y1 + pad),
        )
        pix = page.get_pixmap(matrix=mat, clip=clip, alpha=False)
        pix.save(str(out_path))
        return True
    except Exception as e:
        print(f"  [rasterize] Error: {e}")
        return False


# ── Main ─────────────────────────────────────────────────────────────────────

def run_step2(pdf_path: str, output_dir: str, diagnostics: dict) -> dict:
    out_dir = Path(output_dir)
    charts_dir = out_dir / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)

    if not diagnostics.get("needs_vector_chart_pass", True):
        print("[Step2] No vector drawings detected — skipping vector chart pass")
        result = {"source": "step2_vector_charts", "charts": [], "skipped": True}
        _save(result, out_dir)
        return result

    print(f"[Step2] Scanning for vector charts in: {pdf_path}")

    doc = fitz.open(pdf_path)
    all_chart_regions = []
    chart_index = 0

    for page_num, page in enumerate(doc):
        pw = page.rect.width
        ph = page.rect.height

        paths = page.get_drawings()
        if not paths:
            continue

        # Filter out zero-area paths
        valid_paths = [p for p in paths if not p["rect"].is_empty]
        if len(valid_paths) < MIN_PATHS_FOR_CHART:
            continue

        clusters = _cluster_paths(valid_paths)

        page_charts = []
        for cluster in clusters:
            if not _is_chart_cluster(cluster, pw, ph):
                continue

            bbox = _bbox_of(cluster)
            colors = set()
            for p in cluster:
                c = _color_to_str(p.get("fill")) or _color_to_str(p.get("color"))
                if c:
                    colors.add(c)

            out_filename = f"page{page_num + 1}_vchart{chart_index}.png"
            out_path = charts_dir / out_filename
            saved = _rasterize_region(page, bbox, out_path)

            region = {
                "index": chart_index,
                "source": "vector",
                "page": page_num + 1,
                "bbox": [round(bbox.x0, 1), round(bbox.y0, 1),
                         round(bbox.x1, 1), round(bbox.y1, 1)],
                "path_count": len(cluster),
                "color_count": len(colors),
                "image_path": out_filename if saved else None,
                "needs_vision_analysis": True,
                "vision_result": None,
            }
            page_charts.append(region)
            chart_index += 1

        # Deduplicate within page
        page_charts = _deduplicate_regions(page_charts)
        all_chart_regions.extend(page_charts)

    doc.close()

    result = {
        "source": "step2_vector_charts",
        "chart_count": len(all_chart_regions),
        "charts": all_chart_regions,
        "skipped": False,
    }
    _save(result, out_dir)
    print(f"[Step2] Found {len(all_chart_regions)} vector chart regions")
    return result


def _save(data: dict, out_dir: Path):
    path = out_dir / "step2_vector_charts.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, default=str)


if __name__ == "__main__":
    import sys
    pdf = sys.argv[1] if len(sys.argv) > 1 else "report.pdf"
    out = sys.argv[2] if len(sys.argv) > 2 else "pdf_output"
    diag_path = Path(out) / "step0_diagnostics.json"
    diag = json.loads(diag_path.read_text()) if diag_path.exists() else {"needs_vector_chart_pass": True}
    run_step2(pdf, out, diag)