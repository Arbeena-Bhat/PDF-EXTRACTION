"""
step0_diagnostics.py
────────────────────
Classifies the incoming PDF before any extraction runs.
Determines: PDF type, text extractability, presence of images/charts,
encryption, corruption, font health, embedded attachments.

Output: diagnostics.json  ←  read by every subsequent step to decide strategy.
"""

import fitz  # PyMuPDF
import json
import os
import subprocess
from pathlib import Path
from pypdf import PdfReader
from pypdf.errors import PdfReadError


# ── Helpers ──────────────────────────────────────────────────────────────────

def _run(cmd: list[str]) -> str:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        return r.stdout.strip()
    except Exception:
        return ""


def _text_coverage(doc: fitz.Document, sample_pages: int = 5) -> float:
    """Fraction of sampled pages that have extractable text."""
    pages_with_text = 0
    check = min(sample_pages, len(doc))
    for i in range(check):
        page = doc[i]
        txt = page.get_text("text").strip()
        if len(txt) > 20:
            pages_with_text += 1
    return pages_with_text / check if check > 0 else 0.0


def _has_vector_drawings(doc: fitz.Document, sample_pages: int = 5) -> bool:
    """Check if any page has significant vector drawing commands (charts/diagrams)."""
    for i in range(min(sample_pages, len(doc))):
        paths = doc[i].get_drawings()
        if len(paths) >= 5:
            return True
    return False


def _has_raster_images(doc: fitz.Document) -> bool:
    for page in doc:
        if page.get_images(full=False):
            return True
    return False


def _font_health(pdf_path: str) -> dict:
    """Check font embedding — critical for text extraction quality."""
    raw = _run(["pdffonts", pdf_path])
    if not raw:
        return {"status": "unknown", "broken_fonts": []}
    lines = raw.strip().split("\n")[2:]  # skip header rows
    broken = []
    for line in lines:
        parts = line.split()
        if len(parts) >= 5:
            emb = parts[4]  # 'yes' or 'no'
            if emb == "no":
                broken.append(parts[0])
    return {
        "status": "ok" if not broken else "degraded",
        "broken_fonts": broken[:10],  # cap list length
    }


def _check_encrypted(pdf_path: str) -> dict:
    try:
        reader = PdfReader(pdf_path)
        if reader.is_encrypted:
            # Try empty password (many PDFs use this as a formality)
            ok = reader.decrypt("")
            return {"encrypted": True, "decryptable_empty_pwd": ok > 0}
        return {"encrypted": False, "decryptable_empty_pwd": True}
    except PdfReadError:
        return {"encrypted": "unknown", "decryptable_empty_pwd": False}


def _check_embedded_files(pdf_path: str) -> list[str]:
    raw = _run(["pdfdetach", "-list", pdf_path])
    if not raw or "no attachments" in raw.lower():
        return []
    return [line.strip() for line in raw.splitlines() if line.strip()]


# ── PDF Type Classification ───────────────────────────────────────────────────

def classify_pdf(
    text_coverage: float,
    has_raster: bool,
    has_vector: bool,
    encrypted: bool,
) -> str:
    """
    Returns one of:
        'text_native'   - Generated PDF, full text extraction works
        'scanned'       - Image-only, needs OCR
        'mixed'         - Some text pages + some scanned pages
        'slide_deck'    - Dense visual layout (PPTX export)
        'encrypted'     - Cannot read without password
        'corrupt'       - Unreadable
    """
    if encrypted:
        return "encrypted"
    if text_coverage >= 0.85:
        return "text_native"
    elif text_coverage <= 0.10:
        return "scanned"
    else:
        return "mixed"


# ── Main ─────────────────────────────────────────────────────────────────────

def run_diagnostics(pdf_path: str, output_dir: str) -> dict:
    pdf_path = str(Path(pdf_path).resolve())
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    result = {
        "pdf_path": pdf_path,
        "filename": Path(pdf_path).name,
        "status": "ok",
        "error": None,
        "page_count": 0,
        "file_size_kb": round(os.path.getsize(pdf_path) / 1024, 1),
        "pdf_type": "unknown",
        "text_coverage": 0.0,
        "has_raster_images": False,
        "has_vector_drawings": False,
        "has_embedded_files": [],
        "font_health": {},
        "encryption": {},
        "recommended_strategy": "docling_hi_res",
        "needs_ocr": False,
        "needs_vector_chart_pass": False,
    }

    # ── Encryption check ─────────────────────────────────────────────────────
    enc = _check_encrypted(pdf_path)
    result["encryption"] = enc
    if enc["encrypted"] and not enc["decryptable_empty_pwd"]:
        result["status"] = "error"
        result["error"] = "PDF is password-protected. Provide password to proceed."
        result["pdf_type"] = "encrypted"
        _save(result, out_dir)
        return result

    # ── Open with PyMuPDF ────────────────────────────────────────────────────
    try:
        doc = fitz.open(pdf_path)
    except Exception as e:
        result["status"] = "error"
        result["error"] = f"Cannot open PDF: {e}"
        result["pdf_type"] = "corrupt"
        _save(result, out_dir)
        return result

    result["page_count"] = len(doc)

    # ── Content checks ───────────────────────────────────────────────────────
    text_cov = _text_coverage(doc)
    has_raster = _has_raster_images(doc)
    has_vector = _has_vector_drawings(doc)

    result["text_coverage"] = round(text_cov, 3)
    result["has_raster_images"] = has_raster
    result["has_vector_drawings"] = has_vector
    result["has_embedded_files"] = _check_embedded_files(pdf_path)
    result["font_health"] = _font_health(pdf_path)

    # ── Classify ─────────────────────────────────────────────────────────────
    pdf_type = classify_pdf(text_cov, has_raster, has_vector, False)
    result["pdf_type"] = pdf_type

    # ── Strategy recommendation ───────────────────────────────────────────────
    if pdf_type == "scanned":
        result["recommended_strategy"] = "docling_ocr"
        result["needs_ocr"] = True
    elif pdf_type == "mixed":
        result["recommended_strategy"] = "docling_hi_res_with_ocr"
        result["needs_ocr"] = True
    else:
        result["recommended_strategy"] = "docling_hi_res"
        result["needs_ocr"] = False

    result["needs_vector_chart_pass"] = has_vector

    doc.close()
    _save(result, out_dir)

    print(f"[Diagnostics] Type={pdf_type} | Pages={result['page_count']} | "
          f"TextCoverage={text_cov:.0%} | Raster={has_raster} | Vector={has_vector}")
    return result


def _save(data: dict, out_dir: Path):
    path = out_dir / "step0_diagnostics.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    import sys
    pdf = sys.argv[1] if len(sys.argv) > 1 else "report.pdf"
    out = sys.argv[2] if len(sys.argv) > 2 else "pdf_output"
    run_diagnostics(pdf, out)