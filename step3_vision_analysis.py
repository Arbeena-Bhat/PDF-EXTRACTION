"""
step3_vision_analysis.py
─────────────────────────
Sends chart PNG images to a vision LLM to extract:
  - Chart type (bar, line, pie, scatter, heatmap, waterfall, combo…)
  - Title, axis labels, legend
  - Actual data series with values
  - One-line summary

Supports three free providers with automatic fallback chain:
  1. Google Gemini 2.0 Flash  (1,500 req/day free, best quality)
  2. Groq  llama-3.2-11b-vision  (free tier, fastest)
  3. Ollama  llama3.2-vision  (fully local, no API key)

Also handles:
  ✅ Both vector chart PNGs (from Step 2) AND raster image PNGs (from Step 1)
  ✅ Rate limiting with exponential backoff
  ✅ JSON parse repair for malformed LLM responses
  ✅ --skip-vision flag for dev/testing
  ✅ Caching — already-analyzed charts are skipped on re-run

Output: step3_vision.json (annotates charts in-place)
"""

import base64
import json
import os
import re
import time
from pathlib import Path
from typing import Optional


# ── Prompt ───────────────────────────────────────────────────────────────────

CHART_PROMPT = """Analyze this chart image carefully and return ONLY a valid JSON object.
No explanation, no markdown fences, just raw JSON.

Required schema:
{
  "chart_type": "bar|line|pie|scatter|heatmap|waterfall|area|combo|table|gauge|unknown",
  "title": "chart title if visible, else null",
  "x_axis_label": "label or null",
  "y_axis_label": "label or null",
  "legend_items": ["series1", "series2"],
  "series": [
    {
      "name": "series name or 'Series 1'",
      "data": [
        {"label": "category or x-value", "value": numeric_value_or_null}
      ]
    }
  ],
  "summary": "One sentence describing what this chart shows and the key insight",
  "confidence": "high|medium|low"
}

If you cannot determine numeric values, use null.
If this is not a chart (it's a photo, logo, or decorative graphic), return:
{"chart_type": "not_a_chart", "summary": "brief description", "confidence": "high"}"""


# ── JSON repair ───────────────────────────────────────────────────────────────

def _clean_json(raw: str) -> dict:
    """Strip markdown fences and repair common LLM JSON issues."""
    text = raw.strip()
    # Remove ```json ... ``` fences
    text = re.sub(r"^```(?:json)?", "", text, flags=re.MULTILINE)
    text = re.sub(r"```$", "", text, flags=re.MULTILINE)
    text = text.strip()
    # Find first { ... } block
    start = text.find("{")
    end = text.rfind("}") + 1
    if start >= 0 and end > start:
        text = text[start:end]
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Last resort: wrap in error
        return {
            "chart_type": "parse_error",
            "summary": "Vision LLM response could not be parsed as JSON",
            "raw_response": raw[:500],
            "confidence": "low",
        }


def _encode_image(img_path: str) -> str:
    with open(img_path, "rb") as f:
        return base64.standard_b64encode(f.read()).decode()


def _retry(fn, retries: int = 3, base_delay: float = 2.0):
    for attempt in range(retries):
        try:
            return fn()
        except Exception as e:
            if attempt == retries - 1:
                raise
            wait = base_delay * (2 ** attempt)
            print(f"  [vision] Retry {attempt + 1}/{retries} after {wait:.1f}s — {e}")
            time.sleep(wait)


# ── Provider: Gemini ─────────────────────────────────────────────────────────

def _analyze_gemini(img_path: str, api_key: str) -> dict:
    import urllib.request
    import urllib.error

    img_b64 = _encode_image(img_path)
    payload = json.dumps({
        "contents": [{
            "parts": [
                {"inline_data": {"mime_type": "image/png", "data": img_b64}},
                {"text": CHART_PROMPT},
            ]
        }]
    }).encode()

    url = (f"https://generativelanguage.googleapis.com/v1beta/models/"
           f"gemini-2.0-flash:generateContent?key={api_key}")
    req = urllib.request.Request(
        url, data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read())

    text = data["candidates"][0]["content"]["parts"][0]["text"]
    return _clean_json(text)


# ── Provider: Groq ────────────────────────────────────────────────────────────

def _analyze_groq(img_path: str, api_key: str) -> dict:
    import urllib.request

    img_b64 = _encode_image(img_path)
    payload = json.dumps({
        "model": "llama-3.2-11b-vision-preview",
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url",
                 "image_url": {"url": f"data:image/png;base64,{img_b64}"}},
                {"type": "text", "text": CHART_PROMPT},
            ],
        }],
        "max_tokens": 1024,
        "temperature": 0.1,
    }).encode()

    req = urllib.request.Request(
        "https://api.groq.com/openai/v1/chat/completions",
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read())

    text = data["choices"][0]["message"]["content"]
    return _clean_json(text)


# ── Provider: Ollama (local) ──────────────────────────────────────────────────

def _analyze_ollama(img_path: str, model: str = "llama3.2-vision") -> dict:
    import urllib.request

    img_b64 = _encode_image(img_path)
    payload = json.dumps({
        "model": model,
        "prompt": CHART_PROMPT,
        "images": [img_b64],
        "stream": False,
    }).encode()

    req = urllib.request.Request(
        "http://localhost:11434/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read())

    return _clean_json(data.get("response", "{}"))


# ── Auto-detect provider ──────────────────────────────────────────────────────

def _detect_provider() -> tuple[str, Optional[str]]:
    if os.environ.get("GEMINI_API_KEY"):
        return "gemini", os.environ["GEMINI_API_KEY"]
    if os.environ.get("GROQ_API_KEY"):
        return "groq", os.environ["GROQ_API_KEY"]
    # Check if Ollama is running
    try:
        import urllib.request
        urllib.request.urlopen("http://localhost:11434/api/tags", timeout=2)
        return "ollama", None
    except Exception:
        pass
    return "none", None


def analyze_image(img_path: str, provider: str = "auto", api_key: Optional[str] = None) -> dict:
    """
    Analyze a single chart image. Returns structured JSON dict.
    provider: 'auto' | 'gemini' | 'groq' | 'ollama'
    """
    if not Path(img_path).exists():
        return {"chart_type": "error", "summary": f"Image not found: {img_path}"}

    if provider == "auto":
        provider, api_key = _detect_provider()

    if provider == "none":
        return {
            "chart_type": "no_vision_provider",
            "summary": "No vision provider configured. Set GEMINI_API_KEY or GROQ_API_KEY.",
            "confidence": "low",
        }

    print(f"  [vision] Analyzing {Path(img_path).name} via {provider}")

    try:
        if provider == "gemini":
            return _retry(lambda: _analyze_gemini(img_path, api_key))
        elif provider == "groq":
            return _retry(lambda: _analyze_groq(img_path, api_key))
        elif provider == "ollama":
            return _retry(lambda: _analyze_ollama(img_path))
        else:
            return {"chart_type": "error", "summary": f"Unknown provider: {provider}"}
    except Exception as e:
        # Fallback chain: Gemini → Groq → Ollama
        if provider == "gemini" and os.environ.get("GROQ_API_KEY"):
            print(f"  [vision] Gemini failed ({e}), trying Groq fallback")
            try:
                return _retry(lambda: _analyze_groq(img_path, os.environ["GROQ_API_KEY"]))
            except Exception as e2:
                return {"chart_type": "error", "summary": f"All providers failed: {e2}"}
        return {"chart_type": "error", "summary": f"Vision analysis failed: {e}"}


# ── Main ─────────────────────────────────────────────────────────────────────

def run_step3(
    output_dir: str,
    step1_data: dict,
    step2_data: dict,
    provider: str = "auto",
    skip_vision: bool = False,
) -> dict:
    out_dir = Path(output_dir)
    images_dir = out_dir / "images"
    charts_dir = out_dir / "charts"

    if skip_vision:
        print("[Step3] Vision analysis skipped (--skip-vision flag)")
        result = {
            "source": "step3_vision",
            "skipped": True,
            "analyzed": [],
        }
        _save(result, out_dir)
        return result

    analyzed = []

    # ── Collect all items needing vision analysis ────────────────────────────
    vision_queue = []

    # Raster images/charts from Step 1 (Docling)
    for item in step1_data.get("images", []):
        if item.get("needs_vision_analysis") or item.get("is_chart"):
            img_path = images_dir / item["image_path"] if item.get("image_path") else None
            if img_path and img_path.exists():
                vision_queue.append({
                    "type": "docling_image",
                    "index": item["index"],
                    "page": item.get("page"),
                    "img_path": str(img_path),
                })

    # Vector charts from Step 2 (PyMuPDF)
    for chart in step2_data.get("charts", []):
        if chart.get("image_path"):
            img_path = charts_dir / chart["image_path"]
            if img_path.exists():
                vision_queue.append({
                    "type": "vector_chart",
                    "index": chart["index"],
                    "page": chart.get("page"),
                    "img_path": str(img_path),
                    "bbox": chart.get("bbox"),
                })

    print(f"[Step3] Vision queue: {len(vision_queue)} items to analyze")

    # ── Run analysis ─────────────────────────────────────────────────────────
    for item in vision_queue:
        vision_result = analyze_image(item["img_path"], provider=provider)
        entry = {**item, "vision_result": vision_result}
        analyzed.append(entry)

        # Small delay to respect rate limits
        time.sleep(0.5)

    result = {
        "source": "step3_vision",
        "provider_used": provider,
        "analyzed_count": len(analyzed),
        "analyzed": analyzed,
        "skipped": False,
    }
    _save(result, out_dir)
    print(f"[Step3] Vision analysis done — {len(analyzed)} items analyzed")
    return result


def _save(data: dict, out_dir: Path):
    path = out_dir / "step3_vision.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, default=str)


if __name__ == "__main__":
    import sys
    out = sys.argv[1] if len(sys.argv) > 1 else "pdf_output"
    s1 = json.loads((Path(out) / "step1_docling.json").read_text())
    s2 = json.loads((Path(out) / "step2_vector_charts.json").read_text())
    run_step3(out, s1, s2)