"""
Server-ready Gemini pipeline for DashboardQA.

Drop this file next to server.py. It does NOT start a server and has no global
side effects at import time. Public API:

    gemini_available()                      -> bool
    backend_info()                          -> dict (safe to expose; never contains the key)
    answer_question(image_bytes, question, strict=False) -> dict
    generate_report(image_bytes, instruction="")         -> dict

Errors (all subclass PipelineError):
    NotConfigured   no API key
    QuotaExhausted  daily/rate quota used up (map to HTTP 429)
    PipelineError   anything else (map to HTTP 502)

Configuration (environment variables; never hard-code keys):
    GEMINI_API_KEY (or GOOGLE_API_KEY)
    GEMINI_MODELS     comma list, best first   [gemini-3.8-flash,gemini-3.6-flash,gemini-2.5-flash]
    GEMINI_MAX_RPM    client-side throttle     [10]
    DQA_MAX_SIDE      longest image side sent  [2048]
    TESSERACT_CMD     path to tesseract.exe on Windows (optional; OCR is skipped if unavailable)
"""
import hashlib
import io
import json
import os
import re
import threading
import time
from collections import OrderedDict

GEMINI_MODELS = [m.strip() for m in os.environ.get(
    "GEMINI_MODELS", "gemini-3.8-flash,gemini-3.6-flash,gemini-2.5-flash").split(",") if m.strip()]
MAX_RPM = int(os.environ.get("GEMINI_MAX_RPM", "10"))
MAX_SIDE = int(os.environ.get("DQA_MAX_SIDE", "2048"))
MAX_OUTPUT_TOKENS = 4096      # generous: Gemini "thinking" tokens count against this
MAX_RETRIES = 6
RETRY_BASE_SECONDS = 4
OCR_MAX_CHARS = 1500
CACHE_SIZE = 64


class PipelineError(Exception):
    pass


class NotConfigured(PipelineError):
    pass


class QuotaExhausted(PipelineError):
    pass


# ---------------------------------------------------------------- config / client
def _api_key():
    return os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""


def gemini_available():
    return bool(_api_key())


def backend_info():
    return {"backend": "gemini", "configured": gemini_available(),
            "model": GEMINI_MODELS[_MODEL_IDX] if GEMINI_MODELS else None}


_CLIENT = None
_MODEL_IDX = 0
_LOCK = threading.Lock()


class _RateLimiter:
    def __init__(self, rpm):
        self.interval = 60.0 / max(rpm, 1)
        self.next = 0.0
        self.lock = threading.Lock()

    def wait(self):
        with self.lock:
            now = time.monotonic()
            t = max(now, self.next)
            self.next = t + self.interval
        if t > now:
            time.sleep(t - now)


_LIMITER = _RateLimiter(MAX_RPM)


def _client():
    global _CLIENT
    if _CLIENT is None:
        if not gemini_available():
            raise NotConfigured("GEMINI_API_KEY is not set.")
        from google import genai
        _CLIENT = genai.Client(api_key=_api_key())
    return _CLIENT


# ---------------------------------------------------------------- image + OCR
def prepare_image(image_bytes):
    """Validate, downscale if huge, re-encode as PNG. Returns (mime, bytes, PIL.Image)."""
    from PIL import Image
    try:
        img = Image.open(io.BytesIO(image_bytes))
        img.load()
        img = img.convert("RGB")
    except Exception as e:
        raise PipelineError(f"Could not read image: {type(e).__name__}") from e
    w, h = img.size
    s = MAX_SIDE / max(w, h)
    if s < 1:
        img = img.resize((int(w * s), int(h * s)), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, "PNG")
    mime = "image/png"
    if buf.tell() > 15_000_000:
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=90)
        mime = "image/jpeg"
    return mime, buf.getvalue(), img


def ocr_text(img):
    """Best-effort Tesseract OCR; returns '' if Tesseract/pytesseract is unavailable."""
    try:
        import pytesseract
        from PIL import ImageOps, ImageStat, Image
        if os.environ.get("TESSERACT_CMD"):
            pytesseract.pytesseract.tesseract_cmd = os.environ["TESSERACT_CMD"]
        g = img.convert("L")
        if ImageStat.Stat(g).mean[0] < 110:              # dark-mode dashboard
            g = ImageOps.invert(g)
        if g.width < 1600:
            g = g.resize((g.width * 2, g.height * 2), Image.LANCZOS)
        return pytesseract.image_to_string(g, config="--oem 3 --psm 11").strip()[:OCR_MAX_CHARS]
    except Exception:
        return ""


def _tokens(t):
    return re.findall(r"[a-z0-9]+", str(t).lower())


# ---------------------------------------------------------------- Gemini call
def _sdk_call(model, mime, data, prompt, system, json_mode):
    from google.genai import types
    kw = dict(system_instruction=system, temperature=0.0, max_output_tokens=MAX_OUTPUT_TOKENS)
    if json_mode:
        kw["response_mime_type"] = "application/json"
    resp = _client().models.generate_content(
        model=model,
        contents=([prompt] if data is None else [types.Part.from_bytes(data=data, mime_type=mime), prompt]),
        config=types.GenerateContentConfig(**kw))
    return (resp.text or "").strip()


def _call(mime, data, prompt, system, json_mode=True):
    global _MODEL_IDX
    if not gemini_available():
        raise NotConfigured("GEMINI_API_KEY is not set.")
    last = ""
    for attempt in range(MAX_RETRIES):
        _LIMITER.wait()
        with _LOCK:
            model = GEMINI_MODELS[_MODEL_IDX]
        try:
            return model, _sdk_call(model, mime, data, prompt, system, json_mode)
        except PipelineError:
            raise
        except Exception as e:
            msg, code, low = str(e), getattr(e, "code", None), str(e).lower()
            last = msg[:200]
            if code == 429 or "resource_exhausted" in low:
                if re.search(r"per ?day|daily", msg, re.I):
                    raise QuotaExhausted("Daily Gemini quota reached. Try again after the reset "
                                         "(midnight Pacific time) or enable billing.") from e
                m = re.search(r"retry\w*\D{0,20}(\d+(?:\.\d+)?)\s*s", msg, re.I)
                time.sleep(float(m.group(1)) + 1 if m else RETRY_BASE_SECONDS * (2 ** min(attempt, 4)))
                continue
            if code in (500, 502, 503, 504) or "unavailable" in low or "overloaded" in low:
                time.sleep(RETRY_BASE_SECONDS * (2 ** min(attempt, 4)))
                continue
            if code == 404 or "not found" in low or "not supported" in low:
                with _LOCK:
                    if _MODEL_IDX + 1 < len(GEMINI_MODELS) and GEMINI_MODELS[_MODEL_IDX] == model:
                        _MODEL_IDX += 1
                        continue
                    if GEMINI_MODELS[_MODEL_IDX] != model:
                        continue
                raise PipelineError(f"No usable Gemini model: {last}") from e
            if code in (401, 403) or "api key" in low:
                raise PipelineError("Gemini rejected the API key or access.") from e
            raise PipelineError(f"Gemini error: {last}") from e
    raise PipelineError(f"Gemini did not respond after retries: {last}")


def _parse_json(text):
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    try:
        return json.loads(t)
    except Exception:
        m = re.search(r"\{.*\}", t, re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                pass
    return None


# ---------------------------------------------------------------- tiny LRU cache
_CACHE = OrderedDict()
_CACHE_LOCK = threading.Lock()


def _cached(key, fn):
    with _CACHE_LOCK:
        if key in _CACHE:
            _CACHE.move_to_end(key)
            hit = dict(_CACHE[key])
            hit["cached"] = True
            return hit
    out = fn()
    with _CACHE_LOCK:
        _CACHE[key] = out
        while len(_CACHE) > CACHE_SIZE:
            _CACHE.popitem(last=False)
    out = dict(out)
    out["cached"] = False
    return out


def clear_cache():
    with _CACHE_LOCK:
        _CACHE.clear()


# ---------------------------------------------------------------- question answering
QA_SYSTEM = ("You read dashboard and app screenshots and answer questions about them precisely. "
             "Only use information visible in the image.")


def answer_question(image_bytes, question, strict=False):
    """Returns {answer, abstained, reason, confidence(None), ocr_match, backend, model, elapsed_s, cached}.

    `confidence` is always None: Gemini gives no calibrated probability. `ocr_match` (0..1) is the share
    of answer tokens that Tesseract also found in the image; None if OCR is unavailable.
    strict=True additionally abstains when ocr_match < 0.5 (use for the stricter abstention setting).
    """
    question = (question or "").strip()
    if not question:
        raise PipelineError("Question is empty.")
    key = ("qa", hashlib.sha256(image_bytes).hexdigest(), question.lower(), bool(strict))

    def run():
        t0 = time.time()
        mime, data, img = prepare_image(image_bytes)
        ocr = ocr_text(img)
        prompt = (
            f"Question: {question}\n\n"
            + (f"OCR text of the screenshot (may contain errors; the image is the source of truth):\n{ocr}\n\n"
               if ocr else "")
            + 'Reply as JSON: {"answer": "<short answer copied exactly as shown>", "found": true|false}. '
              'Set found=false and answer="" if the image does not show the information '
              '(for example calculations or general knowledge that is not displayed).')
        model, raw = _call(mime, data, prompt, QA_SYSTEM, json_mode=True)
        obj = _parse_json(raw)
        if isinstance(obj, dict):
            answer = str(obj.get("answer", "") or "").strip()
            found = bool(obj.get("found", bool(answer)))
        else:                                             # model ignored the format
            answer, found = raw.strip().split("\n")[0].strip(), bool(raw.strip())
        match = None
        if ocr and answer:
            at = _tokens(answer)
            ot = set(_tokens(ocr))
            match = round(sum(t in ot for t in at) / len(at), 3) if at else None
        abstained, reason = False, ""
        if not found or not answer:
            abstained, reason = True, "not_visible_in_image"
        elif strict and match is not None and match < 0.5 and answer.lower() not in ("yes", "no"):
            abstained, reason = True, "not_verified_by_ocr"
        return {"answer": "" if abstained else answer, "abstained": abstained, "reason": reason,
                "confidence": None, "ocr_match": match, "backend": "gemini", "model": model,
                "elapsed_s": round(time.time() - t0, 2)}

    return _cached(key, run)


# ---------------------------------------------------------------- report generation
REPORT_SYSTEM = ("You are a careful analyst writing a factual report about a dashboard screenshot. "
                 "Report only what is visible. If a value is unreadable write \"unclear\". Never invent numbers.")

REPORT_SCHEMA_HINT = """Return JSON with exactly these keys:
{
 "title": "dashboard title or a short descriptive title",
 "summary": "2-3 sentence factual overview",
 "filters": ["visible filters / date ranges / selected options"],
 "kpis": [{"label": "...", "value": "...", "change": "... or null"}],
 "charts": [{"title": "...", "type": "bar|line|pie|table|map|other", "takeaway": "one factual sentence"}],
 "anomalies": ["notable outliers, spikes, drops, or inconsistencies actually visible"],
 "caveats": ["things that are unclear, cropped, or could not be verified"]
}
Use empty lists where nothing applies."""


def report_to_markdown(r):
    L = [f"# {r.get('title') or 'Dashboard report'}", "", r.get("summary", "").strip(), ""]
    if r.get("filters"):
        L += ["**Filters:** " + "; ".join(map(str, r["filters"])), ""]
    if r.get("kpis"):
        L += ["## Key metrics"]
        for k in r["kpis"]:
            ch = f" ({k['change']})" if k.get("change") else ""
            L.append(f"- **{k.get('label', '?')}:** {k.get('value', 'unclear')}{ch}")
        L.append("")
    if r.get("charts"):
        L += ["## Charts"]
        for c in r["charts"]:
            L.append(f"- **{c.get('title', 'Untitled')}** ({c.get('type', 'other')}): {c.get('takeaway', '')}")
        L.append("")
    if r.get("anomalies"):
        L += ["## Anomalies"] + [f"- {a}" for a in r["anomalies"]] + [""]
    if r.get("caveats"):
        L += ["## Caveats"] + [f"- {c}" for c in r["caveats"]] + [""]
    return "\n".join(L).strip()


def generate_report(image_bytes, instruction=""):
    """Returns {report (dict), report_markdown, backend, model, elapsed_s, cached}."""
    instruction = (instruction or "").strip() or "Give a brief report on the uploaded image."
    key = ("report", hashlib.sha256(image_bytes).hexdigest(), instruction.lower())

    def run():
        t0 = time.time()
        mime, data, img = prepare_image(image_bytes)
        ocr = ocr_text(img)
        prompt = (f"Task: {instruction}\n\n"
                  + (f"OCR text of the screenshot (use it to double-check exact numbers and labels):\n{ocr}\n\n"
                     if ocr else "")
                  + REPORT_SCHEMA_HINT)
        model, raw = _call(mime, data, prompt, REPORT_SYSTEM, json_mode=True)
        obj = _parse_json(raw)
        if not isinstance(obj, dict):
            obj = {"title": "Dashboard report", "summary": raw.strip()[:1500], "filters": [], "kpis": [],
                   "charts": [], "anomalies": [], "caveats": ["The model did not return structured output."]}
        return {"report": obj, "report_markdown": report_to_markdown(obj), "backend": "gemini",
                "model": model, "elapsed_s": round(time.time() - t0, 2)}

    return _cached(key, run)
