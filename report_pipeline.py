"""
Structured dashboard report (the project pipeline):

  1. preprocess + OCR/layout   words, spatial label<->value pairs, title guess        (Tesseract, optional)
  2. structure extraction      screenshot -> JSON (title, filters, KPIs, charts, tables)  [Gemini | local model | OCR-only]
  3. validation                every KPI value cross-checked against OCR numbers; verified / unverified flags
  4. reasoning over the JSON   summary, trends, anomalies; each insight must cite KPI/chart ids (K1, C2, ...)
  5. fixed-template report     Markdown with citations, verification marks, automatic caveats

Public API
    generate_report(image_bytes, instruction="", backend=None, local_fn=None) -> dict
        backend: "gemini" | "local" | "ocr" | "auto" (default: env DQA_REPORT_BACKEND or "auto")
        local_fn(image_bytes_or_None, prompt) -> str   wraps YOUR trained model. It must return the model's text;
                 image_bytes is None for the text-only reasoning step (the wrapper may then reuse the image).
        returns {report, report_markdown, structure, validation, backend, model, elapsed_s, cached}
"""
import hashlib
import json
import os
import re
import time

import dashboard_pipeline as dp
from dashboard_pipeline import PipelineError, NotConfigured, QuotaExhausted  # noqa: F401  (re-exported)

MAX_KPIS_OCR_ONLY = 12


# ================================================================ number / text helpers
_NUM_RE = re.compile(r"^[-+]?[₹$€£]?\(?[-+]?\d[\d,]*(?:\.\d+)?\)?(?:[kKmMbB]|%)?$")
_NUM_FIND = re.compile(r"[-+]?[₹$€£]?\(?[-+]?\d[\d,]*(?:\.\d+)?\)?(?:[kKmMbB]|%)?")


def parse_num(tok):
    t = str(tok).strip().strip(":;")
    if not t or not _NUM_RE.match(t):
        return None
    mult, s = 1.0, t
    if s[-1] in "kK":
        mult, s = 1e3, s[:-1]
    elif s[-1] in "mM":
        mult, s = 1e6, s[:-1]
    elif s[-1] in "bB":
        mult, s = 1e9, s[:-1]
    elif s[-1] == "%":
        s = s[:-1]
    s = re.sub(r"[₹$€£,()+]", "", s)
    try:
        return float(s) * mult
    except Exception:
        return None


def numbers_in(text):
    out = []
    for m in _NUM_FIND.findall(str(text)):
        v = parse_num(m)
        if v is not None:
            out.append(v)
    return out


def _is_year(tok):
    return bool(re.fullmatch(r"(19|20)\d{2}", str(tok).strip()))


def _has_letters(t):
    return len(re.findall(r"[A-Za-z]", t)) >= 2


def _close(a, b):
    return abs(a - b) <= 1e-6 * max(1.0, abs(a), abs(b))


# ================================================================ layout (pure logic + optional OCR)
def _make_phrase(ws):
    x0, y0 = min(w["x"] for w in ws), min(w["y"] for w in ws)
    x1, y1 = max(w["x"] + w["w"] for w in ws), max(w["y"] + w["h"] for w in ws)
    return dict(text=" ".join(w["text"] for w in ws), x0=x0, y0=y0, x1=x1, y1=y1,
                cx=(x0 + x1) / 2, cy=(y0 + y1) / 2, h=y1 - y0, words=ws)


def build_phrases(words):
    if not words:
        return []
    hs = sorted(w["h"] for w in words)
    mh = float(hs[len(hs) // 2])
    rows = []
    for w in sorted(words, key=lambda w: (w["cy"], w["x"])):
        if rows and abs(w["cy"] - sum(v["cy"] for v in rows[-1]) / len(rows[-1])) < 0.6 * mh:
            rows[-1].append(w)
        else:
            rows.append([w])
    out = []
    for row in rows:
        row.sort(key=lambda w: w["x"])
        cur = [row[0]]
        for w in row[1:]:
            if w["x"] - (cur[-1]["x"] + cur[-1]["w"]) > 2.0 * mh:
                out.append(_make_phrase(cur))
                cur = [w]
            else:
                cur.append(w)
        out.append(_make_phrase(cur))
    return out


def layout_from_words(words, size):
    """words: [{text,x,y,w,h,cx,cy}], size: (W,H). Returns layout dict."""
    W, H = size
    phrases = build_phrases(words)
    pairs, numbers = [], set()
    for w in words:
        v = parse_num(w["text"])
        if v is None:
            continue
        numbers.add(v)
        if _is_year(w["text"]):
            continue
        phrase = next((p for p in phrases if p["x0"] <= w["cx"] <= p["x1"] and p["y0"] <= w["cy"] <= p["y1"]), None)
        label = None
        if phrase:
            rest = " ".join(x["text"] for x in phrase["words"] if parse_num(x["text"]) is None)
            if _has_letters(rest):
                label = rest
        if label is None:
            best, bd = None, 0.4 * W
            for p in phrases:
                if p is phrase or not _has_letters(p["text"]):
                    continue
                if p["y0"] - 2 <= w["cy"] <= p["y1"] + 2 and p["x1"] <= w["x"] + 5:
                    dist = w["x"] - p["x1"]
                elif abs(p["cx"] - w["cx"]) < max(60, 1.5 * w["w"]):
                    dist = abs(p["cy"] - w["cy"]) * 1.5
                else:
                    continue
                if dist < bd:
                    best, bd = p, dist
            label = best["text"] if best else None
        if label:
            pairs.append({"label": label, "value": w["text"]})
    seen, uniq = set(), []
    for p in pairs:
        k = (p["label"].lower(), p["value"])
        if k not in seen:
            seen.add(k)
            uniq.append(p)
    top = [p for p in phrases if p["y0"] < 0.25 * H and _has_letters(p["text"])]
    title = max(top, key=lambda p: (p["h"], -p["x0"]))["text"] if top else None
    text = "\n".join(p["text"] for p in phrases)
    return {"text": text, "phrases": phrases, "pairs": uniq, "numbers": numbers,
            "tokens": set(re.findall(r"[a-z0-9]+", text.lower())), "title": title,
            "available": bool(words)}


def _words_from_image(img):
    try:
        import pytesseract
        from PIL import Image, ImageOps, ImageStat
        if os.environ.get("TESSERACT_CMD"):
            pytesseract.pytesseract.tesseract_cmd = os.environ["TESSERACT_CMD"]
        g = img.convert("L")
        if ImageStat.Stat(g).mean[0] < 110:
            g = ImageOps.invert(g)
        scale = 2.0 if g.width < 1600 else 1.0
        if scale != 1.0:
            g = g.resize((int(g.width * scale), int(g.height * scale)), Image.LANCZOS)
        d = pytesseract.image_to_data(g, config="--oem 3 --psm 11", output_type=pytesseract.Output.DICT)
        words = []
        for i in range(len(d["text"])):
            t = str(d["text"][i]).strip()
            try:
                conf = float(d["conf"][i])
            except Exception:
                conf = -1
            if t and conf >= 20:
                x, y, w, h = [d[k][i] / scale for k in ("left", "top", "width", "height")]
                words.append(dict(text=t, x=x, y=y, w=w, h=h, cx=x + w / 2, cy=y + h / 2))
        return words
    except Exception:
        return []


def layout_from_image(img):
    return layout_from_words(_words_from_image(img), img.size)


# ================================================================ extraction backends
EXTRACT_SYSTEM = ("You extract the structure of dashboard screenshots exactly as shown. Do not interpret or "
                  "invent. If something is unreadable use null. Output JSON only.")

EXTRACT_SCHEMA = """Return JSON with exactly these keys:
{
 "title": "dashboard title or null",
 "filters": ["visible filters, date ranges, selected options"],
 "kpis": [{"id": "K1", "label": "...", "value": "... exactly as shown", "change": "... or null"}],
 "charts": [{"id": "C1", "title": "...", "type": "bar|line|pie|table|map|other",
             "x_axis": "...", "y_axis": "...", "legend": ["..."],
             "key_values": [{"label": "...", "value": "..."}],
             "trend": "up|down|flat|mixed|unclear", "estimated": true}],
 "tables": [{"id": "T1", "title": "...", "columns": ["..."], "rows": [["..."]]}],
 "other_text": ["any other notable visible text"]
}
Use ids K1, K2.. / C1, C2.. / T1, T2.. in order of appearance. Set "estimated": true when chart values are read
visually off bars/lines rather than printed labels. Only list values you can read."""

REASON_SYSTEM = ("You write factual analysis of a dashboard using ONLY the provided structure JSON. "
                 "Never introduce numbers that are not in the JSON unless you computed them from it. Output JSON only.")


def _reason_prompt(structure, instruction):
    return (f"Task: {instruction}\n\nDashboard structure (JSON):\n{json.dumps(structure, ensure_ascii=False)}\n\n"
            'Return JSON: {"summary": "2-3 sentences", "insights": [{"kind": "metric|trend|anomaly|comparison", '
            '"text": "one factual sentence", "sources": ["K1", "C2"]}], "caveats": ["..."]}\n'
            "Every insight MUST cite at least one id from the JSON in \"sources\". 3-7 insights. "
            "Use anomalies only when the data shows something unusual; otherwise omit them.")


def _gemini_fn(image_bytes, prompt, system):
    if image_bytes is None:
        mime = data = None
    else:
        mime, data, _ = dp.prepare_image(image_bytes)
    _, raw = dp._call(mime, data, prompt, system, json_mode=True)
    return raw


def structure_from_layout(layout):
    kpis = [{"id": f"K{i + 1}", "label": p["label"], "value": p["value"], "change": None}
            for i, p in enumerate(layout["pairs"][:MAX_KPIS_OCR_ONLY])]
    return {"title": layout["title"], "filters": [], "kpis": kpis, "charts": [], "tables": [],
            "other_text": []}


def _clean_structure(obj):
    """Normalise whatever the model returned into the expected shape."""
    if not isinstance(obj, dict):
        return None
    s = {"title": obj.get("title") if isinstance(obj.get("title"), str) else None,
         "filters": [str(x) for x in obj.get("filters", []) if x] if isinstance(obj.get("filters"), list) else [],
         "kpis": [], "charts": [], "tables": [],
         "other_text": [str(x) for x in obj.get("other_text", []) if x] if isinstance(obj.get("other_text"), list) else []}
    for key, prefix in (("kpis", "K"), ("charts", "C"), ("tables", "T")):
        items = obj.get(key)
        if isinstance(items, list):
            for i, it in enumerate(i for i in items if isinstance(i, dict)):
                it = dict(it)
                it["id"] = f"{prefix}{i + 1}"                       # ids are assigned by us, never trusted
                s[key].append(it)
    if not (s["kpis"] or s["charts"] or s["tables"] or s["title"]):
        return None
    return s


# ================================================================ validation
def validate_structure(structure, layout):
    """Marks each KPI verified True/False (None when OCR is unavailable). Returns summary dict."""
    unverified, ok = [], 0
    for k in structure["kpis"]:
        val = str(k.get("value", ""))
        if not layout["available"]:
            k["verified"] = None
            continue
        nums = numbers_in(val)
        if nums:
            k["verified"] = all(any(_close(n, o) for o in layout["numbers"]) for n in nums)
        else:
            toks = re.findall(r"[a-z0-9]+", val.lower())
            k["verified"] = bool(toks) and sum(t in layout["tokens"] for t in toks) / len(toks) >= 0.8
        if k["verified"]:
            ok += 1
        else:
            unverified.append(k["id"])
    return {"ocr_available": layout["available"], "kpis_total": len(structure["kpis"]),
            "kpis_verified": ok, "unverified": unverified}


# ================================================================ insights
def _structure_ids(structure):
    return {i["id"] for key in ("kpis", "charts", "tables") for i in structure[key]}


def _process_reasoning(obj, structure):
    """Keep only well-formed insights; drop invalid citations; flag numbers not present in the structure."""
    ids = _structure_ids(structure)
    known = set()
    for v in numbers_in(json.dumps(structure, ensure_ascii=False)):
        known.add(v)
    summary = obj.get("summary") if isinstance(obj, dict) and isinstance(obj.get("summary"), str) else ""
    insights, caveats = [], []
    raw_ins = obj.get("insights") if isinstance(obj, dict) and isinstance(obj.get("insights"), list) else []
    for it in raw_ins:
        if not isinstance(it, dict) or not str(it.get("text", "")).strip():
            continue
        srcs = [s for s in (it.get("sources") or []) if s in ids]
        nums = numbers_in(it["text"])
        supported = all(any(_close(n, k) for k in known) for n in nums)
        insights.append({"kind": str(it.get("kind", "metric")), "text": str(it["text"]).strip(),
                         "sources": srcs, "supported": supported})
    if isinstance(obj, dict) and isinstance(obj.get("caveats"), list):
        caveats = [str(c) for c in obj["caveats"] if c]
    return summary.strip(), insights, caveats


def _rule_based_reasoning(structure):
    k, c = len(structure["kpis"]), len(structure["charts"])
    t = structure.get("title") or "Untitled dashboard"
    summary = f"{t}: {k} key metric(s) and {c} chart(s) were identified."
    insights = []
    for kp in structure["kpis"][:6]:
        ch = f" ({kp['change']})" if kp.get("change") else ""
        insights.append({"kind": "metric", "text": f"{kp.get('label', 'Metric')} is {kp.get('value', 'unclear')}{ch}.",
                         "sources": [kp["id"]], "supported": True})
    for ch in structure["charts"][:4]:
        if ch.get("trend") in ("up", "down", "flat", "mixed"):
            insights.append({"kind": "trend", "text": f"{ch.get('title') or 'Chart'} shows a {ch['trend']} trend.",
                             "sources": [ch["id"]], "supported": True})
    return summary, insights


# ================================================================ rendering
def render_markdown(r):
    L = [f"# {r.get('title') or 'Dashboard report'}", ""]
    if r.get("summary"):
        L += [r["summary"], ""]
    if r.get("filters"):
        L += ["**Filters:** " + "; ".join(map(str, r["filters"])), ""]
    if r.get("kpis"):
        L += ["## Key metrics", "| ID | Metric | Value | Change | Check |", "|---|---|---|---|---|"]
        for k in r["kpis"]:
            mark = {True: "verified", False: "unverified", None: "-"}[k.get("verified")]
            L.append(f"| {k['id']} | {k.get('label', '?')} | {k.get('value', 'unclear')} | {k.get('change') or ''} | {mark} |")
        L.append("")
    if r.get("charts"):
        L += ["## Charts"]
        for c in r["charts"]:
            est = " (values estimated visually)" if c.get("estimated") else ""
            L.append(f"- **[{c['id']}] {c.get('title') or 'Untitled'}** - {c.get('type', 'other')}, "
                     f"trend: {c.get('trend', 'unclear')}{est}")
            for kv in (c.get("key_values") or [])[:6]:
                if isinstance(kv, dict):
                    L.append(f"  - {kv.get('label', '?')}: {kv.get('value', '?')}")
        L.append("")
    if r.get("tables"):
        L += ["## Tables"] + [f"- **[{t['id']}] {t.get('title') or 'Untitled'}** "
                              f"({len(t.get('rows') or [])} rows)" for t in r["tables"]] + [""]
    if r.get("insights"):
        L += ["## Findings"]
        for i in r["insights"]:
            cite = f" [{', '.join(i['sources'])}]" if i["sources"] else " [uncited]"
            flag = "" if i["supported"] else " (contains a computed or unverified figure)"
            L.append(f"- ({i['kind']}) {i['text']}{cite}{flag}")
        L.append("")
    if r.get("caveats"):
        L += ["## Caveats"] + [f"- {c}" for c in r["caveats"]] + [""]
    return "\n".join(L).strip()


# ================================================================ orchestration
def _resolve_backend(backend, local_fn):
    b = (backend or os.environ.get("DQA_REPORT_BACKEND", "auto")).lower()
    if b == "auto":
        b = "gemini" if dp.gemini_available() else ("local" if local_fn else "ocr")
        return b, True
    if b not in ("gemini", "local", "ocr"):
        raise PipelineError(f"Unknown report backend: {b}")
    if b == "local" and local_fn is None:
        raise PipelineError("backend 'local' needs local_fn.")
    return b, False


def generate_report(image_bytes, instruction="", backend=None, local_fn=None):
    instruction = (instruction or "").strip() or "Give a brief report on the uploaded image."
    chosen, auto = _resolve_backend(backend, local_fn)
    key = ("report2", hashlib.sha256(image_bytes).hexdigest(), instruction.lower(), chosen)
    return dp._cached(key, lambda: _generate(image_bytes, instruction, chosen, auto, local_fn))


def _generate(image_bytes, instruction, chosen, auto, local_fn):
    t0 = time.time()
    _, _, img = dp.prepare_image(image_bytes)
    layout = layout_from_image(img)
    caveats, model, structure, used = [], None, None, chosen

    def run_llm(fn, name):
        prompt = f"{EXTRACT_SCHEMA}\n\n" + (
            f"OCR text (use it to read exact numbers and labels; the image is the source of truth):\n"
            f"{layout['text'][:dp.OCR_MAX_CHARS]}\n" if layout["text"] else "")
        raw = fn(image_bytes, prompt, EXTRACT_SYSTEM) if name == "gemini" else fn(image_bytes, EXTRACT_SYSTEM + "\n\n" + prompt)
        return dp._parse_json(raw)

    if chosen in ("gemini", "local"):
        try:
            fn = _gemini_fn if chosen == "gemini" else local_fn
            structure = _clean_structure(run_llm(fn, chosen))
            if chosen == "gemini":
                model = dp.backend_info()["model"]
            if structure is None:
                caveats.append(f"The {chosen} model did not return a usable structure; OCR-only extraction was used.")
        except (QuotaExhausted, NotConfigured, PipelineError) as e:
            if not auto:
                raise
            caveats.append(f"Gemini unavailable ({e}); fell back.")
            if local_fn is not None:
                try:
                    structure = _clean_structure(run_llm(local_fn, "local"))
                    used = "local"
                except Exception:
                    structure = None
        except Exception as e:                                   # local model crashed, etc.
            caveats.append(f"{chosen} backend failed ({type(e).__name__}); OCR-only extraction was used.")
    if structure is None:
        structure, used = structure_from_layout(layout), "ocr"
        if not layout["available"]:
            caveats.append("No OCR available and no model output: the report is mostly empty.")
    if used == "ocr":
        caveats.append("OCR-only report: charts and visual state (colors, selections) are not interpreted.")

    validation = validate_structure(structure, layout)
    if not validation["ocr_available"]:
        caveats.append("Tesseract is not available, so values could not be cross-checked against OCR.")
    if validation["unverified"]:
        caveats.append("Values not confirmed by OCR (check against the dashboard): " + ", ".join(validation["unverified"]) + ".")
    if any(c.get("estimated") for c in structure["charts"]):
        caveats.append("Chart values marked as estimated were read visually, not from printed labels.")

    summary, insights = "", []
    if used in ("gemini", "local"):
        try:
            rprompt = _reason_prompt(structure, instruction)
            raw = (_gemini_fn(None, rprompt, REASON_SYSTEM) if used == "gemini"
                   else local_fn(None, REASON_SYSTEM + "\n\n" + rprompt))
            obj = dp._parse_json(raw)
            if isinstance(obj, dict):
                summary, insights, extra = _process_reasoning(obj, structure)
                caveats += extra
        except (QuotaExhausted, NotConfigured):
            if not auto:
                raise
        except Exception:
            pass
    if not summary or not insights:
        s2, i2 = _rule_based_reasoning(structure)
        summary = summary or s2
        insights = insights or i2

    report = dict(structure)
    report.update({"summary": summary, "insights": insights, "caveats": list(dict.fromkeys(caveats))})
    return {"report": report, "report_markdown": render_markdown(report), "structure": structure,
            "validation": validation, "backend": used, "model": model, "elapsed_s": round(time.time() - t0, 2)}
