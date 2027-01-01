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
import ast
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
 "company": "company name only if visible, otherwise null",
 "page": "page or section name only if visible, otherwise null",
 "selected_period": "visible date/period filter or null",
 "user": {"name": "visible signed-in user name or null"},
 "navigation": ["visible navigation labels, in order"],
 "filters": ["visible filters, date ranges, selected options"],
 "kpis": [{"id": "K1", "label": "...", "value": "... exactly as shown", "change": "... or null",
           "bounds": {"x": 0.0, "y": 0.0, "width": 0.0, "height": 0.0}}],
 "charts": [{"id": "C1", "title": "...", "type": "bar|line|pie|table|map|other",
             "x_axis": "...", "y_axis": "...", "legend": ["..."],
             "key_values": [{"label": "...", "value": "..."}],
             "trend": "up|down|flat|mixed|unclear", "estimated": true,
             "bounds": {"x": 0.0, "y": 0.0, "width": 0.0, "height": 0.0}}],
 "tables": [{"id": "T1", "title": "...", "columns": ["..."], "rows": [["..."]],
             "bounds": {"x": 0.0, "y": 0.0, "width": 0.0, "height": 0.0}}],
 "components": [{"id": "W1", "type": "gauge|list|form|workflow|text|other", "title": "... or null",
                 "text": "visible text or null", "fields": [{"label": "...", "value": "..."}],
                 "items": ["..."], "bounds": {"x": 0.0, "y": 0.0, "width": 0.0, "height": 0.0}}],
 "additional_features": {"global_search": true, "notifications": true,
                          "user_profile": true, "ask_ava_assistant": true},
 "other_text": ["any other notable visible text"]
}
Use ids K1, K2.. / C1, C2.. / T1, T2.. in order of appearance. Set "estimated": true when chart values are read
visually off bars/lines rather than printed labels. Component bounds use normalized image coordinates from 0 to 1;
set bounds to null when uncertain. Set feature flags only when the UI visibly shows the feature; otherwise use null.
Return compact JSON only, without Markdown or explanation. Include every top-level key; use empty arrays for
categories that are not present and null for unreadable values. Do not infer company, user, values, or controls
from context. Only list values you can read."""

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


# Compact extraction prompt for local CPU inference. The stable JSON mapper fills
# optional fields after extraction, so the vision model only spends tokens on
# content that can be read from the screenshot.
COMPACT_EXTRACT_SCHEMA = """Return compact JSON only, in this key order:
kpis (array of at most 6 {label,value,change}),
charts (array of at most 4 {title,type,key_values,trend}),
tables (array of at most 3 {title,columns,rows}),
title, company, page, selected_period, user (object with name),
navigation (array), filters (array), other_text (array).
If a KPI, chart, or table is visibly present, include it; do not return an empty
array merely because a value is unreadable. Use null for that value instead.
Copy visible text exactly. Use null for unreadable values and [] for absent sections.
Do not infer or calculate anything. Do not include Markdown or explanations."""

RECOVERY_EXTRACT_SCHEMA = """Return JSON only with exactly these keys:
{"kpis":[{"label":"visible card label","value":"visible value or null","change":"visible change or null"}],
 "charts":[{"title":"visible chart title","type":"bar|line|pie|map|table|other","key_values":[],"trend":"up|down|flat|mixed|unclear"}]}
Read the uploaded dashboard image directly. Include every clearly visible KPI card and chart, even when one value is unreadable; use null for that value. Copy text exactly. Do not explain or use Markdown."""


def _parse_extraction_json(raw):
    """Parse a full extraction, or preserve complete values from truncated JSON."""
    parsed = dp._parse_json(raw)
    if isinstance(parsed, dict):
        return parsed, "complete"
    text = str(raw or "").strip()
    start = text.find("{")
    if start < 0:
        return None, "unavailable"
    decoder = json.JSONDecoder()
    recovered, position = {}, start + 1

    def skip_space(pos):
        while pos < len(text) and text[pos].isspace():
            pos += 1
        return pos

    def array_prefix(pos):
        if pos >= len(text) or text[pos] != "[":
            return None
        items, pos = [], pos + 1
        while True:
            pos = skip_space(pos)
            if pos >= len(text):
                return items or None
            if text[pos] == "]":
                return items
            if text[pos] == ",":
                pos += 1
                continue
            try:
                item, end = decoder.raw_decode(text, pos)
            except json.JSONDecodeError:
                return items or None
            items.append(item)
            pos = skip_space(end)
            if pos < len(text) and text[pos] == ",":
                pos += 1
            elif pos < len(text) and text[pos] == "]":
                return items
            else:
                return items or None

    def recover_complete_objects(pos):
        """Recover complete object items from an array whose last item is truncated."""
        if pos >= len(text) or text[pos] != "[":
            return None
        objects, start, depth = [], None, 0
        in_string, escaped = False, False
        for i in range(pos + 1, len(text)):
            ch = text[i]
            if in_string:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_string = False
                continue
            if ch == '"':
                in_string = True
            elif ch == "{":
                if depth == 0:
                    start = i
                depth += 1
            elif ch == "}" and depth:
                depth -= 1
                if depth == 0 and start is not None:
                    try:
                        item = json.loads(text[start:i + 1])
                    except json.JSONDecodeError:
                        item = None
                    if isinstance(item, dict):
                        objects.append(item)
                    start = None
            elif ch == "]" and depth == 0:
                break
        return objects or None

    while True:
        position = skip_space(position)
        while position < len(text) and text[position] == ",":
            position = skip_space(position + 1)
        if position >= len(text) or text[position] == "}":
            break
        try:
            key, key_end = decoder.raw_decode(text, position)
        except json.JSONDecodeError:
            break
        if not isinstance(key, str):
            break
        position = skip_space(key_end)
        if position >= len(text) or text[position] != ":":
            break
        position = skip_space(position + 1)
        try:
            value, end = decoder.raw_decode(text, position)
        except json.JSONDecodeError:
            value = array_prefix(position)
            if value is None:
                value = recover_complete_objects(position)
            if value is not None:
                recovered[key] = value
            break
        recovered[key] = value
        position = end
    return (recovered, "partial") if recovered else (None, "unavailable")


def _clean_structure(obj):
    """Normalise whatever the model returned into the expected shape."""
    if not isinstance(obj, dict):
        return None
    user = obj.get("user") if isinstance(obj.get("user"), dict) else {}
    features = obj.get("additional_features") if isinstance(obj.get("additional_features"), dict) else {}
    def clean_text(value):
        if not isinstance(value, str):
            return value
        value = value.strip()
        return None if value.lower() in {"null", "none", "n/a", "unknown"} else value

    def clean_labels(value, include_value=False):
        if not isinstance(value, list):
            return []
        result = []
        for item in value:
            if isinstance(item, str) and item.lstrip().startswith("{"):
                try:
                    parsed_item = ast.literal_eval(item)
                    if isinstance(parsed_item, dict):
                        item = parsed_item
                except (SyntaxError, ValueError):
                    pass
            if isinstance(item, dict):
                label = clean_text(item.get("label") or item.get("title") or item.get("name"))
                if include_value:
                    val = clean_text(item.get("value"))
                    item_text = f"{label}: {val}" if label and val else label
                else:
                    item_text = label
            else:
                item_text = clean_text(str(item))
            if item_text:
                result.append(item_text)
        return result

    s = {"title": clean_text(obj.get("title")),
         "company": clean_text(obj.get("company")),
         "page": clean_text(obj.get("page")),
         "selected_period": clean_text(obj.get("selected_period")),
         "user": {"name": clean_text(user.get("name"))},
         "navigation": clean_labels(obj.get("navigation")),
         "additional_features": {k: features.get(k) if isinstance(features.get(k), bool) else None
                                 for k in ("global_search", "notifications", "user_profile", "ask_ava_assistant")},
         "filters": clean_labels(obj.get("filters"), include_value=True),
         "kpis": [], "charts": [], "tables": [], "components": [],
         "other_text": [str(x) for x in obj.get("other_text", []) if x] if isinstance(obj.get("other_text"), list) else []}
    for key, prefix in (("kpis", "K"), ("charts", "C"), ("tables", "T")):
        items = obj.get(key)
        if isinstance(items, list):
            for i, it in enumerate(i for i in items if isinstance(i, dict)):
                it = dict(it)
                it["id"] = f"{prefix}{i + 1}"                       # ids are assigned by us, never trusted
                s[key].append(it)
    items = obj.get("components")
    if isinstance(items, list):
        for i, item in enumerate(x for x in items if isinstance(x, dict)):
            it = dict(item)
            it["id"] = f"W{i + 1}"
            s["components"].append(it)
    if not (s["kpis"] or s["charts"] or s["tables"] or s["components"] or s["title"] or s["navigation"]):
        return None
    return s


def _augment_with_ocr(structure, layout):
    """Add exact OCR evidence that the vision model omitted; never synthesize values."""
    if not layout.get("available") or not isinstance(structure, dict):
        return False
    changed = False
    if not structure.get("title") and layout.get("title"):
        structure["title"] = layout["title"]
        changed = True

    # OCR only creates a KPI when it found both a nearby text label and a numeric value.
    # Existing model entries take priority so OCR cannot overwrite a visual interpretation.
    known_labels = {re.sub(r"[^a-z0-9]+", " ", str(k.get("label", "")).lower()).strip()
                    for k in structure.get("kpis", []) if isinstance(k, dict)}
    next_id = len(structure.get("kpis", [])) + 1
    for pair in layout.get("pairs", []):
        label = str(pair.get("label", "")).strip()
        value = str(pair.get("value", "")).strip()
        normalized = re.sub(r"[^a-z0-9]+", " ", label.lower()).strip()
        if not normalized or not value or normalized in known_labels:
            continue
        structure.setdefault("kpis", []).append({
            "id": f"K{next_id}", "label": label, "value": value, "change": None,
            "source": "ocr"
        })
        known_labels.add(normalized)
        next_id += 1
        changed = True

    # Preserve other legible screen text for the downloadable JSON even when it was
    # outside the model's extraction budget. Text remains verbatim OCR evidence.
    existing = {re.sub(r"\s+", " ", str(line)).strip().casefold()
                for line in structure.get("other_text", [])}
    lines = structure.setdefault("other_text", [])
    for phrase in layout.get("phrases", []):
        text = re.sub(r"\s+", " ", str(phrase.get("text", ""))).strip()
        key = text.casefold()
        if len(text) >= 3 and _has_letters(text) and key not in existing and len(lines) < 80:
            lines.append(text)
            existing.add(key)
            changed = True
    return changed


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
    # Caveats remain available in the JSON metadata, but are intentionally
    # omitted from the concise report/print presentation.
    return "\n".join(L).strip()


def to_json_report(report, structure=None, validation=None, image_name=None):
    """Map the extracted structure to the stable, domain-neutral DashboardQA JSON format."""
    report = report if isinstance(report, dict) else {}
    structure = structure if isinstance(structure, dict) else report
    validation = validation if isinstance(validation, dict) else {}

    def text_or_none(value):
        return value.strip() if isinstance(value, str) and value.strip() else None

    def clean_bounds(value):
        if not isinstance(value, dict):
            return None
        try:
            x, y = float(value["x"]), float(value["y"])
            w, h = float(value["width"]), float(value["height"])
        except (KeyError, TypeError, ValueError):
            return None
        if not all(0 <= n <= 1 for n in (x, y, w, h)) or x + w > 1.01 or y + h > 1.01:
            return None
        return {"x": round(x, 4), "y": round(y, 4), "width": round(w, 4), "height": round(h, 4)}

    kpis = []
    widgets = []
    for i, item in enumerate(structure.get("kpis", [])):
        if not isinstance(item, dict):
            continue
        kpi = {"id": item.get("id") or f"K{i + 1}", "title": text_or_none(item.get("label")),
               "value": item.get("value"), "currency": item.get("currency"), "unit": item.get("unit"),
               "change": item.get("change"), "verified": item.get("verified"),
               "source": item.get("source") or "vision_model"}
        kpis.append(kpi)
        widgets.append({"id": kpi["id"], "type": "kpi", "title": kpi["title"],
                        "bounds": clean_bounds(item.get("bounds"))})

    charts = []
    for i, item in enumerate(structure.get("charts", [])):
        if not isinstance(item, dict):
            continue
        chart = dict(item)
        chart["id"] = item.get("id") or f"C{i + 1}"
        charts.append(chart)
        widgets.append({"id": chart["id"], "type": "chart", "title": text_or_none(item.get("title")),
                        "bounds": clean_bounds(item.get("bounds")), "estimated": bool(item.get("estimated", False))})

    tables = []
    for i, item in enumerate(structure.get("tables", [])):
        if not isinstance(item, dict):
            continue
        columns = [str(c) for c in item.get("columns", [])] if isinstance(item.get("columns"), list) else []
        rows = item.get("rows", []) if isinstance(item.get("rows"), list) else []
        records = []
        for row in rows:
            if isinstance(row, dict):
                records.append(row)
            elif isinstance(row, (list, tuple)):
                records.append({columns[j] if j < len(columns) else f"column_{j + 1}": value
                                for j, value in enumerate(row)})
        table = {"id": item.get("id") or f"T{i + 1}", "title": text_or_none(item.get("title")),
                 "filters": item.get("filters", []) if isinstance(item.get("filters"), list) else [],
                 "columns": columns, "records": records, "rows": rows,
                 "bounds": clean_bounds(item.get("bounds"))}
        tables.append(table)
        widgets.append({"id": table["id"], "type": "table", "title": table["title"],
                        "bounds": table["bounds"]})

    components = []
    for i, item in enumerate(structure.get("components", [])):
        if not isinstance(item, dict):
            continue
        component = dict(item)
        component["id"] = item.get("id") or f"W{i + 1}"
        component["bounds"] = clean_bounds(item.get("bounds"))
        components.append(component)
        widgets.append({"id": component["id"], "type": text_or_none(item.get("type")) or "other",
                        "title": text_or_none(item.get("title")), "bounds": component["bounds"]})

    user = structure.get("user") if isinstance(structure.get("user"), dict) else {}
    features = structure.get("additional_features") if isinstance(structure.get("additional_features"), dict) else {}
    return {
        "schema_version": "1.0",
        "source": {"filename": os.path.basename(image_name) if image_name else None,
                   "image_processing": "in_memory_ocr_verified" if validation.get("ocr_available")
                   else "in_memory_qwen"},
        "dashboard": {"title": text_or_none(structure.get("title")),
                      "company": text_or_none(structure.get("company")),
                      "page": text_or_none(structure.get("page")),
                      "selected_period": text_or_none(structure.get("selected_period")),
                      "user": {"name": text_or_none(user.get("name"))}},
        "navigation": structure.get("navigation", []) if isinstance(structure.get("navigation"), list) else [],
        "filters": structure.get("filters", []) if isinstance(structure.get("filters"), list) else [],
        "kpi_cards": kpis,
        "charts": charts,
        "tables": tables,
        "components": components,
        "additional_features": {key: features.get(key) if isinstance(features.get(key), bool) else None
                                for key in ("global_search", "notifications", "user_profile", "ask_ava_assistant")},
        "layout": {"grid_columns": 12, "widgets": widgets,
                   "mapping_note": "Grid coordinates are included only when the model returned valid normalized bounds."},
        "summary": text_or_none(report.get("summary")),
        "extraction": {"status": report.get("extraction_status", "complete"),
                       "ocr_available": bool(validation.get("ocr_available")),
                       "ocr_cross_checked": bool(validation.get("ocr_available"))},
        "insights": report.get("insights", []) if isinstance(report.get("insights"), list) else [],
        "caveats": report.get("caveats", []) if isinstance(report.get("caveats"), list) else [],
        "validation": validation,
        "other_text": structure.get("other_text", []) if isinstance(structure.get("other_text"), list) else []
    }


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
    extraction_status = "unavailable"

    def run_llm(fn, name):
        prompt = f"{COMPACT_EXTRACT_SCHEMA}\n\n" + (
            f"OCR text (use it to read exact numbers and labels; the image is the source of truth):\n"
            f"{layout['text'][:dp.OCR_MAX_CHARS]}\n" if layout["text"] else "")
        raw = fn(image_bytes, prompt, EXTRACT_SYSTEM) if name == "gemini" else fn(image_bytes, EXTRACT_SYSTEM + "\n\n" + prompt)
        return _parse_extraction_json(raw)

    if chosen in ("gemini", "local"):
        try:
            fn = _gemini_fn if chosen == "gemini" else local_fn
            parsed, extraction_status = run_llm(fn, chosen)
            structure = _clean_structure(parsed)
            # The fine-tuned VQA adapter can stop after returning the title or
            # metadata. A short second pass gives it a focused opportunity to
            # emit the sections that make a dashboard report useful.
            filter_labels = {str(x).split(":", 1)[0].strip().casefold()
                             for x in (structure.get("filters", []) if isinstance(structure, dict) else [])}
            suspicious_chart = any(
                isinstance(chart, dict)
                and str(chart.get("title", "")).strip().casefold() in filter_labels
                and len(chart.get("key_values", [])) <= 1
                for chart in (structure.get("charts", []) if isinstance(structure, dict) else [])
            )
            if (chosen == "local" and isinstance(structure, dict)
                    and (not structure.get("kpis") or not structure.get("charts") or suspicious_chart)):
                try:
                    retry_raw = fn(image_bytes, EXTRACT_SYSTEM + "\n\n" + RECOVERY_EXTRACT_SCHEMA)
                    retry_parsed, retry_status = _parse_extraction_json(retry_raw)
                    retry_structure = _clean_structure(retry_parsed)
                    if isinstance(retry_structure, dict) and (retry_structure.get("kpis") or retry_structure.get("charts")):
                        for key in ("kpis", "charts"):
                            if retry_structure.get(key) and (key != "charts" or suspicious_chart or not structure.get(key)):
                                structure[key] = retry_structure[key]
                        extraction_status = "partial" if "partial" in (extraction_status, retry_status) else "complete"
                except Exception:
                    pass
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
                    parsed, extraction_status = run_llm(local_fn, "local")
                    structure = _clean_structure(parsed)
                    used = "local"
                except Exception:
                    structure = None
        except Exception as e:                                   # local model crashed, etc.
            caveats.append(f"{chosen} backend failed ({type(e).__name__}); OCR-only extraction was used.")
    if structure is None:
        structure, used = structure_from_layout(layout), "ocr"
        extraction_status = "ocr_fallback"
        if not layout["available"]:
            caveats.append("No OCR available and no model output: the report is mostly empty.")
    else:
        if _augment_with_ocr(structure, layout):
            caveats.append("Additional labels, values, and visible text were copied from OCR where readable; check OCR-derived details against the image.")
        if extraction_status == "partial":
            caveats.append("The model response ended before its JSON was complete. Complete fields were recovered; some later fields may be missing.")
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
    if used == "gemini":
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
    report.update({"summary": summary, "insights": insights, "caveats": list(dict.fromkeys(caveats)),
                   "extraction_status": extraction_status})
    return {"report": report, "report_markdown": render_markdown(report), "structure": structure,
            "validation": validation, "backend": used, "model": model, "elapsed_s": round(time.time() - t0, 2)}
