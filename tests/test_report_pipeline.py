"""Offline tests for the structured report. No network, no Tesseract, no API key."""
import io
import json

import pytest
from PIL import Image

import dashboard_pipeline as dp
import report_pipeline as rp


def png():
    b = io.BytesIO()
    Image.new("RGB", (800, 500), "white").save(b, "PNG")
    return b.getvalue()


def W(t, x, y, w=60, h=14):
    return dict(text=t, x=x, y=y, w=w, h=h, cx=x + w / 2, cy=y + h / 2)


WORDS = [W("Claims", 20, 10, 100, 30), W("Total", 20, 100), W("Claims", 90, 100), W("1,200", 400, 100),
         W("Approval", 20, 160), W("rate", 100, 160), W("87%", 400, 160), W("2024", 400, 220)]
LAYOUT = rp.layout_from_words(WORDS, (800, 500))

STRUCT = {"title": "Claims", "filters": ["FY25"],
          "kpis": [{"id": "x", "label": "Total Claims", "value": "1,200", "change": "+5%"},
                   {"id": "x", "label": "Approval rate", "value": "87%", "change": None},
                   {"id": "x", "label": "Denied", "value": "999", "change": None}],
          "charts": [{"id": "x", "title": "Claims by month", "type": "line", "trend": "up", "estimated": True,
                      "key_values": [{"label": "Jan", "value": "100"}]}],
          "tables": [], "other_text": []}
REASON = {"summary": "Claims are rising.", "insights": [
    {"kind": "metric", "text": "Total Claims is 1,200.", "sources": ["K1"]},
    {"kind": "trend", "text": "Claims by month trends up.", "sources": ["C1", "Z9"]},
    {"kind": "comparison", "text": "Approval rate is 99%.", "sources": ["K2"]},
    {"kind": "metric", "text": "No citation here.", "sources": ["nope"]}], "caveats": ["Cropped footer"]}


@pytest.fixture(autouse=True)
def setup(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setattr(dp, "_LIMITER", dp._RateLimiter(100000))
    monkeypatch.setattr(dp.time, "sleep", lambda s: None)
    monkeypatch.setattr(rp, "layout_from_image", lambda img: LAYOUT)
    dp.clear_cache()


def fake_gemini(monkeypatch, extract=STRUCT, reason=REASON):
    calls = []

    def f(model, mime, data, prompt, system, json_mode):
        calls.append(data is None)
        return json.dumps(reason if data is None else extract)
    monkeypatch.setattr(dp, "_sdk_call", f)
    return calls


def test_layout_pairs_and_title():
    pairs = {p["label"]: p["value"] for p in LAYOUT["pairs"]}
    assert pairs.get("Total Claims") == "1,200" and pairs.get("Approval rate") == "87%"
    assert "2024" not in pairs.values()                 # years are not KPIs
    assert LAYOUT["title"] == "Claims" and 1200.0 in LAYOUT["numbers"]


def test_gemini_two_stage_with_citations_and_validation(monkeypatch):
    calls = fake_gemini(monkeypatch)
    r = rp.generate_report(png(), backend="gemini")
    assert calls == [False, True]                       # vision extraction, then text-only reasoning
    ks = {k["label"]: k["verified"] for k in r["report"]["kpis"]}
    assert ks == {"Total Claims": True, "Approval rate": True, "Denied": False}
    assert [k["id"] for k in r["report"]["kpis"]] == ["K1", "K2", "K3"]      # ids assigned by us
    ins = r["report"]["insights"]
    assert ins[1]["sources"] == ["C1"]                  # invalid citation Z9 removed
    assert ins[2]["supported"] is False                 # 99% appears nowhere in the structure
    assert "[K1]" in r["report_markdown"] and "[uncited]" in r["report_markdown"]
    assert "K3" in " ".join(r["report"]["caveats"]) and "estimated" in " ".join(r["report"]["caveats"])
    assert r["validation"]["kpis_verified"] == 2 and r["backend"] == "gemini"


def test_local_fn_path(monkeypatch):
    seen = []

    def local(img, prompt):
        seen.append(img is None)
        return json.dumps(REASON if img is None else STRUCT)
    r = rp.generate_report(png(), backend="local", local_fn=local)
    assert seen == [False, True] and r["backend"] == "local" and r["report"]["kpis"][0]["verified"]


def test_ocr_only_backend():
    r = rp.generate_report(png(), backend="ocr")
    assert r["backend"] == "ocr" and r["report"]["kpis"][0]["label"] == "Total Claims"
    assert "OCR-only" in r["report_markdown"]


def test_auto_prefers_gemini_then_local_then_ocr(monkeypatch):
    assert rp._resolve_backend("auto", None) == ("gemini", True)
    monkeypatch.delenv("GEMINI_API_KEY")
    assert rp._resolve_backend("auto", lambda i, p: "") == ("local", True)
    assert rp._resolve_backend("auto", None) == ("ocr", True)


def test_auto_falls_back_when_quota_exhausted(monkeypatch):
    class E(Exception):
        code = 429
    monkeypatch.setattr(dp, "_sdk_call", lambda *a: (_ for _ in ()).throw(E("RESOURCE_EXHAUSTED PerDay")))
    r = rp.generate_report(png(), backend="auto", local_fn=lambda i, p: json.dumps(REASON if i is None else STRUCT))
    assert r["backend"] == "local" and any("Gemini unavailable" in c for c in r["report"]["caveats"])


def test_explicit_gemini_raises_on_quota(monkeypatch):
    class E(Exception):
        code = 429
    monkeypatch.setattr(dp, "_sdk_call", lambda *a: (_ for _ in ()).throw(E("RESOURCE_EXHAUSTED PerDay")))
    with pytest.raises(rp.QuotaExhausted):
        rp.generate_report(png(), backend="gemini")


def test_bad_model_json_falls_back_to_ocr(monkeypatch):
    monkeypatch.setattr(dp, "_sdk_call", lambda *a: "not json at all")
    r = rp.generate_report(png(), backend="gemini")
    assert r["backend"] == "ocr" and "did not return a usable structure" in " ".join(r["report"]["caveats"])


def test_reasoning_failure_uses_rule_based_summary(monkeypatch):
    def f(model, mime, data, prompt, system, json_mode):
        return json.dumps(STRUCT) if data is not None else "garbage"
    monkeypatch.setattr(dp, "_sdk_call", f)
    r = rp.generate_report(png(), backend="gemini")
    assert r["report"]["insights"] and r["report"]["summary"].startswith("Claims:")


def test_no_ocr_marks_values_unchecked(monkeypatch):
    monkeypatch.setattr(rp, "layout_from_image", lambda img: rp.layout_from_words([], (800, 500)))
    fake_gemini(monkeypatch)
    r = rp.generate_report(png(), backend="gemini")
    assert all(k["verified"] is None for k in r["report"]["kpis"])
    assert "Tesseract is not available" in " ".join(r["report"]["caveats"])


def test_cache(monkeypatch):
    calls = fake_gemini(monkeypatch)
    a = rp.generate_report(png(), backend="gemini")
    b = rp.generate_report(png(), backend="gemini")
    assert len(calls) == 2 and not a["cached"] and b["cached"]
