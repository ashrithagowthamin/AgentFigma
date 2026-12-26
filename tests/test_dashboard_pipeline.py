"""Offline tests: the Gemini SDK call is replaced, so no network or API key is needed."""
import io
import json

import pytest
from PIL import Image

import dashboard_pipeline as dp


def png_bytes(color="white"):
    b = io.BytesIO()
    Image.new("RGB", (400, 300), color).save(b, "PNG")
    return b.getvalue()


@pytest.fixture(autouse=True)
def setup(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(dp, "_LIMITER", dp._RateLimiter(100000))
    monkeypatch.setattr(dp, "RETRY_BASE_SECONDS", 0)
    monkeypatch.setattr(dp.time, "sleep", lambda s: None)
    monkeypatch.setattr(dp, "ocr_text", lambda img: "Akhil Kumar Member ID 12345")
    dp.clear_cache()


def fake(monkeypatch, fn):
    calls = []

    def _f(*a, **k):
        calls.append(1)
        return fn(len(calls), *a)
    monkeypatch.setattr(dp, "_sdk_call", _f)
    return calls


def test_answer_found(monkeypatch):
    fake(monkeypatch, lambda n, *a: json.dumps({"answer": "Akhil Kumar", "found": True}))
    r = dp.answer_question(png_bytes(), "Who is the logged-in user?")
    assert r["answer"] == "Akhil Kumar" and not r["abstained"]
    assert r["confidence"] is None and r["ocr_match"] == 1.0 and r["backend"] == "gemini"


def test_abstain_when_not_found(monkeypatch):
    fake(monkeypatch, lambda n, *a: json.dumps({"answer": "", "found": False}))
    r = dp.answer_question(png_bytes(), "What is 2+2 times revenue?")
    assert r["abstained"] and r["answer"] == "" and r["reason"] == "not_visible_in_image"


def test_strict_abstains_when_ocr_disagrees(monkeypatch):
    fake(monkeypatch, lambda n, *a: json.dumps({"answer": "Zed Quux", "found": True}))
    assert dp.answer_question(png_bytes(), "Who?", strict=False)["answer"] == "Zed Quux"
    dp.clear_cache()
    r = dp.answer_question(png_bytes(), "Who?", strict=True)
    assert r["abstained"] and r["reason"] == "not_verified_by_ocr"


def test_plain_text_fallback(monkeypatch):
    fake(monkeypatch, lambda n, *a: "Akhil Kumar")
    assert dp.answer_question(png_bytes(), "Who?")["answer"] == "Akhil Kumar"


def test_cache_avoids_second_call(monkeypatch):
    calls = fake(monkeypatch, lambda n, *a: json.dumps({"answer": "x", "found": True}))
    a = dp.answer_question(png_bytes(), "Q?")
    b = dp.answer_question(png_bytes(), "Q?")
    assert len(calls) == 1 and a["cached"] is False and b["cached"] is True


def test_report(monkeypatch):
    rep = {"title": "Claims", "summary": "Overview.", "filters": ["FY25"],
           "kpis": [{"label": "Claims", "value": "120", "change": "+5%"}],
           "charts": [{"title": "Trend", "type": "line", "takeaway": "Rising."}],
           "anomalies": [], "caveats": ["Footer cropped"]}
    fake(monkeypatch, lambda n, *a: json.dumps(rep))
    r = dp.generate_report(png_bytes())
    assert "**Claims:** 120 (+5%)" in r["report_markdown"] and r["report"]["title"] == "Claims"


def test_report_unstructured_fallback(monkeypatch):
    fake(monkeypatch, lambda n, *a: "just prose, not json")
    r = dp.generate_report(png_bytes())
    assert "just prose" in r["report_markdown"]


def test_daily_quota(monkeypatch):
    class E(Exception):
        code = 429

    def boom(n, *a):
        raise E("RESOURCE_EXHAUSTED quota exceeded PerDay")
    fake(monkeypatch, boom)
    with pytest.raises(dp.QuotaExhausted):
        dp.answer_question(png_bytes(), "Q?")


def test_minute_limit_retries_then_succeeds(monkeypatch):
    class E(Exception):
        code = 429

    def f(n, *a):
        if n < 3:
            raise E("RESOURCE_EXHAUSTED PerMinute retryDelay: 2s")
        return json.dumps({"answer": "ok", "found": True})
    calls = fake(monkeypatch, f)
    assert dp.answer_question(png_bytes(), "Q?")["answer"] == "ok" and len(calls) == 3


def test_model_fallback_on_404(monkeypatch):
    monkeypatch.setattr(dp, "GEMINI_MODELS", ["m1", "m2"])
    monkeypatch.setattr(dp, "_MODEL_IDX", 0)

    class E(Exception):
        code = 404

    def f(n, model, *a):
        if model == "m1":
            raise E("model not found")
        return json.dumps({"answer": "ok", "found": True})
    fake(monkeypatch, f)
    assert dp.answer_question(png_bytes(), "Q?")["model"] == "m2"


def test_not_configured(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    assert not dp.gemini_available()
    with pytest.raises(dp.NotConfigured):
        dp.answer_question(png_bytes(), "Q?")


def test_bad_image_and_empty_question():
    with pytest.raises(dp.PipelineError):
        dp.answer_question(b"not an image", "Q?")
    with pytest.raises(dp.PipelineError):
        dp.answer_question(png_bytes(), "  ")


def test_backend_info_never_leaks_key():
    assert "test-key" not in json.dumps(dp.backend_info())
