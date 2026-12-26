"""API tests that run in MOCK mode (no model needed):   pytest -q"""
import io
import json
import os
import sys

os.environ["MOCK"] = "1"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from fastapi.testclient import TestClient
from PIL import Image

import server


def png_bytes(size=(64, 48)):
    buf = io.BytesIO(); Image.new("RGB", size, "white").save(buf, "PNG"); return buf.getvalue()


@pytest.fixture()
def client():
    with TestClient(server.app) as c:      # runs the startup (model loading) code
        yield c


def ask(client, question, data=None, name="d.png", ctype="image/png", mode="vqa", tau=0.5):
    return client.post("/ask", files={"image": (name, data if data is not None else png_bytes(), ctype)},
                       data={"question": question, "mode": mode, "tau": str(tau)})


@pytest.fixture()
def fast_gemini(monkeypatch):
    server.dashboard_pipeline.clear_cache()
    monkeypatch.setattr(server.dashboard_pipeline, "_LIMITER", server.dashboard_pipeline._RateLimiter(100000))


REPORT_STRUCTURE = {"title": "Claims", "filters": ["FY25"],
                    "kpis": [{"id": "K1", "label": "Claims", "value": "120", "change": "+5%"}],
                    "charts": [{"id": "C1", "title": "Claims trend", "type": "line", "trend": "up",
                                "estimated": False, "key_values": []}], "tables": [], "other_text": []}
REPORT_REASONING = {"summary": "Claims increased.", "insights": [
    {"kind": "trend", "text": "Claims increased by 5%.", "sources": ["K1"]}], "caveats": []}


def test_health(client):
    j = client.get("/health").json()
    assert j["status"] == "ok" and j["mock"] is True
    assert j["backend"] == "mock" and "gemini_configured" in j


def test_index_page(client):
    r = client.get("/")
    assert r.status_code == 200 and "DashboardQA" in r.text
    assert r.headers["cache-control"] == "no-store"
    assert all(label in r.text for label in ("Prompt &amp; Voice Input", "Design Report", "autoRun", "Abstention:",
                                              "SpeechRecognitionAPI.available", "SpeechRecognitionAPI.install",
                                              "processLocally = true", "renderStructuredReport", "Copy report",
                                              "gemini_configured", "OCR check:"))


def test_answered(client):
    j = ask(client, "What is the approval rate?").json()
    assert j["relevant"] is True and j["answer"] and 0 <= j["confidence"] <= 1


def test_irrelevant_from_model(client):
    j = ask(client, "Describe the mood of the artist").json()
    assert j["relevant"] is False and j["answer"] == ""


def test_custom_abstention_threshold(client):
    j = ask(client, "What is the approval rate?", tau=0.01).json()
    assert j["relevant"] is False and j["tau"] == 0.01


def test_design_report_mode(client, monkeypatch):
    monkeypatch.setattr(server.report_pipeline, "generate_report", lambda *a, **k: pytest.fail("mock report called pipeline"))
    r = ask(client, "Summarize the uploaded image.", mode="report")
    j = r.json()
    assert r.status_code == 200 and j["relevant"] is True
    assert j["mode"] == "report" and "Mock summary" in j["answer"] and "Key values:" in j["answer"]


def test_report_prompt_requests_factual_image_summary():
    prompt = server._build_prompt(type("Processor", (), {"apply_chat_template": lambda self, messages, **kwargs:
        messages[0]["content"][1]["text"]})(), "Summarize the uploaded image.", "report")
    assert "clear, factual summary" in prompt and "Do not invent" in prompt


def test_report_gemini_happy_path(client, monkeypatch, fast_gemini):
    monkeypatch.setenv("GEMINI_API_KEY", "never-return-this-key")
    monkeypatch.setattr(server, "MOCK", False)
    monkeypatch.setattr(server, "DQA_REPORT_BACKEND", "gemini")
    monkeypatch.setattr(server, "_local_report_fn", lambda *a: "{}")

    def fake(_model, _mime, data, _prompt, _system, _json_mode):
        return json.dumps(REPORT_STRUCTURE if data is not None else REPORT_REASONING)
    monkeypatch.setattr(server.dashboard_pipeline, "_sdk_call", fake)
    j = ask(client, "Give a brief report on the uploaded image.", mode="report").json()
    assert j["backend"] == "gemini" and j["report"]["title"] == "Claims"
    assert "Key metrics" in j["report_markdown"]
    assert "never-return-this-key" not in json.dumps(j)


def test_report_local_backend(client, monkeypatch):
    monkeypatch.setattr(server, "MOCK", False)
    monkeypatch.setattr(server, "DQA_REPORT_BACKEND", "local")
    calls = []
    def local(image_bytes, _prompt):
        calls.append(image_bytes is None)
        return json.dumps(REPORT_REASONING if image_bytes is None else REPORT_STRUCTURE)
    monkeypatch.setattr(server, "_local_report_fn", local)
    j = ask(client, "Summarize this image.", mode="report").json()
    assert j["backend"] == "local" and j["report"]["kpis"][0]["verified"] is None
    assert calls == [False, True]


def test_report_ocr_backend(client, monkeypatch):
    monkeypatch.setattr(server, "MOCK", False)
    monkeypatch.setattr(server, "DQA_REPORT_BACKEND", "ocr")
    j = ask(client, "Give a brief report.", mode="report").json()
    assert j["backend"] == "ocr" and "OCR-only" in j["report_markdown"]


def test_report_auto_without_key_falls_back_to_local(client, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setattr(server, "MOCK", False)
    monkeypatch.setattr(server, "DQA_REPORT_BACKEND", "auto")
    monkeypatch.setattr(server, "_local_report_fn", lambda image_bytes, prompt:
                        json.dumps(REPORT_REASONING if image_bytes is None else REPORT_STRUCTURE))
    j = ask(client, "Give a brief report.", mode="report").json()
    assert j["backend"] == "local" and j["report"]["title"] == "Claims"


def test_vqa_gemini_happy_path(client, monkeypatch, fast_gemini):
    monkeypatch.setenv("GEMINI_API_KEY", "never-return-this-key")
    monkeypatch.setattr(server, "MOCK", False)
    monkeypatch.setattr(server, "DQA_BACKEND", "gemini")
    monkeypatch.setattr(server.dashboard_pipeline, "ocr_text", lambda _img: "Akhil Kumar")
    monkeypatch.setattr(server.dashboard_pipeline, "_sdk_call", lambda *a: '{"answer":"Akhil Kumar","found":true}')
    r = ask(client, "Who is the logged-in user?")
    assert r.status_code == 200
    j = r.json()
    assert j["status"] == "Answered" and j["answer"] == "Akhil Kumar"
    assert j["confidence"] is None and j["ocr_match"] == 1.0
    assert "never-return-this-key" not in r.text


def test_vqa_gemini_abstention(client, monkeypatch, fast_gemini):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(server, "MOCK", False)
    monkeypatch.setattr(server, "DQA_BACKEND", "gemini")
    monkeypatch.setattr(server.dashboard_pipeline, "ocr_text", lambda _img: "Akhil Kumar")
    monkeypatch.setattr(server.dashboard_pipeline, "_sdk_call", lambda *a: '{"answer":"Not visible","found":true}')
    j = ask(client, "Who is shown?", tau=0.35).json()
    assert j["status"] == "Abstained" and not j["relevant"]
    assert j["confidence"] is None and j["reason"] == "not_verified_by_ocr"


def test_gemini_quota_maps_to_429(client, monkeypatch, fast_gemini):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(server, "MOCK", False)
    monkeypatch.setattr(server, "DQA_BACKEND", "gemini")
    class Quota(Exception):
        code = 429
    monkeypatch.setattr(server.dashboard_pipeline, "_sdk_call", lambda *a: (_ for _ in ()).throw(Quota("RESOURCE_EXHAUSTED PerDay")))
    r = ask(client, "Who is shown?")
    assert r.status_code == 429 and "Daily Gemini quota reached" in r.json()["detail"]


def test_gemini_missing_key_maps_to_503(client, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setattr(server, "MOCK", False)
    monkeypatch.setattr(server, "DQA_BACKEND", "gemini")
    r = ask(client, "Who is shown?")
    assert r.status_code == 503 and "API key not configured" in r.json()["detail"]


def test_gemini_pipeline_error_maps_to_502(client, monkeypatch, fast_gemini):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(server, "MOCK", False)
    monkeypatch.setattr(server, "DQA_BACKEND", "gemini")
    monkeypatch.setattr(server.dashboard_pipeline, "_sdk_call", lambda *a: (_ for _ in ()).throw(
        server.dashboard_pipeline.PipelineError("private diagnostic")))
    r = ask(client, "Who is shown?")
    assert r.status_code == 502 and "private diagnostic" not in r.text


def test_invalid_abstention_threshold(client):
    assert ask(client, "What is the approval rate?", tau=1.5).status_code == 422


def test_invalid_mode(client):
    assert ask(client, "What is the approval rate?", mode="unknown").status_code == 400


@pytest.mark.parametrize("q", ["What is 15 multiplied by 12?", "15 x 12", "What is the capital of France?", "Who won the last cricket world cup?"])
def test_guards(client, q):
    j = ask(client, q).json()
    assert j["relevant"] is False and j.get("reason")


def test_guard_does_not_block_normal_questions():
    assert server.rule_based_irrelevant("What is the total number of claims?") is None
    assert server.rule_based_irrelevant("How many claims were approved plus pending?") is None


def test_empty_question(client):
    assert ask(client, "    ").status_code == 400


def test_long_question(client):
    assert ask(client, "x" * 301).status_code == 400


def test_not_an_image(client):
    assert ask(client, "What is the approval rate?", data=b"not an image", name="x.txt", ctype="text/plain").status_code == 415


def test_too_large(client, monkeypatch):
    monkeypatch.setattr(server, "MAX_UPLOAD_MB", 0)
    assert ask(client, "What is the approval rate?").status_code == 413


def test_busy(client):
    server.STATE["queue"] = server.MAX_QUEUE
    try:
        assert ask(client, "What is the approval rate?").status_code == 429
    finally:
        server.STATE["queue"] = 0
