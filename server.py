"""
Dashboard QA server (runs on a normal CPU, no GPU needed).

    python server.py            ->  open http://127.0.0.1:8000

API
    GET  /health   -> {"status": "ok" | "loading", "mock": bool, ...}
    POST /ask      -> multipart form: image (file) + question (text)
                      returns {"relevant": bool, "answer": str, "confidence": float, "seconds": float, "reason"?: str}

    relevant=false means "this question cannot be answered from this image" (the model declined, or a guard fired).

Settings are read from environment variables (all optional):
    ADAPTER_DIR=./adapter      folder with adapter_config.json + adapter_model.safetensors
    MODEL_ID=Qwen/Qwen2-VL-2B-Instruct
    TAU=0.5                    decline when P("<no answer>") is above this number
    MAX_IMAGE_TOKENS=640       image detail. Lower = faster but small text gets harder to read (640 is what was tested)
    MAX_NEW_TOKENS=32
    DESIGN_REPORT_MAX_NEW_TOKENS=24
    THREADS=<all cores>
    DTYPE=float32              float32 (safe) or bfloat16 (half the RAM, only fast on newer CPUs)
    MOCK=1                     skip the model and return fake answers (for building and testing the interface)
    HOST=127.0.0.1  PORT=8000  CORS_ORIGINS=*   MAX_UPLOAD_MB=10   MAX_QUEUE=3   LOG_QUESTIONS=0
"""
import csv
import io
import os
import re
import threading
import time
from urllib.parse import parse_qs, unquote, urlparse
from contextlib import asynccontextmanager

import requests
from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image
from starlette.concurrency import run_in_threadpool

HERE = os.path.dirname(os.path.abspath(__file__))
try:
    from dotenv import load_dotenv
    # Project settings in .env must override launcher defaults from run.bat.
    load_dotenv(os.path.join(HERE, ".env"), override=True)
except ImportError:
    pass

import dashboard_pipeline
import report_pipeline

MOCK = os.getenv("MOCK", "0") == "1"
DQA_BACKEND = os.getenv("DQA_BACKEND", "mock" if MOCK else "local").strip().lower()
DQA_REPORT_BACKEND = os.getenv("DQA_REPORT_BACKEND", "local").strip().lower()
if DQA_BACKEND not in {"local", "gemini", "mock"}:
    raise ValueError("DQA_BACKEND must be local, gemini, or mock")
if DQA_REPORT_BACKEND not in {"auto", "gemini", "local", "ocr"}:
    raise ValueError("DQA_REPORT_BACKEND must be auto, gemini, local, or ocr")
MODEL_ID = os.getenv("MODEL_ID", "Qwen/Qwen2-VL-2B-Instruct")
ADAPTER_DIR = os.getenv("ADAPTER_DIR", os.path.join(HERE, "adapter"))
TAU = float(os.getenv("TAU", "0.5"))
MAX_IMAGE_TOKENS = int(os.getenv("MAX_IMAGE_TOKENS", "640"))
MIN_IMAGE_TOKENS = 128
MAX_NEW_TOKENS = int(os.getenv("MAX_NEW_TOKENS", "32"))
DESIGN_REPORT_MAX_NEW_TOKENS = int(os.getenv("DESIGN_REPORT_MAX_NEW_TOKENS", "24"))
# Keep local CPU reports responsive. The parser recovers complete fields from a
# truncated response, and OCR supplementation fills readable labels/values.
REPORT_STRUCTURE_MAX_TOKENS = int(os.getenv("REPORT_STRUCTURE_MAX_TOKENS", "256"))
THREADS = int(os.getenv("THREADS", str(os.cpu_count() or 4)))
DTYPE = os.getenv("DTYPE", "float32")
HOST = os.getenv("HOST", "127.0.0.1")
PORT = int(os.getenv("PORT", "8000"))
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "10"))
MAX_QUEUE = int(os.getenv("MAX_QUEUE", "3"))
LOG_QUESTIONS = os.getenv("LOG_QUESTIONS", "0") == "1"
MAX_QUESTION_CHARS = 300
SAMPLE_DIR = os.path.join(HERE, "static", "samples")
SAMPLE_QUESTIONS = os.path.join(HERE, "dataset", "questions.csv")

ABS = "<no answer>"
SYSTEM_HINT = "Answer the question about the image briefly. If the answer is not visible, reply <no answer>."  # same prompt as training
SYSTEM_REPORT = ("Write a clear, factual summary of the uploaded dashboard image in two concise sentences. State its purpose and the most important "
                 "visible labels, values, or trend. Say if details are unreadable. Do not invent "
                 "data, calculate missing values, or focus on visual styling unless asked.")

STATE = {"loaded": False, "queue": 0, "served": 0}
LOCK = threading.Lock()          # the CPU model answers one question at a time
MODEL = {}


# --------------------------------------------------------------------------------------
# Guards: questions that can never be answered from a dashboard image
# --------------------------------------------------------------------------------------
_ARITH = re.compile(
    r"^\s*(what\s+is|what's|calculate|compute|solve)?\s*[\d.,]+\s*"
    r"(\+|-|\*|x|\u00d7|/|\u00f7|plus|minus|times|multiplied\s+by|divided\s+by)\s*[\d.,]+\s*\??\s*$", re.I)
_GENERAL = re.compile(
    r"\b(capital\s+of|prime\s+minister|president\s+of|weather|recipe|how\s+(do|to)\s+(i\s+)?bake|who\s+won|world\s+cup|"
    r"translate|tell\s+me\s+a\s+joke|stock\s+price)\b", re.I)


def rule_based_irrelevant(question: str):
    """Return a reason string if the question is plainly not about the image, else None (heuristic, deliberately narrow)."""
    if _ARITH.match(question):
        return "This is a calculation, not a question about the image."
    if _GENERAL.search(question):
        return "This looks like a general-knowledge question, not a question about the image."
    return None


# --------------------------------------------------------------------------------------
# Model loading and inference
# --------------------------------------------------------------------------------------
def load_model():
    local_needed = (DQA_BACKEND == "local" or DQA_REPORT_BACKEND in {"local", "auto"})
    if MOCK or not local_needed:
        print("Local model loading skipped (configured backends do not require it).")
        STATE["loaded"] = True
        return
    import torch
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

    if not os.path.exists(os.path.join(ADAPTER_DIR, "adapter_model.safetensors")):
        raise FileNotFoundError(
            f"Adapter not found in {ADAPTER_DIR}. Copy the folder that contains adapter_config.json and "
            f"adapter_model.safetensors there, or set ADAPTER_DIR.")
    torch.set_num_threads(THREADS)
    dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16}[DTYPE]
    t0 = time.time()
    print(f"Loading {MODEL_ID} (first run downloads about 4.4 GB) ...")
    processor = AutoProcessor.from_pretrained(MODEL_ID, min_pixels=MIN_IMAGE_TOKENS * 28 * 28,
                                              max_pixels=MAX_IMAGE_TOKENS * 28 * 28)
    base = Qwen2VLForConditionalGeneration.from_pretrained(MODEL_ID, torch_dtype=dtype, low_cpu_mem_usage=True)
    print(f"Applying adapter from {ADAPTER_DIR} ...")
    model = PeftModel.from_pretrained(base, ADAPTER_DIR)
    model = model.merge_and_unload()        # fold the adapter into the weights: faster on CPU
    model.eval()
    MODEL["processor"], MODEL["model"] = processor, model
    MODEL["abs_id"] = processor.tokenizer(ABS, add_special_tokens=False).input_ids[0]
    STATE["loaded"] = True
    print(f"Model ready in {time.time() - t0:.0f} s | threads={THREADS} | dtype={DTYPE} | image tokens<={MAX_IMAGE_TOKENS} | TAU={TAU}")


def _build_prompt(processor, question, mode="vqa"):
    hint = SYSTEM_REPORT if mode == "report" else SYSTEM_HINT
    messages = [{"role": "user", "content": [{"type": "image"},
                                             {"type": "text", "text": f"{hint}\nQuestion: {question}"}]}]
    return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def _infer_mock(img, question, mode="vqa"):
    time.sleep(1.0)
    if mode == "report":
        return ("Mock summary (example only):\n"
                "- Purpose: A dashboard showing sample performance metrics.\n"
                "- Key values: Example values are shown here; this mock does not analyze your image.\n"
                "- Trends: No real trend analysis is performed in mock mode.", 0.05)
    words = ("claim", "approval", "rate", "total", "member", "policy", "amount", "status", "user", "premium", "provider", "name", "date")
    if any(w in question.lower() for w in words):
        return "72%", 0.05
    return "", 0.97


def _infer_real(img, question, mode="vqa"):
    import torch
    processor, model, abs_id = MODEL["processor"], MODEL["model"], MODEL["abs_id"]
    enc = processor(text=[_build_prompt(processor, question, mode)], images=[img], return_tensors="pt")
    max_new_tokens = DESIGN_REPORT_MAX_NEW_TOKENS if mode == "report" else MAX_NEW_TOKENS
    with torch.inference_mode():
        try:
            if mode == "report":
                # Reports do not use abstention confidence, so avoid retaining full-vocabulary logits per token.
                seq = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True,
                                     bad_words_ids=[[abs_id]])
                pabs = 0.05
            else:
                out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True,
                                     bad_words_ids=[[abs_id]], output_logits=True, return_dict_in_generate=True)
                first = out.logits[0][0].float()      # raw first-step scores, before "<no answer>" is blocked
                seq = out.sequences
        except (TypeError, ValueError):               # older transformers: read the first-step scores with a forward pass
            first = model(**enc).logits[0, -1].float()
            seq = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True,
                                 bad_words_ids=[[abs_id]])
        if mode != "report":
            pabs = torch.softmax(first, -1)[abs_id].item()
        text = processor.batch_decode(seq[:, enc.input_ids.shape[1]:], skip_special_tokens=True)[0].strip()
    return text, pabs


def _local_report_fn(image_bytes, prompt):
    """Run report-pipeline prompts through the existing fine-tuned local model."""
    import torch
    from PIL import Image

    processor, model = MODEL["processor"], MODEL["model"]
    messages = [{"role": "user", "content": []}]
    img = None
    if image_bytes is not None:
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        img.load()
        messages[0]["content"].append({"type": "image"})
    messages[0]["content"].append({"type": "text", "text": prompt})
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    kwargs = {"text": [text], "return_tensors": "pt"}
    if img is not None:
        kwargs["images"] = [img]
    enc = processor(**kwargs)
    with LOCK, torch.inference_mode():
        seq = model.generate(**enc, max_new_tokens=REPORT_STRUCTURE_MAX_TOKENS, do_sample=False, use_cache=True)
    return processor.batch_decode(seq[:, enc.input_ids.shape[1]:], skip_special_tokens=True)[0].strip()


def _redact_secrets(value):
    secrets = [os.getenv(name, "") for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY")]
    secrets = [secret for secret in secrets if secret]
    if isinstance(value, str):
        for secret in secrets:
            value = value.replace(secret, "[redacted]")
        return value
    if isinstance(value, dict):
        return {k: _redact_secrets(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_redact_secrets(v) for v in value]
    return value


def _infer(img, question, mode="vqa"):
    with LOCK:
        return _infer_mock(img, question, mode) if MOCK else _infer_real(img, question, mode)


# --------------------------------------------------------------------------------------
# Web app
# --------------------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app):
    load_model()
    yield


app = FastAPI(title="Dashboard QA", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=[o.strip() for o in os.getenv("CORS_ORIGINS", "*").split(",")],
                   allow_methods=["*"], allow_headers=["*"])
app.mount("/static", StaticFiles(directory=os.path.join(HERE, "static")), name="static")


@app.get("/")
def index():
    return FileResponse(os.path.join(HERE, "static", "index.html"), headers={"Cache-Control": "no-store"})


@app.get("/health")
def health():
    gemini_info = dashboard_pipeline.backend_info()
    report_backend = DQA_REPORT_BACKEND
    if MOCK:
        report_backend = "mock"
    elif report_backend == "auto":
        report_backend = "gemini" if gemini_info["configured"] else ("local" if STATE["loaded"] else "ocr")
    return {"status": "ok" if STATE["loaded"] else "loading", "mock": MOCK, "queue": STATE["queue"], "served": STATE["served"],
            "tau": TAU, "image_tokens": MAX_IMAGE_TOKENS,
            "backend": "mock" if MOCK or DQA_BACKEND == "mock" else DQA_BACKEND,
            "gemini_configured": bool(gemini_info["configured"]),
            "figma_configured": bool(os.getenv("FIGMA_ACCESS_TOKEN", "").strip()),
            "report_backend": report_backend}


def _sample_key(name):
    return re.sub(r"[^a-z0-9.]", "", os.path.basename(name).lower())


@app.get("/samples")
def samples():
    """Return local sample screenshots and prompt suggestions without exposing answer labels."""
    questions = {}
    if os.path.isfile(SAMPLE_QUESTIONS):
        try:
            with open(SAMPLE_QUESTIONS, newline="", encoding="utf-8-sig") as f:
                for row in csv.DictReader(f):
                    name, prompt = row.get("image", "").strip(), row.get("question", "").strip()
                    # Blank/FILL IN rows are unfinished annotations, not useful prompt examples.
                    if name and prompt and row.get("answer", "").strip():
                        questions.setdefault(_sample_key(name), []).append(prompt)
        except (OSError, csv.Error):
            questions = {}
    result = []
    if os.path.isdir(SAMPLE_DIR):
        for name in sorted(os.listdir(SAMPLE_DIR), key=str.casefold):
            if not name.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
                continue
            path = os.path.join(SAMPLE_DIR, name)
            try:
                with Image.open(path) as image:
                    width, height = image.size
            except Exception:
                continue
            label = os.path.splitext(name)[0].replace("_", " ")
            result.append({"filename": name, "label": label, "width": width, "height": height,
                           "questions": questions.get(_sample_key(name), [])})
    return {"samples": result, "count": len(result)}


def _figma_file_key(url):
    parsed = urlparse(url.strip())
    if parsed.scheme not in {"http", "https"} or "figma.com" not in parsed.netloc:
        raise ValueError("Enter a valid Figma file or design URL.")
    parts = [unquote(p) for p in parsed.path.split("/") if p]
    try:
        index = next(i for i, part in enumerate(parts) if part in {"file", "design", "proto"})
        key = parts[index + 1]
    except (StopIteration, IndexError):
        raise ValueError("The Figma URL does not contain a file key.")
    node_id = parse_qs(parsed.query).get("node-id", [None])[0]
    return key, node_id.replace("-", ":") if node_id else None


def _first_renderable_node(node):
    if not isinstance(node, dict):
        return None
    if node.get("type") in {"FRAME", "COMPONENT", "INSTANCE", "SECTION"} and node.get("id"):
        return node["id"]
    for child in node.get("children", []) if isinstance(node.get("children"), list) else []:
        found = _first_renderable_node(child)
        if found:
            return found
    return None


@app.post("/figma-import")
def figma_import(payload: dict = Body(...)):
    """Download a Figma file/frame image using the server-side PAT."""
    token = os.getenv("FIGMA_ACCESS_TOKEN", "").strip()
    if not token:
        raise HTTPException(503, "FIGMA_ACCESS_TOKEN is not configured in .env.")
    try:
        key, node_id = _figma_file_key(str(payload.get("url", "")))
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    headers = {"X-Figma-Token": token}
    try:
        if not node_id:
            meta = requests.get(f"https://api.figma.com/v1/files/{key}", headers=headers, timeout=30)
            if meta.status_code != 200:
                if meta.status_code in (401, 403):
                    raise HTTPException(meta.status_code, "Figma rejected the token or access. Check that the PAT has file_content:read and that your account can open this file.")
                if meta.status_code == 404:
                    raise HTTPException(404, "Figma file not found. Check the file URL/key and sharing permissions.")
                raise HTTPException(meta.status_code, "Figma could not open this file.")
            document = meta.json().get("document", {})
            node_id = _first_renderable_node(document)
        if not node_id:
            raise HTTPException(400, "Add a frame node-id to the Figma URL so it can be rendered.")
        rendered = requests.get(f"https://api.figma.com/v1/images/{key}", headers=headers,
                                params={"ids": node_id, "format": "png", "scale": 1}, timeout=30)
        if rendered.status_code != 200:
            detail = rendered.json().get("err") if rendered.headers.get("content-type", "").startswith("application/json") else ""
            raise HTTPException(rendered.status_code, f"Figma could not render node {node_id}: {detail or 'check that the node-id belongs to a visible frame.'}")
        image_url = rendered.json().get("images", {}).get(node_id)
        if not image_url:
            raise HTTPException(404, "No renderable frame was found for this Figma URL.")
        image = requests.get(image_url, timeout=60)
        image.raise_for_status()
    except HTTPException:
        raise
    except requests.RequestException as exc:
        raise HTTPException(502, f"Figma request failed: {exc}")
    return Response(content=image.content, media_type="image/png",
                    headers={"Content-Disposition": f'inline; filename="figma-{key}.png"'})


@app.post("/ask")
async def ask(image: UploadFile = File(...), question: str = Form(...),
              tau: float = Form(TAU, ge=0.0, le=1.0), mode: str = Form("vqa")):
    q = " ".join(question.split())
    if not q:
        raise HTTPException(400, "Please type a question.")
    if len(q) > MAX_QUESTION_CHARS:
        raise HTTPException(400, f"The question is too long (maximum {MAX_QUESTION_CHARS} characters).")
    if mode not in {"vqa", "report"}:
        raise HTTPException(400, "Mode must be 'vqa' or 'report'.")
    data = await image.read()
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"The image is larger than {MAX_UPLOAD_MB} MB.")
    try:
        img = Image.open(io.BytesIO(data)); img.load(); img = img.convert("RGB")
    except Exception:
        raise HTTPException(415, "That file is not a readable image (use PNG, JPG or WEBP).")
    image_bytes = data
    del data                                       # nothing is written to disk

    reason = rule_based_irrelevant(q)
    if reason:
        active_backend = "mock" if MOCK or DQA_BACKEND == "mock" else DQA_BACKEND
        return {"relevant": False, "status": "Abstained", "answer": "",
                "confidence": None if active_backend == "gemini" else 0.99,
                "seconds": 0.0, "reason": reason, "backend": active_backend, "ocr_match": None}
    if STATE["queue"] >= MAX_QUEUE:
        raise HTTPException(429, "The server is busy with other questions. Please try again in a moment.")

    STATE["queue"] += 1
    t0 = time.time()
    try:
        if mode == "report":
            if MOCK:
                text, pabs = await run_in_threadpool(_infer_mock, img, q, "report")
                result = {"relevant": bool(text), "status": "Report", "answer": text,
                          "confidence": None, "seconds": round(time.time() - t0, 1),
                          "mode": mode, "tau": tau, "backend": "mock"}
            else:
                report = await run_in_threadpool(
                    report_pipeline.generate_report, image_bytes, q,
                    backend=DQA_REPORT_BACKEND, local_fn=_local_report_fn)
                json_report = report_pipeline.to_json_report(
                    report["report"], report["structure"], report["validation"],
                    image_name=os.path.basename(image.filename or "dashboard-image"))
                result = {"relevant": True, "status": "Report", "answer": report["report_markdown"],
                          "confidence": None, "seconds": report["elapsed_s"], "mode": mode, "tau": tau,
                          "report_markdown": report["report_markdown"], "report": report["report"],
                          "json_report": json_report,
                          "structure": report["structure"], "validation": report["validation"],
                          "backend": report["backend"], "model": report["model"],
                          "elapsed_s": report["elapsed_s"], "cached": report.get("cached", False)}
        elif MOCK or DQA_BACKEND == "mock":
            text, pabs = await run_in_threadpool(_infer, img, q, "vqa")
            relevant = bool(text) and pabs <= tau
            result = {"relevant": relevant, "status": "Answered" if relevant else "Abstained",
                      "answer": text if relevant else "", "confidence": round((1 - pabs) if relevant else max(pabs, 0.5), 3),
                      "seconds": round(time.time() - t0, 1), "mode": mode, "tau": tau, "backend": "mock"}
        elif DQA_BACKEND == "gemini":
            strict = tau <= 0.35
            gemini = await run_in_threadpool(dashboard_pipeline.answer_question, image_bytes, q, strict)
            relevant = not gemini["abstained"]
            result = {"relevant": relevant, "status": "Answered" if relevant else "Abstained",
                      "answer": gemini["answer"], "confidence": None,
                      "seconds": gemini["elapsed_s"], "mode": mode, "tau": tau,
                      "reason": gemini["reason"], "ocr_match": gemini["ocr_match"],
                      "backend": gemini["backend"], "model": gemini["model"],
                      "cached": gemini.get("cached", False)}
        else:
            text, pabs = await run_in_threadpool(_infer, img, q, "vqa")
            relevant = (pabs <= tau) and bool(text)
            result = {"relevant": relevant, "status": "Answered" if relevant else "Abstained",
                      "answer": text if relevant else "",
                      "confidence": round((1 - pabs) if relevant else max(pabs, 0.5), 3),
                      "seconds": round(time.time() - t0, 1), "mode": mode, "tau": tau, "backend": "local"}
    except dashboard_pipeline.QuotaExhausted:
        raise HTTPException(429, "Daily Gemini quota reached - try again later.")
    except dashboard_pipeline.NotConfigured:
        raise HTTPException(503, "Gemini API key not configured.")
    except dashboard_pipeline.PipelineError:
        raise HTTPException(502, "The Gemini pipeline could not process this request. Please try again.")
    except Exception as e:                         # keep the server alive, tell the user something useful
        raise HTTPException(500, f"The model failed to answer: {type(e).__name__}")
    finally:
        STATE["queue"] -= 1
    STATE["served"] += 1
    print(f"[ask] {result['seconds']}s mode={mode} status={result['status']} backend={result.get('backend')}" +
          (f" q={q!r}" if LOG_QUESTIONS else ""))
    return _redact_secrets(result)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=HOST, port=PORT)
