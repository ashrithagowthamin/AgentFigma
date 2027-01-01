# DashboardQA / Figma Dashboard QA — Technical Project Report

## 1. Project objective

DashboardQA is a local visual question-answering and dashboard-structure extraction system. It accepts dashboard or Figma screenshots and produces:

- grounded answers to questions about visible content;
- abstentions when an answer is not visible or is not sufficiently supported;
- a structured, machine-readable dashboard JSON report;
- optional OCR evidence and KPI verification;
- a Markdown report and a browser print view that can be saved as PDF;
- optional Figma file/frame import through the Figma REST API.

The application is intentionally image-grounded. It should not calculate values, use outside knowledge, or invent fields that cannot be read from the supplied image.

## 2. Model and adapter

### Base model

The project uses `Qwen/Qwen2-VL-2B-Instruct`, a 2-billion-parameter vision-language instruction model. Qwen receives the uploaded image together with a question or extraction prompt. The processor uses the Qwen2-VL image processor and chat template stored with the adapter.

### LoRA adapter

The existing adapter is loaded on top of the base Qwen2-VL model with PEFT. The adapter metadata confirms:

| Setting | Value |
|---|---|
| Base model | `Qwen/Qwen2-VL-2B-Instruct` |
| PEFT type | LoRA |
| Rank (`r`) | 16 |
| LoRA alpha | 32 |
| Dropout | 0.05 |
| Task type | Causal language modeling |
| Target modules | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `up_proj`, `down_proj`, `gate_proj` |
| Adapter weights | `adapter/adapter_model.safetensors` |

The repository contains the trained adapter artifacts, tokenizer, processor configuration, chat template, and abstention threshold. It does not contain the original training notebook, optimizer state, epoch count, learning rate, batch size, or training logs. Therefore those training hyperparameters must not be claimed as known from this repository.

### Abstention

`adapter/abstain_threshold.json` records a tuned abstention value of `0.65` and the model's no-answer token ID. Runtime `TAU` can override the threshold. A lower threshold is more cautious; a higher threshold answers more often.

## 3. Dataset

The local dataset is stored under `dataset/` and contains dashboard screenshots plus `questions.csv`.

The CSV has 225 annotated records plus a header. Each record contains:

```text
image, question, answer, type, confidence
```

The annotations include number questions, text/entity questions, status questions, and explicitly unanswerable questions. Example topics include total claims, approval rate, pending reviews, claim status, member names, claim type, and logged-in user.

The repository also contains a bundled screenshot gallery. The application reads only nonblank question prompts for suggestions; answer labels are not sent to the browser as prompt suggestions.

### Dataset limitations

The dataset is synthetic dashboard-style data focused largely on insurance/claims workflows. It is not a representative benchmark of all real Figma dashboards. It should not be treated as evidence of production accuracy on arbitrary BI tools, medical records, or live business data.

## 4. Training information and reproducibility

The adapter is an externally produced fine-tuned artifact. This repository documents how to use it, not how it was trained. To make training fully reproducible, the project would additionally need:

- the exact training dataset version and split;
- preprocessing and chat-template construction code;
- training/validation/test split counts;
- optimizer, scheduler, learning rate, batch size, accumulation, and epoch settings;
- random seeds;
- checkpoint selection rule;
- evaluation scripts and raw predictions.

Without those files, the correct statement is: **the application uses an existing Qwen2-VL LoRA adapter trained outside this repository**.

## 5. Inference pipeline

### VQA path

1. The server receives an image and question through `POST /ask`.
2. The image is decoded and prepared in memory.
3. Lightweight rule guards reject calculation/general-knowledge questions that are outside the image-grounded task.
4. Qwen2-VL plus the LoRA adapter generates an answer.
5. The answer is normalized, checked for abstention, and returned with backend, confidence, timing, and optional OCR-match information.
6. Identical image/question requests are cached in memory to avoid repeated model inference during the server session.

### Structured report path

1. The image is prepared and a layout/OCR pass is attempted.
2. Qwen receives a compact JSON extraction prompt for KPIs, charts, tables, title, navigation, filters, and visible text.
3. Truncated JSON is parsed with recovery logic that preserves complete objects.
4. If KPI/chart sections are missing or suspicious, a focused recovery prompt requests those sections again.
5. Tesseract OCR, when installed, supplements readable labels and values and verifies KPI values without overwriting model content.
6. The result is normalized into the stable DashboardQA schema and rendered as Markdown, JSON, and PDF-ready print content.

### OCR

OCR is optional. Python `pytesseract` is included, but the Tesseract desktop executable must also be installed and configured with `TESSERACT_CMD`. If Tesseract is unavailable, Qwen can still answer and extract visually, but OCR cross-checking is unavailable and the JSON report records that limitation.

## 6. JSON report format

The canonical schema is `schemas/dashboard-report.schema.json`. Major fields are:

- `source`: filename and processing mode;
- `dashboard`: title, company, page, period, and user;
- `navigation` and `filters`;
- `kpi_cards`, `charts`, `tables`, and `components`;
- `layout`: 12-column widget mapping when valid bounds are available;
- `summary`, `insights`, `caveats`, `validation`, and `other_text`.

Every KPI includes a source and may include `verified: true`, `false`, or `null`. `null` means OCR was not available or could not verify that value; it is not a claim that the value is correct.

## 7. Figma import

The optional `POST /figma-import` endpoint accepts a Figma file or frame URL. The server extracts the file key and optional `node-id`, authenticates with `FIGMA_ACCESS_TOKEN`, downloads a rendered PNG, and passes that PNG through the normal pipeline. Frame links containing `node-id=123-456` are preferred. The token remains server-side in `.env` and must have the `file_content:read` scope.

## 8. Testing and results

The repository includes offline tests under `tests/` for:

- answer parsing, abstention, OCR disagreement handling, caching, and guards;
- report layout pairing, JSON extraction, validation, fallback behavior, and caching;
- FastAPI health, upload validation, mock-mode VQA/report endpoints, and error handling.

These tests mock model/network calls and are designed to verify software behavior without downloading Qwen. They are not a measurement of real Qwen accuracy. The README contains a historical project claim of approximately 97% on direct synthetic insurance-dashboard questions; that figure is not independently reproducible from the current repository because the original evaluation predictions and split are not included.

## 9. Known performance and quality limits

- CPU Qwen inference can take minutes, especially for structured reports and recovery passes.
- GPU inference is strongly recommended for interactive use.
- Small text, dense tables, and chart values may be unreadable.
- The LoRA adapter was designed for VQA; structured JSON extraction is prompt-driven and can still be partial.
- OCR verification depends on the external Tesseract installation.
- The system should not be used as a medical, financial, insurance, or compliance decision-maker without independent verification.

## 10. Reproduction

```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
.\run.bat
```

Wait for `Model ready` and open `http://127.0.0.1:8000`.

For command-line VQA:

```powershell
python ask_cli.py path\to\image.png "What is the approval rate?"
```

For a real model run, keep `MOCK=0` and place the adapter files under `adapter/` or set `ADAPTER_DIR`.

## 11. Privacy and deployment

By default, images are processed in memory and the server binds to `127.0.0.1`. Do not commit `.env`, Figma tokens, real member data, or health data. Free cloud services often lack enough RAM for the complete Qwen model; a CPU Hugging Face Space is the closest free option but will be slow and may sleep. Persistent report storage and production access control are not implemented.

