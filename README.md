# DashboardQA on a normal computer (no GPU)

Upload a dashboard screenshot, type a question, get the answer, or "Irrelevant" when the answer is not on the screen.
The default question-answering and structured-report backend is Qwen2-VL-2B with your fine-tuned adapter on CPU. Reports are generated locally by default. Gemini remains an optional backend only when explicitly selected.

The app also includes a local screenshot gallery, dataset question suggestions, structured JSON report export, and a print layout that can be saved as PDF from the browser.

**What to expect:** CPU response time depends heavily on the computer, image, and answer length. It can take from under a minute to a few minutes; the page shows a timer. The first question after starting is slower.

## What you need
| | |
|---|---|
| Memory | 16 GB RAM recommended (the model needs about 10 to 12 GB free). With 8 GB it will not fit. |
| Disk | About 10 GB free (4.4 GB model download plus libraries) |
| Python | 3.10, 3.11 or 3.12 from python.org (tick "Add Python to PATH" on Windows) |
| Internet | Only for setup and the first start (to download the model) |
| Adapter | The folder with `adapter_config.json` and `adapter_model.safetensors` (Step 1) |

## Step 1: Put your adapter in the `adapter` folder
1. On Kaggle open the dataset **adapters2** (or your training notebook's output) and click **Download**. Unzip it.
2. Find the folder `vqa_full/final_adapter`. It contains `adapter_config.json` and `adapter_model.safetensors`.
3. Create a folder called `adapter` inside `dashboard_qa_app` and copy those files into it. You should now have
   `dashboard_qa_app/adapter/adapter_model.safetensors`.

(Alternative: the earlier adapter, `modeladapaters/qwen2vl-vqa-lora`. It answers in full sentences and is more robust to rewording.)

## Step 2: Install (once)
Open a terminal in the `dashboard_qa_app` folder.

**Windows (PowerShell):**
```
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```
**macOS / Linux:**
```
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```
If you see an error that mentions `torchao`, run `pip uninstall -y torchao` and try again.

## Step 3: Start the real model
Start the application with the real Qwen2-VL model and your LoRA adapter:
* **Windows:** double-click `run.bat`
* **macOS / Linux:** `./run.sh`

The first start downloads the model (4.4 GB) and loads it, which takes a few minutes. Wait for
`Model ready in ... s`, then open http://127.0.0.1:8000. The status dot at the top turns green.

## Step 4: Use it
1. Drop in a dashboard image.
2. Ask using the same words as on the screen ("Member ID", not "membership number"), or use the voice button if your browser supports speech recognition.
3. The optional auto-run checkbox submits the recognized prompt when speaking ends. In Brave, the first use may prompt you to install its English speech model (about 700 MB); allow the download, then click **Speak** again. After that, Brave can transcribe English offline. Allow microphone access for `127.0.0.1`. Other browsers may use an online speech service.
4. Choose **Design Report + JSON** and click **Generate Structured JSON Report**. The readable report and its machine-readable JSON appear in the results panel. The JSON follows the documented 12-column schema. Use **Download JSON** to save the JSON file, or **Save PDF (Report + JSON)** and choose Save as PDF in the browser. The report flags details it cannot read and does not invent missing data. Check important values against the image.
5. Adjust the abstention threshold: cautious declines more uncertain answers; permissive answers more often but may be less reliable.

Choose one of the bundled **Sample screens** to load a dataset screenshot. Its nonblank labeled questions appear as prompt suggestions; the answer labels stay in the local CSV and are not sent to the browser. Voice input works with both question and report prompts.

The JSON format is documented by [`schemas/dashboard-report.schema.json`](schemas/dashboard-report.schema.json). It uses generic dashboard fields so it can represent claims, policies, analytics, forms, tables, and other screen types without adding payroll-only fields to unrelated screenshots. The 12-column grid is declared in the report, and widget bounds are included only when the model returns valid normalized coordinates.

Ask one thing at a time. Avoid calculations ("total of approved claims") and general knowledge: the model is weak at counting and
adding, and those questions are declined.

You can also ask from the command line: `python ask_cli.py path\to\image.png "What is the approval rate?"`

## Settings (environment variables, all optional)
| Variable | Default | What it does |
|---|---|---|
| `TAU` | 0.5 | Decline when the model's chance of "no answer" is above this. Lower = declines more. |
| `MAX_IMAGE_TOKENS` | 640 | Image detail. 400 is about 40% faster but small text gets harder to read. 640 is what was tested. |
| `MAX_NEW_TOKENS` | 32 | Longest answer |
| `REPORT_STRUCTURE_MAX_TOKENS` | 512 | Maximum tokens for JSON extraction. Larger values allow longer reports but take more time. |
| `THREADS` | all cores | CPU threads. Close other programs for more speed. |
| `DTYPE` | float32 | `bfloat16` halves the memory, but is only fast on newer CPUs |
| `ADAPTER_DIR` | `./adapter` | Where the adapter is |
| `MOCK` | 0 | `1` = fake answers, no model |
| `HOST` / `PORT` | 127.0.0.1 / 8000 | Use `HOST=0.0.0.0` to let others on your network open it (think about privacy first) |
| `LOG_QUESTIONS` | 0 | `1` also prints the question text in the console |

## Gemini backend

Gemini is optional. Get an API key at [Google AI Studio](https://aistudio.google.com/apikey), then copy `.env.example` to `.env` and set `GEMINI_API_KEY`. The app loads `.env` at startup. Keep the key private; `.env` is excluded by `.gitignore`.

For an existing installation, activate `.venv` and run `pip install -r requirements.txt` once to install the Gemini SDK and optional OCR Python package. The local model and adapter do not require a Gemini key.

`DQA_BACKEND` selects the Ask Question backend: `local` (default), `gemini`, or `mock`. `DQA_REPORT_BACKEND` selects Design Report: `local` (default), `gemini`, or `ocr`. Explicit Gemini mode needs a configured key. Gemini requests send the uploaded image to Google's API; the page shows a privacy notice when Gemini is active. Free-tier model access and request/token limits vary by model and project, and can change; check Google's [current Gemini rate limits](https://ai.google.dev/gemini-api/docs/rate-limits) and [pricing and free-tier details](https://ai.google.dev/gemini-api/docs/pricing).

The OCR check is optional. Install the Tesseract OCR application separately from the Python requirements. On Windows, install a Tesseract build such as the [UB Mannheim installer](https://github.com/UB-Mannheim/tesseract/wiki), then set `TESSERACT_CMD` in `.env` to the installed `tesseract.exe` path. Without Tesseract, the Gemini and local vision models still work, but OCR verification and the OCR-only report have less information.

Example `.env` settings:

```dotenv
GEMINI_API_KEY=your-key-here
DQA_BACKEND=gemini
DQA_REPORT_BACKEND=local
# TESSERACT_CMD=C:\\Program Files\\Tesseract-OCR\\tesseract.exe
```

`run.bat` defaults reports to the fast OCR fallback so the report button stays responsive on CPU-only machines. Set `DQA_REPORT_BACKEND=local` when you want the Qwen vision model to extract the report; that mode is slower and requires a larger report-token budget.

## Troubleshooting
| Problem | Fix |
|---|---|
| "Adapter not found" | Step 1: the file must be at `adapter/adapter_model.safetensors`, or set `ADAPTER_DIR` |
| Out of memory or the computer freezes | Close other programs. Try `DTYPE=bfloat16` and `MAX_IMAGE_TOKENS=400`. Needs 16 GB RAM. |
| Very slow | Set `MAX_IMAGE_TOKENS=400`; close other programs; check `THREADS` equals your core count |
| "Port already in use" | `PORT=8001` |
| Page says "Server not reachable" | The server is still loading, or it was stopped. Look at the terminal. |
| `ModuleNotFoundError` | Activate the virtual environment first (`.venv\Scripts\activate`) |
| A Hugging Face warning about unauthenticated requests | Harmless |

## Building the interface with Antigravity
1. Open this folder in Antigravity.
2. Paste the contents of `ANTIGRAVITY_PROMPT.md` as the task.
3. Keep the real local Qwen2-VL + LoRA backend enabled; do not set `MOCK=1`.
4. Review what it changed. The prompt tells it not to touch the model code or the API.

## Privacy
* Uploaded images and questions are processed in memory and never saved by this app.
* By default only your own computer can open the page (`127.0.0.1`).
* With Gemini active, uploaded images are sent to Google's Gemini API for processing.
* This is a demo. Do not use real member or health data unless your organisation has approved it.

## Honest limits
* The model was tested on AI-generated insurance dashboards (about 97% correct on direct "read this value" questions) and on a small set
  of unrelated questions. It has not been tested on real dashboards from a BI tool.
* It sometimes refuses a valid question that is worded differently from the label on the screen, and it can still invent an answer for a
  plausible field that is not shown. Check important values on the image.
* The calculation and general-knowledge guards in `server.py` are simple pattern rules, not a full classifier.
