# Prompt to paste into Antigravity

You are working on **DashboardQA**, a small web app for a health-insurance company. A user uploads a screenshot of a dashboard,
types a question, and the app answers from the image, or says the question is irrelevant when the answer is not on the screen.
A Python server (`server.py`, FastAPI) runs a small vision-language model on CPU. The front end is a single file, `static/index.html`.

## Rules (do not break these)
1. **Do not change the API contract.** `POST /ask` takes multipart form data (`image`, `question`) and returns
   `{"relevant": bool, "answer": str, "confidence": number 0-1, "seconds": number, "reason"?: str}`. `GET /health` returns `{"status": "ok"|"loading", "mock": bool, ...}`.
2. **Do not edit the model code** in `server.py` (`load_model`, `_infer_real`, the guards, the TAU logic). If you think something there is wrong, stop and explain instead of changing it.
3. The front end must stay **one dependency-free file** (no CDN, no npm, no external network calls) so it works offline.
4. **Never store uploaded images or questions** (no files, no database, no logging of question text).
5. Always develop with the fake model: run `MOCK=1 python server.py` (Windows cmd: `set MOCK=1` then `python server.py`). Do not try to load the real model.

## Tasks
1. Start the server in mock mode and open http://127.0.0.1:8000 in the browser. Check every state and take a screenshot of each:
   empty, image uploaded, loading, **Answered** (ask: "What is the approval rate?"), **Irrelevant** (ask: "Describe the mood of the artist"),
   guard (ask: "What is 15 multiplied by 12?"), and **error** (stop the server, then ask).
2. Polish `static/index.html`: clean, professional look suited to an insurance company, readable on a phone and a laptop,
   visible keyboard focus, proper labels for screen readers, and dark mode that follows the system setting. Keep all existing behaviour.
3. Add a small **"How to ask good questions"** panel: use the same words as on the dashboard (for example "Member ID"), ask for one value at a time,
   and do not ask for calculations or general knowledge.
4. Show the response time and a clear message that on a normal CPU an answer can take up to a minute.
5. Run `pytest -q` and keep all tests passing. Add tests for anything you change in the API (there should be none).
6. Write `DEMO.md` (one page): how to start the app, three example questions, and what to say if an answer looks wrong.

## Done when
All tests pass, every state above works in the browser in mock mode, and you have listed exactly which files you changed.
