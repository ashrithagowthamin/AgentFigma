# DashboardQA demo

## Start the app

1. In PowerShell, open this folder: `dashboard_qa_app`.
2. Install the dependencies as described in `README.md` (CPU PyTorch is enough).
3. Start the real model with `run.bat` (Windows) or `./run.sh` (macOS/Linux). The first start downloads the model; wait for `Model ready` before using the page.
4. Open <http://127.0.0.1:8000>, upload a dashboard image, and ask a question.
5. Select **Design Report + JSON** and click **Generate Structured JSON Report**. The readable report and JSON appear together. Use **Download JSON** or **Save PDF (Report + JSON)** and choose **Save as PDF** in the browser dialog.
6. Pick a screenshot from **Sample screens** to explore the bundled local dataset and its question prompts. Voice input works for both VQA questions and report prompts. Local Qwen2-VL + LoRA is the default for both.

## Example questions

- What is the approval rate?
- What is the Member ID?
- What is the status of claim CLM10245?

Use the same wording as the dashboard and ask for one value at a time. Answers on a normal CPU can take several minutes.

## If an answer looks wrong

Check the value against the dashboard image. Try asking with the exact label shown on the screen and one value per question. The model can misread small text or give an incorrect answer, so do not rely on it for important decisions.
