# DashboardQA demo

## Start the app

1. In PowerShell, open this folder: `dashboard_qa_app`.
2. Install the dependencies as described in `README.md` (CPU PyTorch is enough).
3. For a quick demo without downloading the model, run:

   ```powershell
   $env:MOCK = "1"
   python server.py
   ```

4. Open <http://127.0.0.1:8000>, upload a dashboard image, and ask a question. Mock mode uses fake answers. Stop it with Ctrl+C.
5. For real answers, run `run.bat`. The first start downloads the model; wait for `Model ready` before using the page.
6. Select **Design Report** and click **Generate Answer** to see a structured report with verified or flagged metrics, chart summaries, cited findings, and caveats. Copy `.env.example` to `.env` and configure `GEMINI_API_KEY` to use Gemini; without a key the report uses the selected local or OCR-only backend.

## Example questions

- What is the approval rate?
- What is the Member ID?
- What is the status of claim CLM10245?

Use the same wording as the dashboard and ask for one value at a time. Answers on a normal CPU can take several minutes.

## If an answer looks wrong

Check the value against the dashboard image. Try asking with the exact label shown on the screen and one value per question. The model can misread small text or give an incorrect answer, so do not rely on it for important decisions.
