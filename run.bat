@echo off
REM Starts the Dashboard QA server on Windows (run setup from README.md first).
REM Optional Gemini settings are loaded from .env; never put API keys in this script.
cd /d %~dp0
if not exist .venv\Scripts\activate.bat (
  echo The virtual environment is missing. Follow Step 2 in README.md first.
  pause
  exit /b 1
)
call .venv\Scripts\activate.bat
set HF_HOME=%~dp0.model_cache
if "%DTYPE%"=="" set DTYPE=bfloat16
if "%MAX_IMAGE_TOKENS%"=="" set MAX_IMAGE_TOKENS=400
if "%MAX_NEW_TOKENS%"=="" set MAX_NEW_TOKENS=16
if "%REPORT_STRUCTURE_MAX_TOKENS%"=="" set REPORT_STRUCTURE_MAX_TOKENS=256
if "%THREADS%"=="" set THREADS=8
if "%TAU%"=="" set TAU=0.5
if "%ADAPTER_DIR%"=="" set ADAPTER_DIR=%~dp0adapter
if "%DQA_REPORT_BACKEND%"=="" set DQA_REPORT_BACKEND=local
echo Starting with image tokens=%MAX_IMAGE_TOKENS%, answer tokens=%MAX_NEW_TOKENS%, report tokens=%REPORT_STRUCTURE_MAX_TOKENS%, threads=%THREADS%, dtype=%DTYPE%.
echo The first start downloads the model (about 4.4 GB) and loading takes a minute or two.
python server.py
pause
