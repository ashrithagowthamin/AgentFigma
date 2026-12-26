#!/usr/bin/env bash
# Starts the Dashboard QA server on macOS / Linux (run setup from README.md first).
# Optional Gemini settings are loaded from .env; never put API keys in this script.
cd "$(dirname "$0")"
[ -d .venv ] || { echo "The virtual environment is missing. Follow Step 2 in README.md first."; exit 1; }
source .venv/bin/activate
export TAU="${TAU:-0.5}"
export ADAPTER_DIR="${ADAPTER_DIR:-$(pwd)/adapter}"
echo "Starting... the first start downloads the model (about 4.4 GB) and loading takes a minute or two."
python server.py
