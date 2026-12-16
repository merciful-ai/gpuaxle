#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -m venv .venv
if [[ "$(uname -s)" == Darwin && "$(uname -m)" == arm64 ]]; then
  .venv/bin/python -m pip install -r requirements.txt --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/metal
else
  .venv/bin/python -m pip install -r requirements.txt
fi
npm ci
printf '\nSetup complete. Run .venv/bin/python scripts/download_demo.py, then npm run build.\n'
