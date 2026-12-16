#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
# Install GTK/WebKit and python3-gi from your distro first (see BUILDING.md).
python3 -m venv --system-site-packages .venv
.venv/bin/python -m pip install -r requirements-cuda.txt --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
npm ci
npm run build
printf '\nLaunch: .venv/bin/python -m gpuaxle.desktop\n'
