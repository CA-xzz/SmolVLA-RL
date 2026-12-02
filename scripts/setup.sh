#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ! -x .venv/bin/python ]]; then
  "${PYTHON:-python3.11}" -m venv .venv
fi
.venv/bin/python -m pip install -r requirements-runtime.txt
.venv/bin/python -m pip install --no-deps lerobot==0.4.4
.venv/bin/python -m pip install --no-deps -e .
if [[ ! -d vendor/libero ]]; then
  mkdir -p vendor
  if [[ -n "${LIBERO_SOURCE:-}" ]]; then
    cp -a "$LIBERO_SOURCE" vendor/libero
  else
    .venv/bin/python -m pip install --no-deps --target vendor rlinf-libero==0.1.3
  fi
fi
HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 .venv/bin/python scripts/download_libero_assets.py
.venv/bin/python scripts/configure_runtime.py
