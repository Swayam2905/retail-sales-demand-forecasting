#!/usr/bin/env bash
# Full Project 1 pipeline (Linux/macOS). Windows: see run_all.bat
set -euo pipefail
cd "$(dirname "$0")/src"
python generate_data.py
python preprocess.py
python train_forecast.py
python inventory.py
python build_powerbi_data.py
python dashboard_fallback.py
cd .. && python -m pytest -q tests
