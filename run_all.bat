@echo off
REM Full Project 1 pipeline for Windows 10/11 (run from an activated virtualenv)
cd /d "%~dp0src"
python generate_data.py || exit /b 1
python preprocess.py || exit /b 1
python train_forecast.py || exit /b 1
python inventory.py || exit /b 1
python build_powerbi_data.py || exit /b 1
python dashboard_fallback.py || exit /b 1
cd /d "%~dp0"
python -m pytest -q tests
