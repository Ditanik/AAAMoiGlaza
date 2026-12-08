@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
set "PY=C:\Users\danil\Documents\deepseek-harness\default-workspace\.venv-aaaglaza\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" "lab\gaze_keyboard_lab.py" %*
if errorlevel 1 pause
