@echo off
setlocal
pushd "%~dp0.."
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -m gaze_desktop %*
) else (
    python -m gaze_desktop %*
)
set "result=%errorlevel%"
popd
if not "%result%"=="0" pause
exit /b %result%
