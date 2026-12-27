@echo off
setlocal
pushd "%~dp0.."
set "PYTHONUTF8=1"
if exist ".venv\Scripts\python.exe" goto local
python -c "import PyQt6.QtWidgets, numpy, cv2, mediapipe, psutil" >nul 2>nul
if errorlevel 1 goto setup
python -m gaze_desktop %*
goto finish
:setup
echo Preparing local Python environment for AAAMoiGlaza...
python -m venv .venv
if errorlevel 1 goto finish
:local
".venv\Scripts\python.exe" -c "import PyQt6.QtWidgets, numpy, cv2, mediapipe, psutil" >nul 2>nul
if not errorlevel 1 goto launch
".venv\Scripts\python.exe" -m pip install -r gaze_desktop\requirements.txt
if errorlevel 1 goto finish
:launch
".venv\Scripts\python.exe" -m gaze_desktop %*
:finish
set "result=%errorlevel%"
popd
if not "%result%"=="0" pause
exit /b %result%
