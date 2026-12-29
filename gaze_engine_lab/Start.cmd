@echo off
setlocal
pushd "%~dp0.."
set "PYTHONUTF8=1"
set "PYTHONNOUSERSITE=1"
set "PIP_DISABLE_PIP_VERSION_CHECK=1"
set "ENV=%LOCALAPPDATA%\AAAMoiGlaza\Lab-313-v1"
set "PY=%ENV%\Scripts\python.exe"
if not exist "%PY%" (
    py -3.13 -m venv "%ENV%" || goto failed
)
if not exist "%ENV%\installed-1" (
    "%PY%" -m pip install --only-binary=:all: -r gaze_engine_lab\requirements.txt || goto failed
    "%PY%" -m pip check || goto failed
    echo ok>"%ENV%\installed-1"
)
if /i "%~1"=="setup" (
    "%PY%" -c "from gaze_engine_lab.camera import face_model; face_model(download=True)" || goto failed
    "%PY%" -m gaze_engine_lab.ov_fetch || goto failed
    goto ready
)
if /i "%~1"=="research" (
    "%PY%" -m pip install --only-binary=:all: --no-deps "https://files.pythonhosted.org/packages/0a/ae/c33a004452d6379d2e8b041edb7da8c2a6ee1b819f435f10f2fbe44e61c1/mnn-3.6.2-cp313-cp313-win_amd64.whl#sha256=ca2ce144923b820cf5bf39afb99783cb0aafe43a216dfec1fc0646ed9be44909" || goto failed
    "%PY%" -m gaze_engine_lab.gf_fetch || goto failed
    "%PY%" -m pip check || goto failed
    goto ready
)
set "GAZE_FETCH_ON_CAMERA=1"
"%PY%" -m gaze_engine_lab || goto failed
:ready
popd
exit /b 0
:failed
echo Lab startup failed. Install Python 3.13 x64 with py launcher. See README.md
popd
pause
exit /b 1
