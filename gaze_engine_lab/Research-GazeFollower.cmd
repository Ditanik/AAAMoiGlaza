@echo off
echo GazeFollower 1.1.1 / MGazeNet - CC BY-NC-SA 4.0. Non-commercial research only.
echo https://creativecommons.org/licenses/by-nc-sa/4.0/
echo See GF.md and LICENSES.md. Downloads MNN and verified upstream base.mnn.
choice /m "Install for non-commercial research"
if errorlevel 2 exit /b
call "%~dp0Start.cmd" research || exit /b 1
call "%~dp0Start.cmd"
