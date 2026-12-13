@echo off
rem Double-click to start the whole system (mock D + emotion + memory + X-CPS + answers).
rem Same as: python start.py   (extra options are passed on, e.g. start.bat --model local)
rem First time on this computer: SETUP.md (an environment, then python install.py).
cd /d "%~dp0"
set "PY=%TTYW_PYTHON%"
if "%PY%"=="" if exist ".ttyw-python" set /p PY=<.ttyw-python
if "%PY%"=="" if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
if "%PY%"=="" set "PY=python"
"%PY%" start.py %*
if errorlevel 1 pause
