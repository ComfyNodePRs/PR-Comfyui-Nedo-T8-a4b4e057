@echo off
setlocal
cd /d "%~dp0"
set "PYTHONHOME="
set "PYTHONPATH="
set PYTHONUTF8=1
set PYTHONNOUSERSITE=1
set PYVISTA_OFF_SCREEN=true
set "PY=%~dp0runtime\python.exe"
if not exist "%PY%" set "PY=%~dp0.runtime\Scripts\python.exe"
if not exist "%PY%" (
    echo NeDO Python runtime is missing.
    pause
    exit /b 1
)
"%PY%" -X utf8 -m desktop %*
if errorlevel 1 pause
