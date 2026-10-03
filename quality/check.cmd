@echo off
rem Deterministic quality gate for Windows CMD and PowerShell.
setlocal
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "AUTOXPS_GATE_PY=%~dp0..\.venv\Scripts\python.exe"
if not exist "%AUTOXPS_GATE_PY%" set "AUTOXPS_GATE_PY=%~dp0..\.venv\bin\python.exe"
"%AUTOXPS_GATE_PY%" "%~dp0run_checks.py" %*
exit /b %errorlevel%
