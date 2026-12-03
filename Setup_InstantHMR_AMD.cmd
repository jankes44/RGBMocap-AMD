@echo off
setlocal DisableDelayedExpansion
cd /d "%~dp0"
if not exist ".venv-amd\Scripts\python.exe" (
  echo Run Setup_AMD.cmd first.
  pause
  exit /b 1
)
".venv-amd\Scripts\python.exe" -X utf8 "tools\setup_instant_amd.py"
set "result=%ERRORLEVEL%"
if not "%result%"=="0" echo InstantHMR setup failed. Read the error above before retrying.
pause
exit /b %result%
