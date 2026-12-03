@echo off
setlocal DisableDelayedExpansion
cd /d "%~dp0"
"%~dp0.venv-amd\Scripts\python.exe" -X utf8 "%~dp0tools\amd_gui.py" %*
if errorlevel 1 pause
