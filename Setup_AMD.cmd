@echo off
setlocal DisableDelayedExpansion
cd /d "%~dp0"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\amd_bootstrap.ps1" %*
set "result=%ERRORLEVEL%"
if not "%result%"=="0" echo AMD setup failed. Read the error above and rerun Setup_AMD.cmd to retry.
if "%~1"=="" pause
exit /b %result%
