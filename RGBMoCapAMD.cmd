@echo off
"%~dp0.venv-amd\Scripts\python.exe" -X utf8 "%~dp0tools\amd_cli.py" %*
exit /b %errorlevel%
