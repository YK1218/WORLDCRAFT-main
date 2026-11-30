@echo off
rem Double-click to start WorldCraft Live. Options pass through, e.g.  start.bat --engine mock
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo .venv not found - run setup.bat first.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" run.py %*
pause
