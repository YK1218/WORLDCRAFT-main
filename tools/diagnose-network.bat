@echo off
rem Read-only network check for phone access. Writes netdiag.log in the project folder.
set "PS=%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe"
"%PS%" -NoProfile -ExecutionPolicy Bypass -File "%~dp0diagnose-network.ps1"
