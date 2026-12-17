@echo off
rem Removes the CapLife AI shortcuts and its Python environment.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0uninstall.ps1"
echo.
pause
