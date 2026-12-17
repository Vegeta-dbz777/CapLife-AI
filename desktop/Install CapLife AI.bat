@echo off
rem Installs CapLife AI on this computer and puts a "CapLife AI" shortcut on the desktop.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0install.ps1"
echo.
pause
