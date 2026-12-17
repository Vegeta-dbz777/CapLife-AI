@echo off
rem Finds out why CapLife AI does not start on this computer and saves a report (diagnose.txt).
"%~dp0..\.venv\Scripts\python.exe" "%~dp0diagnose.py"
echo.
pause
