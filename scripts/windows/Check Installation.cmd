@echo off
start "" /wait "%~dp0DSP Facial Studio.exe" --check
exit /b %errorlevel%
