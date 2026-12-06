@echo off
setlocal
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\sign-extension.ps1" %*

pause
exit /b %ERRORLEVEL%
