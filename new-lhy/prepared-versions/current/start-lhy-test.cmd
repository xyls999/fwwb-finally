@echo off
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0start-lhy-test.ps1" %*
exit /b %ERRORLEVEL%
