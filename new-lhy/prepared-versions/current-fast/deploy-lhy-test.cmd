@echo off
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0deploy-lhy-test.ps1" %*
exit /b %ERRORLEVEL%
