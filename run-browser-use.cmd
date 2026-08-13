@echo off
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run-browser-use.ps1" %*
exit /b %ERRORLEVEL%
