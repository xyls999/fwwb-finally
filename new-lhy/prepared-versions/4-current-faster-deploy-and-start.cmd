@echo off
call "%~dp0current-faster\deploy-and-start.cmd" %*
exit /b %ERRORLEVEL%
