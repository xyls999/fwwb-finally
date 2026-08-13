@echo off
call "%~dp0current-fast\deploy-and-start.cmd" %*
exit /b %ERRORLEVEL%
