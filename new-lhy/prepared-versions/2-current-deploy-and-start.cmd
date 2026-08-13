@echo off
call "%~dp0current\deploy-and-start.cmd" %*
exit /b %ERRORLEVEL%
