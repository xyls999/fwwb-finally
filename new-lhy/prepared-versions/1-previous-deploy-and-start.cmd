@echo off
call "%~dp0previous-1\deploy-and-start.cmd" %*
exit /b %ERRORLEVEL%
