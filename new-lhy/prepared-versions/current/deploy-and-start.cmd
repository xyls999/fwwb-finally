@echo off
call "%~dp0deploy-lhy-test.cmd" %*
exit /b %ERRORLEVEL%
