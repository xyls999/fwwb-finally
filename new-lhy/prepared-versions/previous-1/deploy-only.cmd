@echo off
call "%~dp0deploy-lhy-test.cmd" -NoStart %*
exit /b %ERRORLEVEL%
