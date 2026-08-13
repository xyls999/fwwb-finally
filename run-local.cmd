@echo off
setlocal EnableDelayedExpansion
set "ROOT=%~dp0"
set "ROOT=%ROOT:~0,-1%"
set "CONDA_PYTHON=%USERPROFILE%\miniconda3\envs\fwwb-sync\python.exe"
set "WORKSPACE_CONDA_PYTHON=%ROOT%\.conda-envs\fwwb-sync\python.exe"
set "PYTHON=%ROOT%\.tools\python\python.exe"
if exist "%WORKSPACE_CONDA_PYTHON%" (
  "%WORKSPACE_CONDA_PYTHON%" "%ROOT%\conf\local.py" --root "%ROOT%" %*
  exit /b !ERRORLEVEL!
)
if exist "%CONDA_PYTHON%" (
  "%CONDA_PYTHON%" "%ROOT%\conf\local.py" --root "%ROOT%" %*
  exit /b !ERRORLEVEL!
)
if exist "%PYTHON%" (
  "%PYTHON%" "%ROOT%\conf\local.py" --root "%ROOT%" %*
  exit /b !ERRORLEVEL!
)
python "%ROOT%\conf\local.py" --root "%ROOT%" %*
exit /b !ERRORLEVEL!
