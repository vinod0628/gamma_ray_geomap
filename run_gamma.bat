@echo off
rem Start GammaRay Studio from source. Optional argument: a project folder or project file (*.grs.json)
rem The virtual environment lives in this folder: .venv  (create it with install_env.bat)
setlocal
cd /d "%~dp0"
set "VPY=%~dp0.venv\Scripts\python.exe"
if not exist "%VPY%" (
  echo .venv not found - run install_env.bat first.
  exit /b 1
)
"%VPY%" "%~dp0python\main.py" %*
endlocal
