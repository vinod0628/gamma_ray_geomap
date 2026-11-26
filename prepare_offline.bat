@echo off
rem ===========================================================================
rem  GammaRay Studio - prepare the OFFLINE installation package (run on a PC WITH internet)
rem
rem  Downloads into the shared wheel store E:\python_packages\ (set PYTHON_PACKAGES to use another folder):
rem    * every wheel of python\requirements-lock.txt for Windows x64 / CPython 3.10 (+ pip, wheel, setuptools)
rem    * runtime\python-3.10.11-amd64.exe and runtime\vc_redist.x64.exe
rem  Then copy this folder and E:\python_packages\ to the offline PC and run install_env.bat there.
rem
rem  Usage:   prepare_offline.bat              download (keeps the current lock file)
rem           prepare_offline.bat --relock     re-resolve python\requirements.txt and rewrite the lock file first
rem           prepare_offline.bat --no-runtime skip the Python / VC++ installers
rem  Needs any Python 3.x on PATH or the py launcher (Python 3.10 recommended).
rem ===========================================================================
setlocal
cd /d "%~dp0"
set "PY="
if exist "%~dp0.venv\Scripts\python.exe" set "PY=%~dp0.venv\Scripts\python.exe"
if not defined PY if exist "%LOCALAPPDATA%\Programs\Python\Python310\python.exe" set "PY=%LOCALAPPDATA%\Programs\Python\Python310\python.exe"
if not defined PY (
  where py >nul 2>&1 && set "PY=py -3.10"
)
if not defined PY set "PY=python"
%PY% "%~dp0python\tools\build_offline_env.py" %*
exit /b %errorlevel%
