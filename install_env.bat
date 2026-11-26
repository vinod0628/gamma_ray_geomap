@echo off
rem ===========================================================================
rem  GammaRay Studio - offline environment installer (Windows x64)
rem
rem  Creates .venv (in this folder, Python 3.10) from the shared wheel store E:\python_packages\ with NO internet:
rem    1. Python 3.10.11   - uses an existing install, else installs E:\python_packages\runtime\python-3.10.11-amd64.exe (per-user)
rem    2. VC++ runtime     - installs E:\python_packages\runtime\vc_redist.x64.exe only if msvcp140_1.dll is missing (needs admin)
rem    3. .venv            - python -m venv, then pip install --no-index from E:\python_packages\
rem    4. pip check + smoke test (python\tools\pip_check.py, python\tools\smoke_test.py)
rem
rem  The wheel store is shared by all projects; missing wheels are added on a PC with internet by prepare_offline.bat.
rem  To use another location:  set PYTHON_PACKAGES=D:\other\python_packages
rem  GDAL / PROJ are provided by the rasterio and pyogrio wheels - no separate GDAL install is needed.
rem
rem  Usage:   install_env.bat            install / repair
rem           install_env.bat /clean     delete .venv first, then install
rem           install_env.bat /test      only run the checks
rem ===========================================================================
setlocal EnableExtensions
cd /d "%~dp0"
set "ROOT=%~dp0"
set "SRC=%ROOT%python"
rem shared offline wheel store (common to all projects); override with the PYTHON_PACKAGES variable
if not defined PYTHON_PACKAGES set "PYTHON_PACKAGES=E:\python_packages"
set "WHL=%PYTHON_PACKAGES%"
set "RT=%WHL%\runtime"
set "VENV=%ROOT%.venv"
set "VPY=%VENV%\Scripts\python.exe"
set "REQ=%SRC%\requirements-lock.txt"
set "PIP_DISABLE_PIP_VERSION_CHECK=1"

if /i "%~1"=="/test" goto :checks

if not exist "%WHL%\rasterio-*.whl" (
  echo [ERROR] shared wheel folder is missing or incomplete: %WHL%
  echo         Run prepare_offline.bat on a PC with internet first and copy the wheel folder to %WHL%.
  goto :fail
)
if not exist "%REQ%" (
  echo [ERROR] missing %REQ%
  goto :fail
)

rem ---------------------------------------------------------------- 1. Python 3.10
echo.
echo [1/4] Python 3.10
set "PY="
if exist "%LOCALAPPDATA%\Programs\Python\Python310\python.exe" set "PY=%LOCALAPPDATA%\Programs\Python\Python310\python.exe"
if not defined PY if exist "%ProgramFiles%\Python310\python.exe" set "PY=%ProgramFiles%\Python310\python.exe"
if not defined PY (
  if not exist "%RT%\python-3.10.11-amd64.exe" (
    echo [ERROR] Python 3.10 not found and %RT%\python-3.10.11-amd64.exe is missing.
    goto :fail
  )
  echo       not found - installing Python 3.10.11 for the current user ...
  "%RT%\python-3.10.11-amd64.exe" /quiet InstallAllUsers=0 PrependPath=0 Include_launcher=0 Include_test=0 Shortcuts=0
  if exist "%LOCALAPPDATA%\Programs\Python\Python310\python.exe" set "PY=%LOCALAPPDATA%\Programs\Python\Python310\python.exe"
)
if not defined PY (
  echo [ERROR] Python 3.10 installation failed.
  goto :fail
)
echo       using %PY%

rem ---------------------------------------------------------------- 2. VC++ runtime
echo.
echo [2/4] Microsoft Visual C++ 2015-2022 runtime
if exist "%SystemRoot%\System32\msvcp140_1.dll" (
  echo       already present
) else (
  if exist "%RT%\vc_redist.x64.exe" (
    echo       missing - running vc_redist.x64.exe ^(accept the UAC prompt^) ...
    "%RT%\vc_redist.x64.exe" /install /quiet /norestart
  ) else (
    echo       [WARNING] missing and %RT%\vc_redist.x64.exe not found
  )
)

rem ---------------------------------------------------------------- 3. venv + wheels
echo.
echo [3/4] virtual environment %VENV% + packages ^(offline, from %WHL%^)
if /i "%~1"=="/clean" if exist "%VENV%" (
  echo       /clean: removing existing .venv ...
  rmdir /s /q "%VENV%"
)
if not exist "%VPY%" (
  "%PY%" -m venv "%VENV%"
  if errorlevel 1 goto :fail
)
"%VPY%" -m pip install --no-index --find-links "%WHL%" --upgrade pip wheel --quiet
if errorlevel 1 goto :fail
"%VPY%" -m pip install --no-index --find-links "%WHL%" --no-deps -r "%REQ%"
if errorlevel 1 goto :fail

rem ---------------------------------------------------------------- 4. checks
:checks
echo.
echo [4/4] pip check + smoke test
if not exist "%VPY%" (
  echo [ERROR] %VPY% not found - run install_env.bat without /test first.
  goto :fail
)
"%VPY%" "%SRC%\tools\pip_check.py"
if errorlevel 1 goto :fail
"%VPY%" "%SRC%\tools\smoke_test.py"
if errorlevel 1 goto :fail

echo.
echo DONE. Activate with:   %VENV%\Scripts\activate.bat     ^(cmd^)
echo                    or:  %VENV%\Scripts\Activate.ps1     ^(PowerShell^)
echo Start GammaRay Studio:  run_gamma.bat
endlocal
exit /b 0

:fail
echo.
echo *** INSTALL FAILED - see messages above ***
endlocal
exit /b 1
