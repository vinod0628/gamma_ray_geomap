@echo off
rem Visible GUI self-test on the Ironton demo project (recommended settings, ground survey, evidence correlation,
rem contact smoothing, validation). Do not touch the mouse or keyboard while it runs (about 30-40 minutes).
rem The application stays open at the end. Faster: add --speed 0.5
cd /d "%~dp0..\.."
".venv\Scripts\python.exe" python\tests\gui_selftest.py --area ironton --report python\tests\results\gui_selftest_report.txt %*
