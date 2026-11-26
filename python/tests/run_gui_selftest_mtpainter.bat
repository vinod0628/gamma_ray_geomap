@echo off
rem Visible GUI self-test on the Mt Painter demo project. Do not touch the mouse or keyboard while it runs.
rem The application stays open at the end. Faster: add --speed 0.5
cd /d "%~dp0..\.."
".venv\Scripts\python.exe" python\tests\gui_selftest.py --area mtpainter --report python\tests\results\gui_selftest_report.txt %*
