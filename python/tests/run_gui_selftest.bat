@echo off
rem GUI self-test: drives GammaRay Studio slowly on a demo project (original map with all four errors) using the
rem recommended parameters. Do not touch the mouse or keyboard while it runs.
rem Options: --area ironton / donegal / mtpainter   --speed 0.5 (faster) or 2 (slower)
cd /d "%~dp0..\.."
".venv\Scripts\python.exe" python\tests\gui_selftest.py %*
