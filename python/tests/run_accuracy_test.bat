@echo off
rem Accuracy self-test (no GUI) on the three demo projects: original map -> refined map -> refined with the ground
rem survey, scored against the TRUE map and the field check points, plus the no-harm test (true map as original).
rem About 10-20 minutes on 2 CPUs. One project only: run_accuracy_test.bat --area donegal   (ironton / donegal / mtpainter)
rem Results: printed and written to python\tests\results\accuracy_<date>.txt
cd /d "%~dp0..\.."
".venv\Scripts\python.exe" python\tests\accuracy_selftest.py %*
pause
