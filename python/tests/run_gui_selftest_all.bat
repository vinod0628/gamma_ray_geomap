@echo off
rem Visible GUI self-test on all three demo projects, one after the other (each closes itself at the end).
rem Results: python\tests\results\gui_selftest_report.txt. Takes 1.5-2 hours; faster: add --speed 0.5
cd /d "%~dp0..\.."
for %%A in (ironton donegal mtpainter) do (
  echo === GUI self-test: %%A
  ".venv\Scripts\python.exe" python\tests\gui_selftest.py --area %%A --close --report python\tests\results\gui_selftest_report.txt %*
)
echo.
echo Done. Results in python\tests\results\gui_selftest_report.txt
type python\tests\results\gui_selftest_report.txt
pause
