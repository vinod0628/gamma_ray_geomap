# Self-tests of GammaRay Studio

Double-click a `.bat` file in this folder (or run it from a command prompt). All tests use the demo projects in
`demo_data/<area>/project/` (copied to a temporary folder, the demo data are never changed) and run on 2 CPUs at
below-normal priority, so the PC stays usable (≤ 75 % CPU on a 4-core PC).

| Script | What it does | Time |
|---|---|---|
| `run_gui_selftest_ironton.bat` | **visible** GUI test on the Ironton project: the mouse moves by itself, every input is framed in red and explained on the right — open project, show / hide layers, DEM derivatives, kriging, log-ratios, local contrast enhancement, ML map with the recommended settings (original map + ground survey as evidence, correlation test of the grids, contact smoothing), result layers, refined faults and faults as contacts, Identify tool (feature flash), Smooth geological contacts, validation against the check points and the true map. The application stays open at the end. | 30–40 min |
| `run_gui_selftest_donegal.bat` | the same on the Donegal project | 30–40 min |
| `run_gui_selftest_mtpainter.bat` | the same on the Mt Painter project | 20–30 min |
| `run_gui_selftest_all.bat` | the three GUI tests one after the other (each closes itself); results in `results/gui_selftest_report.txt` | 1.5–2 h |
| `run_accuracy_test.bat` | **no GUI**: accuracy of the refinement on all three projects — original map, refined map, refined with the ground survey, check points, no-harm test (true map as original); results in `results/accuracy_<date>.txt`. `--area donegal` for one project, `--quick` without the no-harm test | 10–20 min |
| `run_gui_selftest.bat` | GUI test with your own options (`--area`, `--speed`, `--close`) | |

Options of the GUI test: `--speed 0.5` (twice as fast) or `2` (twice as slow), `--close` (close at the end),
`--report file.txt` (append the results). Do not touch the mouse or keyboard while a GUI test runs.

Expected results (docs/basis/10 §4, overall accuracy against the true map):

| Project | Original map | Refined | Refined + ground survey | No-harm |
|---|---|---|---|---|
| Ironton | 0.651 | 0.695 | 0.710 | ≥ 0.995 |
| Donegal | 0.702 | 0.746 | 0.758 | ≥ 0.995 |
| Mt Painter | 0.681 | 0.752 | 0.775 | ≥ 0.995 |

The GUI test grids the survey itself (kriging in the dialog), so its numbers differ slightly from the accuracy test.

Developer unit tests (pytest): `.venv\Scripts\python.exe -m pytest python\tests`.
