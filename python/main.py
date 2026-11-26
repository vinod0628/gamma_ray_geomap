"""GammaRay Studio — gamma-ray spectrometric data processing and geological map refinement.

    .venv\\Scripts\\python.exe python\\main.py [project folder | project.grs.json]
    GammaRayStudio.exe [project folder | project.grs.json]

Options:
    --version            print the version and exit
    --selftest REPORT    headless check: synthetic survey -> statistics, outliers, ratios, enhancement, gridding,
                         DEM derivatives, ternary map, contours, ML geological map, validation; writes REPORT
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
# fully offline: coordinate systems come from the local EPSG database shipped with rasterio / pyproj
from utils import geo_env  # noqa: E402

GEO_ENV_NOTES = geo_env.isolate()


def log_dir() -> str:
    d = os.path.join(os.environ.get("LOCALAPPDATA", os.path.expanduser("~")), "GammaRay Studio")
    os.makedirs(d, exist_ok=True)
    return d


def _setup_streams_and_crash_log():
    """A windowed (PyInstaller) app has no stdout/stderr: route them to a log file and record crashes there."""
    import faulthandler
    import traceback
    log = open(os.path.join(log_dir(), "gammaray_studio.log"), "a", encoding="utf-8", buffering=1)
    if sys.stdout is None:
        sys.stdout = log
    if sys.stderr is None:
        sys.stderr = log
    try:
        faulthandler.enable(log)
    except Exception:  # noqa: BLE001
        pass

    def hook(etype, value, tb):
        text = "".join(traceback.format_exception(etype, value, tb))
        log.write("\n=== unhandled exception\n" + text)
        try:
            from PyQt5.QtWidgets import QApplication, QMessageBox
            if QApplication.instance() is not None:
                QMessageBox.critical(None, "GammaRay Studio — unexpected error",
                                     f"{value}\n\nDetails were written to\n{log.name}")
        except Exception:  # noqa: BLE001
            pass
    sys.excepthook = hook


def resource_path(*parts) -> str:
    base = getattr(sys, "_MEIPASS", HERE)
    return os.path.join(base, *parts)


def _set_windows_app_id():
    if sys.platform == "win32":
        try:
            import ctypes
            from version import APP_ID
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_ID)
        except Exception:  # noqa: BLE001
            pass


def selftest(win, app, report_path: str) -> int:
    """End-to-end check on a synthetic survey inside a temporary project (nothing else is touched)."""
    import shutil
    import tempfile
    import time
    import traceback
    import numpy as np
    from version import APP_NAME, VERSION
    lines, code, t0 = [f"{APP_NAME} {VERSION}  frozen={getattr(sys, 'frozen', False)}"], 1, time.time()
    tmp = tempfile.mkdtemp(prefix="grs_selftest_")
    try:
        import geopandas as gpd
        from shapely.geometry import box
        from core import project
        from core.layers import SurveyLayer
        from gamma import enhance, formula, gridding, maps, stats, survey, terrain, validation
        from gamma.mapping import pipeline
        project.create_project(win.store, tmp)
        win._update_project_state()
        df = survey.make_demo_survey(n_lines=24, n_per_line=160, spacing=100, step=25)
        gdf = survey.to_geodataframe(df, crs="EPSG:32650")
        lyr = SurveyLayer("synthetic", gdf)
        win.store.add(lyr)
        lines.append(f"survey: {len(gdf)} points, {gdf['line'].nunique()} lines, spacing {survey.estimate_spacing(df)}")
        d = lyr.frame()
        stats.summary_table(d, ["K", "Th", "U"])
        m, info = stats.detect(d, "U", "hampel", 3.0, window=5)
        d = stats.treat(d, "U", m, "interp")
        d["U_Th"] = formula.evaluate("U/Th", d, 0.5)
        d["K_eq"] = np.asarray(enhance.apply(d["K"].to_numpy(), "equalize"))
        lyr.update_columns(d)
        lines.append(f"stats / outliers ({int(m.sum())} spikes) / formula / enhancement: ok")
        g = gridding.grid_for_points(d.x, d.y, 50.0, crs="EPSG:32650")
        feats = {}
        for c in ("K", "Th", "U", "z"):
            feats[c] = gridding.interpolate(d.x, d.y, d[c], g, "mincurv", blank=150)
            win.add_result_raster(f"grid_{c}", feats[c], g, folder=os.path.join(tmp, "data"),
                                  cmap="terrain" if c == "z" else "turbo")
        der = terrain.derivatives(np.ma.filled(feats["z"], np.nan), 50.0, ["slope", "twi", "tpi"])
        feats.update(der)
        lines.append(f"gridding (minimum curvature {g.shape}) + DEM derivatives: ok")
        rgb = maps.ternary(feats["K"], feats["Th"], feats["U"])
        win.add_rgb("ternary", rgb, g, ["K", "Th", "U"], folder=os.path.join(tmp, "data"))
        cl = maps.contour_lines(feats["K"], g, maps.contour_levels(feats["K"], n=8))
        win.add_result_vector("K_contours", cl, folder=os.path.join(tmp, "data"))
        lines.append(f"ternary map + {len(cl)} contour lines: ok")
        x0, y0, x1, y1 = g.bounds
        geo = gpd.GeoDataFrame(dict(unit=["A", "B", "C"]), geometry=[
            box(x0, y0, 1300, y1), box(1300, y0, 2600, y1), box(2600, y0, x1, y1)], crs="EPSG:32650")
        prm = pipeline.Params(unit_field="unit", n_estimators=60, map_scale=25000, cv_folds=3)
        res = pipeline.run({k: v for k, v in feats.items() if k != "z"}, g, geo, prm)
        win.add_result_vector("geomap", res.polygons, folder=os.path.join(tmp, "results"))
        s = res.summary
        lines.append(f"ML geological map: {len(res.polygons)} polygons, spatial CV OA "
                     f"{s['cv_spatial_overall_accuracy']:.3f}, random CV OA {s['cv_random_overall_accuracy']:.3f}")
        pts = gpd.GeoDataFrame(dict(lith=["A", "B", "C"]), geometry=gpd.points_from_xy(
            [600, 2000, 3500], [y0 + 500] * 3), crs="EPSG:32650")
        pv = validation.point_validation(pts, "lith", {"result": (res.polygons, "unit"), "legacy": (geo, "unit")})
        lines.append(f"validation: OA result {pv['result']['summary']['overall_accuracy']:.2f}, "
                     f"legacy {pv['legacy']['summary']['overall_accuracy']:.2f}")
        win.canvas.redraw()
        win.canvas.draw()
        app.processEvents()
        project.save_project(win.store)
        errs = project.open_project(win.store, tmp)
        assert not errs, errs
        lines.append(f"save / reopen project: ok ({len(win.store.layers)} layers)")
        from gui.dialogs.report_dialog import ReportDialog
        ReportDialog("selftest", s, res.tables, {}, None, "", win).close()
        import pyproj
        from rasterio.crs import CRS
        assert CRS.from_epsg(32650).to_epsg() == 32650 and pyproj.CRS.from_epsg(32650).name
        lines.append("PROJ database: ok")
        code = 0
    except Exception:  # noqa: BLE001
        lines.append("ERROR\n" + traceback.format_exc())
    finally:
        win.store.clear()
        shutil.rmtree(tmp, ignore_errors=True)
    lines.append(f"elapsed: {time.time() - t0:.1f}s")
    lines.append("SELFTEST " + ("OK" if code == 0 else "FAILED"))
    with open(report_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    return code


def main(argv=None):
    argv = list(sys.argv if argv is None else argv)
    _setup_streams_and_crash_log()
    from version import APP_NAME, VERSION
    if "--version" in argv:
        print(f"{APP_NAME} {VERSION}")
        return 0
    report = None
    if "--selftest" in argv:
        i = argv.index("--selftest")
        report = argv[i + 1] if i + 1 < len(argv) else os.path.join(os.getcwd(), "grs_selftest.txt")
        del argv[i:i + 2]
        try:
            return _gui_main(argv, report)
        except BaseException:  # noqa: BLE001
            import traceback
            with open(report, "w", encoding="utf-8") as fh:
                fh.write(f"{APP_NAME} {VERSION}\nSTART-UP ERROR\n" + traceback.format_exc() + "SELFTEST FAILED\n")
            return 1
    return _gui_main(argv, None)


def _gui_main(argv, report):
    from version import APP_NAME, VERSION
    import warnings
    warnings.filterwarnings("ignore", category=FutureWarning)
    _set_windows_app_id()
    from PyQt5.QtCore import Qt
    from PyQt5.QtGui import QIcon
    from PyQt5.QtWidgets import QApplication
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    app = QApplication(argv)
    app.setApplicationName(APP_NAME)
    app.setApplicationVersion(VERSION)
    app.setWindowIcon(QIcon(resource_path("gui", "resources", "app.ico")))
    import matplotlib
    matplotlib.use("Qt5Agg")
    import i18n
    from gui import app_settings, theme
    i18n.set_language(app_settings.language())
    app._qt_translators = i18n.install_qt_translators(app)
    theme.apply(app, app_settings.theme_mode())
    from gui.main_window import MainWindow
    win = MainWindow()
    win.showMaximized()
    import logging
    for note in GEO_ENV_NOTES:
        logging.getLogger("gamma").info(note)
    problem = geo_env.crs_database_problem()
    if problem:
        logging.getLogger("gamma").error(problem)
    if report:
        return selftest(win, app, report)
    args = argv[1:]
    if args and os.path.exists(args[0]):
        win.open_project(args[0])
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
