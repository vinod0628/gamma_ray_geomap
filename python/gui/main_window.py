"""Main application window of GammaRay Studio.

Tool dialogs receive this window (``win``) and use its small API:

* ``win.store`` / ``win.canvas``                    layer store and map canvas
* ``win.run_task(fn, on_done, title, *args, **kw)`` run ``fn(..., progress=cb)`` in a worker thread
* ``win.new_run(label)``                           results/<label>_<time>/ folder -> (run_id, folder or None)
* ``win.add_result_raster / add_result_vector / add_rgb``  add a result layer (written to ``folder``)
* ``win.survey_updated(layer, message)``           after a survey table was changed in place
* ``win.show_report(title, summary, tables, …)``   non-modal report window (tables / figures, saved to a folder)
* ``win.current_survey(title)``                    the active survey layer (or the first one; message if none)
"""
from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from PyQt5.QtCore import QObject, QSettings, Qt, pyqtSignal
from PyQt5.QtGui import QIcon, QPixmap
from PyQt5.QtWidgets import (QAction, QActionGroup, QApplication, QDockWidget, QFileDialog, QLabel, QMainWindow,
                             QMessageBox, QPlainTextEdit, QProgressBar, QTabWidget, QToolBar)

from core import project
from core.layers import LayerStore, RasterLayer, RGBLayer, SurveyLayer, VectorLayer
from core.worker import Task
from gui import app_settings, theme
from gui.map_canvas import MapPanel
from gui.toc import TocPanel
from gui.widgets import available_geometry, center_on, fit_to_screen
from i18n import N_, tr
from version import APP_NAME, VERSION

# project root: the repository (source run) or the folder that contains the executable (PyInstaller build)
ROOT = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parents[2]
DEMO_AREAS = {
    N_("Ironton, Missouri — USGS airborne survey"): "usgs_ironton_missouri",
    N_("Donegal, Ireland (GSI Tellus airborne survey)"): "ireland_donegal",
    N_("Mt Painter, Curnamona, South Australia (synthetic lines)"): "curnamona_mt_painter",
}
MANUAL = ROOT / "docs" / "manual.pdf"
log = logging.getLogger("gamma")
SETTINGS_ORG = "GammaRay"


class _LogEmitter(QObject):
    message = pyqtSignal(str, int)


class QtLogHandler(logging.Handler):
    def __init__(self):
        super().__init__()
        self.emitter = _LogEmitter()

    def emit(self, record):
        self.emitter.message.emit(self.format(record), record.levelno)


# The demo project of every area is a test case: its ORIGINAL (preliminary) geological map contains all four error
# types at once (demo_data/_scripts/make_cases.py); the published map is the TRUE map, hidden in the project together
# with the true faults, the field check points and the answer keys.
DEMO_ERRORS = (N_("1 contacts hidden by Q3–Q4 sediments"), N_("2 lithology recorded incorrectly"),
               N_("3 boundaries recorded incorrectly"), N_("4 missing faults"))


def demo_project_file(area: str, case: str = "") -> Path:
    return ROOT / "demo_data" / area / "project" / (f"{area}__{case}.grs.json" if case else f"{area}.grs.json")


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"{APP_NAME} {VERSION}")
        self.setWindowIcon(QIcon(str(Path(__file__).resolve().parent / "resources" / "app.ico")))
        self.store = LayerStore()
        self._dialogs = []
        self._tasks = []
        self.map_panel = MapPanel(self.store, self)
        self.canvas = self.map_panel.canvas
        self.setCentralWidget(self.map_panel)
        self.identify_dlg = None
        self.measure_dlg = None
        self._identify_placed = False
        self._build_docks()
        self._build_actions()
        self._build_menus()
        self._build_toolbar()
        self._build_statusbar()
        self._setup_logging()
        self.store.changed.connect(self._update_title)
        self.store.layer_changed.connect(lambda _l: self._update_title())
        self.canvas.identify_requested.connect(self.identify)
        self.canvas.mode_changed.connect(self._mode_changed)
        fit_to_screen(self, 1500, 920)
        center_on(self)
        s = app_settings.settings()
        if s.value("geometry"):
            self.restoreGeometry(s.value("geometry"))
            self._keep_on_screen()
        if s.value("state"):
            self.restoreState(s.value("state"))
        self._update_project_state()
        log.info(tr("Ready. Create a project (Project ▸ New project…), open one, or start from a demo "
                    "(Project ▸ Open demo project)."))

    # ================================================================== UI construction
    def _build_docks(self):
        self.toc = TocPanel(self.store)
        d = QDockWidget(tr("Layers"), self)
        d.setObjectName("dock_layers")
        d.setWidget(self.toc)
        d.setFeatures(QDockWidget.DockWidgetMovable | QDockWidget.DockWidgetFloatable)
        self.addDockWidget(Qt.LeftDockWidgetArea, d)
        self.dock_layers = d
        t = self.toc.tree
        t.zoom_to_layer.connect(self.canvas.zoom_to_layer)
        t.properties_requested.connect(self.layer_properties)
        t.attributes_requested.connect(self.attribute_table)
        t.save_requested.connect(self.save_layer)
        t.export_legend_requested.connect(self.export_legend)
        t.profile_requested.connect(lambda l: self.profile_viewer(l))
        t.export_csv_requested.connect(self.export_survey_csv)

        self.bottom = QTabWidget()
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(5000)
        self.bottom.addTab(self.log_view, theme.icon("mdi6.console-line"), tr("Log"))
        b = QDockWidget(tr("Output"), self)
        b.setObjectName("dock_output")
        b.setWidget(self.bottom)
        b.setFeatures(QDockWidget.DockWidgetMovable | QDockWidget.DockWidgetFloatable | QDockWidget.DockWidgetClosable)
        self.addDockWidget(Qt.BottomDockWidgetArea, b)
        self.resizeDocks([d], [330], Qt.Horizontal)
        self.resizeDocks([b], [150], Qt.Vertical)
        self.dock_output = b

    def _act(self, text, slot, icon=None, shortcut=None, tip=None, checkable=False):
        a = QAction(theme.icon(icon) if icon else theme.icon("mdi6.circle-small"), text, self)
        if shortcut:
            a.setShortcut(shortcut)
        a.setToolTip(tip or text)
        a.setStatusTip(tip or text)
        a.setCheckable(checkable)
        if slot:
            a.triggered.connect(slot)
        return a

    def _build_actions(self):
        A = self._act
        # project
        self.a_new = A(tr("New project…"), self.new_project, "mdi6.folder-plus-outline", "Ctrl+N",
                       tr("Create a project in a folder"))
        self.a_open = A(tr("Open project…"), lambda: self.open_project(), "mdi6.folder-open-outline", "Ctrl+O",
                        tr("Open a project folder"))
        self.a_save = A(tr("Save project"), self.save_project, "mdi6.content-save-outline", "Ctrl+S",
                        tr("Save the project (in-memory layers are written to the project data folder)"))
        self.a_save_as = A(tr("Save project as…"), self.save_project_as, "mdi6.content-save-edit-outline")
        self.a_proj_props = A(tr("Project properties…"), self.project_properties, "mdi6.folder-cog-outline",
                              "Ctrl+Shift+P", tr("Coordinate system, raster cell size and extent"))
        self.a_export_map = A(tr("Export map image…"), self.export_map, "mdi6.image-outline")
        self.a_quit = A(tr("Exit"), self.close, "mdi6.exit-to-app", "Ctrl+Q")
        # data
        self.a_import = A(tr("Import gamma-ray survey (CSV / SHP)…"), self.import_survey, "mdi6.radioactive",
                          "Ctrl+I", tr("Import survey points: number, x, y, z, TC, U, Th, K, line"))
        self.a_add_r = A(tr("Add raster (GeoTIFF, DEM …)…"), self.add_raster, "mdi6.grid-large", "Ctrl+R")
        self.a_add_v = A(tr("Add vector (SHP, GPKG …)…"), self.add_vector, "mdi6.vector-polygon", "Ctrl+Shift+V")
        self.a_export_csv = A(tr("Export survey to CSV…"), lambda: self.export_survey_csv(None),
                              "mdi6.file-delimited-outline")
        # view
        self.a_full = A(tr("Zoom to full extent"), lambda: self.canvas.zoom_full(), "mdi6.fit-to-screen-outline", "Home")
        self.a_zin_step = A(tr("Zoom in"), lambda: self.canvas.zoom(1.5), "mdi6.magnify-plus-outline", "Ctrl++")
        self.a_zout_step = A(tr("Zoom out"), lambda: self.canvas.zoom(1 / 1.5), "mdi6.magnify-minus-outline", "Ctrl+-")
        self.mode_group = QActionGroup(self)
        self.a_pan = A(tr("Pan"), lambda: self.canvas.set_mode("pan"), "mdi6.hand-back-right-outline", "P", checkable=True)
        self.a_measure = A(tr("Measure distance / area"), lambda: self.canvas.set_mode("measure"), "mdi6.ruler", "M",
                           checkable=True)
        self.a_zbox = A(tr("Zoom to rectangle"), lambda: self.canvas.set_mode("zoom_in"), "mdi6.selection-search",
                        "Z", checkable=True)
        self.a_ident = A(tr("Identify"), lambda: self.canvas.set_mode("identify"), "mdi6.information-outline", "I",
                         tr("Click the map to read values of all layers"), checkable=True)
        for a in (self.a_pan, self.a_measure, self.a_zbox, self.a_ident):
            self.mode_group.addAction(a)
        self.a_pan.setChecked(True)
        self.a_legend = A(tr("Show legend"), self._toggle_legend, "mdi6.format-list-bulleted-type", checkable=True)
        self.a_legend.setChecked(True)
        # data view
        self.a_profile = A(tr("Profile viewer (per line)…"), lambda: self.profile_viewer(), "mdi6.chart-line",
                           "Ctrl+L", tr("2-D graphs of the channels along each survey / prospect line"))
        self.a_stats = A(tr("Statistics…"), self.statistics, "mdi6.chart-box-outline", tip=tr(
            "Summary statistics, histograms, Q-Q plots, per line / per geological unit"))
        self.a_outliers = A(tr("Outlier treatment…"), self.outliers, "mdi6.filter-remove-outline", tip=tr(
            "Detect outliers (IQR, MAD, σ, percentile, Hampel along lines) and remove or replace them"))
        # process
        self.a_smooth = A(tr("Smooth geological contacts…"),
                          lambda: self.open_tool("smooth_dialog", "SmoothContactsDialog"), "mdi6.vector-curve",
                          tip=tr("Smooth the contacts of a polygon map with a chosen smoothing length"))
        self.a_formula = A(tr("Ratio / formula calculator…"), lambda: self.open_tool("process_dialogs", "FormulaDialog"),
                           "mdi6.calculator-variant-outline", tip=tr("U/Th, U/K, (Th+U)/K, F-parameter, any formula"))
        self.a_enhance = A(tr("Contrast enhancement…"), lambda: self.open_tool("process_dialogs", "EnhanceDialog"),
                           "mdi6.tune-variant", tip=tr("Transfer functions, normal score, sigmoid, local and "
                                                       "Th-normalised contrast"))
        self.a_terrain = A(tr("DEM derivatives / sample to points…"),
                           lambda: self.open_tool("terrain_dialogs", "TerrainDialog"), "mdi6.terrain",
                           tip=tr("Slope, curvature, TPI, TWI, valley index; sample rasters at survey points"))
        self.a_demcorr = A(tr("DEM / terrain correction…"), lambda: self.open_tool("terrain_dialogs", "DemCorrectionDialog"),
                           "mdi6.image-filter-hdr", tip=tr("Terrain-geometry correction, terrain regression, "
                                                            "U excess and mobile-U flags"))
        self.a_grid = A(tr("Gridding…"), lambda: self.open_tool("grid_dialog", "GridDialog"), "mdi6.grid",
                        "Ctrl+G", tr("Interpolate survey channels to rasters (kriging, IDW, minimum curvature, …)"))
        self.a_contour = A(tr("Contour map…"), lambda: self.open_tool("process_dialogs", "ContourDialog"),
                           "mdi6.chart-bell-curve", tip=tr("Contour lines / filled contours from a raster"))
        self.a_ternary = A(tr("Ternary (RGB) map…"), lambda: self.open_tool("process_dialogs", "TernaryDialog"),
                           "mdi6.palette", tip=tr("RGB composite, e.g. R = K, G = eTh, B = eU"))
        # analysis
        self.a_corr = A(tr("Correlation and scatter plots…"), lambda: self.open_tool("analysis_dialogs", "CorrelationDialog"),
                        "mdi6.chart-scatter-plot")
        self.a_pca = A(tr("Principal component analysis…"), lambda: self.open_tool("analysis_dialogs", "PCADialog"),
                       "mdi6.axis-arrow")
        self.a_cluster = A(tr("Unsupervised classification (k-means / GMM)…"),
                           lambda: self.open_tool("analysis_dialogs", "ClusterDialog"), "mdi6.scatter-plot-outline")
        self.a_signature = A(tr("Radiometric signatures of geological units…"),
                             lambda: self.open_tool("analysis_dialogs", "UnitSignatureDialog"), "mdi6.chart-box-plus-outline")
        self.a_lineament = A(tr("Lineament / fault detection…"),
                             lambda: self.open_tool("structure_dialogs", "LineamentDialog"), "mdi6.vector-line",
                             tip=tr("Candidate (unmapped) faults from straight edges and straight contacts"))
        self.a_alteration = A(tr("Hydrothermal alteration mapping…"),
                              lambda: self.open_tool("structure_dialogs", "AlterationDialog"), "mdi6.fire",
                              tip=tr("Lithology-normalised K / U enrichment (Kd, Ud, F, robust z per unit)"))
        self.a_evidence = A(tr("Evidence layers — generate and test…"),
                            lambda: self.open_tool("evidence_dialog", "EvidenceDialog"), "mdi6.layers-search-outline",
                            tip=tr("Generate gamma-ray ratios / indices and keep only the layers that are reliable "
                                   "evidence of the geological map"))
        self.a_geomap = A(tr("ML geological map generation…"), lambda: self.open_tool("geomap_dialog", "GeoMapDialog"),
                          "mdi6.layers-triple-outline", "Ctrl+M",
                          tr("Refine the geological map with machine learning (result: polygon Shapefile)"))
        # validation
        self.a_validate = A(tr("Validate a geological map…"), lambda: self.open_tool("validation_dialog", "ValidationDialog"),
                            "mdi6.check-decagram-outline",
                            tr("Accuracy against field points and comparison with a reference map"))
        self.a_design = A(tr("Field validation sampling design…"),
                          lambda: self.open_tool("validation_tools", "SamplingDesignDialog"), "mdi6.map-marker-multiple",
                          tip=tr("Stratified random check points for the field validation of a map"))
        self.a_selftest = A(tr("Method self-test (simulated legacy map)…"),
                            lambda: self.open_tool("validation_tools", "SelfTestDialog"), "mdi6.flask-outline",
                            tip=tr("How much the refinement can be trusted in this area"))
        # automation
        self.a_auto = A(tr("Automated workflow (wizard)…"), lambda: self.open_tool("auto_wizard", "AutoWizard"),
                        "mdi6.auto-fix", "Ctrl+Shift+A",
                        tr("Input → QC → ratios → DEM → gridding → geological map → validation, with suggested values"))
        # help / settings
        self.a_docs = A(tr("User manual (PDF)"), self.open_manual, "mdi6.book-open-variant", "F1",
                        tr("Open the user manual (docs/manual.pdf): operation, methodology and references"))
        self.a_about = A(tr("About"), self.about, "mdi6.information-variant")
        self.a_settings = A(tr("General settings…"), self.general_settings, "mdi6.cog-outline", "Ctrl+,")

    def _build_menus(self):
        mb = self.menuBar()
        m = mb.addMenu(tr("&Project"))
        m.addActions([self.a_new, self.a_open])
        self.recent_menu = m.addMenu(theme.icon("mdi6.history"), tr("Recent projects"))
        self.recent_menu.aboutToShow.connect(self._fill_recent_menu)
        self._fill_recent_menu()
        demo = m.addMenu(theme.icon("mdi6.earth"), tr("Open demo project"))
        for name, area in DEMO_AREAS.items():
            act = demo.addAction(theme.icon("mdi6.map-outline"), tr(name),
                                 lambda _c=False, n=name, a=area: self.open_demo(n, a))
            act.setToolTip(tr("Test case — the original map contains: ") + "; ".join(tr(e) for e in DEMO_ERRORS))
        demo.setToolTipsVisible(True)
        m.addActions([self.a_save, self.a_save_as])
        m.addSeparator()
        m.addAction(self.a_proj_props)
        m.addSeparator()
        m.addAction(self.a_export_map)
        m.addSeparator()
        m.addAction(self.a_quit)

        m = mb.addMenu(tr("&View"))
        m.addActions([self.a_full, self.a_zin_step, self.a_zout_step])
        m.addSeparator()
        m.addActions([self.a_pan, self.a_measure, self.a_zbox, self.a_ident])
        m.addSeparator()
        m.addAction(self.a_legend)
        m.addAction(self.dock_layers.toggleViewAction())
        m.addAction(self.dock_output.toggleViewAction())

        m = mb.addMenu(tr("&Data"))
        m.addAction(self.a_import)
        m.addActions([self.a_add_r, self.a_add_v])
        m.addSeparator()
        m.addAction(self.a_export_csv)

        m = mb.addMenu(tr("Data &View"))
        m.addActions([self.a_profile, self.a_stats, self.a_outliers])

        m = mb.addMenu(tr("P&rocess"))
        m.addActions([self.a_formula, self.a_enhance])
        m.addSeparator()
        m.addActions([self.a_terrain, self.a_demcorr])
        m.addSeparator()
        m.addActions([self.a_grid, self.a_contour, self.a_ternary])
        m.addSeparator()
        m.addAction(self.a_smooth)

        m = mb.addMenu(tr("&Analysis"))
        m.addActions([self.a_corr, self.a_pca, self.a_cluster, self.a_signature])
        m.addSeparator()
        m.addActions([self.a_lineament, self.a_alteration])
        m.addSeparator()
        m.addAction(self.a_evidence)
        m.addAction(self.a_geomap)

        m = mb.addMenu(tr("Va&lidation"))
        m.addAction(self.a_validate)
        m.addAction(self.a_design)
        m.addAction(self.a_selftest)
        m = mb.addMenu(tr("A&utomation"))
        m.addAction(self.a_auto)
        m = mb.addMenu(tr("&Settings"))
        m.addAction(self.a_settings)
        m = mb.addMenu(tr("&Help"))
        m.addActions([self.a_docs, self.a_about])

    def _build_toolbar(self):
        tb = QToolBar(tr("Main toolbar"), self)
        tb.setObjectName("tb_main")
        tb.setMovable(False)
        tb.setToolButtonStyle(Qt.ToolButtonIconOnly)
        tb.addActions([self.a_open, self.a_save])
        tb.addSeparator()
        tb.addActions([self.a_import, self.a_add_r, self.a_add_v])
        tb.addSeparator()
        tb.addActions([self.a_pan, self.a_measure, self.a_zbox, self.a_zin_step, self.a_zout_step, self.a_full,
                       self.a_ident])
        tb.addSeparator()
        tb.addActions([self.a_profile, self.a_stats, self.a_formula, self.a_grid, self.a_ternary, self.a_geomap,
                       self.a_validate])
        tb.addSeparator()
        tb.addAction(self.a_auto)
        self.addToolBar(Qt.TopToolBarArea, tb)
        tb.actionTriggered.connect(self._on_command)
        self.menuBar().triggered.connect(self._on_command)

    def _build_statusbar(self):
        sb = self.statusBar()
        sb.setFixedHeight(24)
        self.msg_label = QLabel("")
        self.progress = QProgressBar()
        self.progress.setFixedWidth(180)
        self.progress.setVisible(False)
        sb.addWidget(self.msg_label, 1)
        sb.addPermanentWidget(self.progress)

    def _setup_logging(self):
        h = QtLogHandler()
        h.setFormatter(logging.Formatter("%(asctime)s  %(levelname)-7s %(message)s", "%H:%M:%S"))
        h.emitter.message.connect(self._append_log)
        log.addHandler(h)
        log.setLevel(logging.INFO)
        self._log_handler = h

    def _append_log(self, text, level):
        safe = text.replace("&", "&amp;").replace("<", "&lt;")
        if level >= logging.WARNING:
            col = theme.BAD if level >= logging.ERROR else theme.WARN
            self.log_view.appendHtml(f"<span style='color:{col}; white-space:pre'>{safe}</span>")
        else:
            self.log_view.appendHtml(f"<span style='white-space:pre'>{safe}</span>")

    # ================================================================== helpers (API for tool dialogs)
    def keep_dialog(self, dlg):
        self._dialogs = [d for d in self._dialogs if d.isVisible()] + [dlg]

    def project_folder(self) -> Optional[str]:
        return project.project_dir(self.store)

    def _update_title(self):
        folder = project.project_dir(self.store)
        title = f"{APP_NAME} {VERSION}" + (f" — {os.path.basename(folder)}  ({folder})[*]" if folder else "")
        self.setWindowTitle(title)
        self.setWindowModified(bool(folder) and self.store.dirty)

    def _toggle_legend(self, on):
        self.canvas.show_legend = on
        self.canvas.update_legend()

    def busy(self, on: bool, msg: str = ""):
        if on:
            QApplication.setOverrideCursor(Qt.WaitCursor)
            self.msg_label.setText(msg)
        else:
            QApplication.restoreOverrideCursor()
            self.msg_label.setText("")
        QApplication.processEvents()

    def error(self, title, exc, tb=None):
        log.error("%s: %s", title, exc)
        if tb:
            log.debug(tb)
        QMessageBox.critical(self, title, str(exc))

    def run_task(self, fn, on_done, title: str, *args, **kw):
        """Run ``fn(*args, progress=..., **kw)`` in a worker thread with a status-bar progress bar."""
        task = Task(fn, *args, parent=self, **kw)
        self.progress.setVisible(True)
        self.progress.setValue(0)
        self.msg_label.setText(title)

        def progressed(p, m):
            self.progress.setValue(p)
            if m:
                self.msg_label.setText(f"{title}: {m}")

        def finished():
            self.progress.setVisible(False)
            self.msg_label.setText("")
            if task in self._tasks:
                self._tasks.remove(task)

        def ok(res):
            finished()
            try:
                on_done(res)
            except Exception as exc:  # noqa: BLE001
                import traceback
                self.error(title, exc, traceback.format_exc())

        def fail(msg, tb):
            finished()
            log.error(tb)
            self.error(title, msg)

        task.progressed.connect(progressed)
        task.succeeded.connect(ok)
        task.failed.connect(fail)
        self._tasks.append(task)
        task.start()
        return task

    def wait_tasks(self, timeout_ms: int = 600000):
        """Block until worker threads are finished (self-test / scripts)."""
        for t in list(self._tasks):
            t.wait(timeout_ms)
        QApplication.processEvents()

    def new_run(self, label: str):
        """results/<label>_<MMDD_HHMMSS>/ in the project -> (run_id, folder); (label, None) without a project."""
        if not self.store.project_path:
            return label, None
        return project.new_run(self.store, label)

    def _first_layer(self, before_count: int):
        if before_count == 0 and self.store.layers:
            self.canvas.zoom_full()

    def add_result_raster(self, name: str, data, grid, folder: Optional[str] = None, cmap: Optional[str] = None,
                   categorical: bool = False, class_table: Optional[pd.DataFrame] = None, description: str = "",
                   visible: bool = True) -> RasterLayer:
        n0 = len(self.store.layers)
        lyr = RasterLayer(name, np.ma.masked_invalid(np.ma.filled(np.ma.asarray(data, float), np.nan))
                          if not categorical else np.ma.asarray(data), grid, categorical=categorical,
                          class_table=class_table, cmap=cmap, nodata=self.store.nodata if not categorical else None)
        lyr.description = description
        lyr.visible = visible
        if folder:
            lyr.save(os.path.join(folder, project.safe_name(name) + ".tif"))
        self.store.add(lyr)
        self._first_layer(n0)
        log.info(tr("Added raster {name}", name=lyr.name) + (f" ({lyr.source})" if lyr.source else ""))
        return lyr

    def add_result_vector(self, name: str, gdf, folder: Optional[str] = None, ext: str = ".shp", style=None,
                   description: str = "", visible: bool = True) -> VectorLayer:
        n0 = len(self.store.layers)
        lyr = VectorLayer(name, gdf, style=style)
        lyr.description = description
        lyr.visible = visible
        if folder and len(gdf):
            lyr.save(os.path.join(folder, project.safe_name(name) + ext))
        self.store.add(lyr)
        self._first_layer(n0)
        log.info(tr("Added vector {name} ({n} features)", name=lyr.name, n=len(gdf))
                 + (f" ({lyr.source})" if lyr.source else ""))
        return lyr

    def add_rgb(self, name: str, rgb, grid, bands: List[str], folder: Optional[str] = None) -> RGBLayer:
        n0 = len(self.store.layers)
        lyr = RGBLayer(name, rgb, grid, bands=bands)
        if folder:
            lyr.save(os.path.join(folder, project.safe_name(name) + ".tif"))
        self.store.add(lyr)
        self._first_layer(n0)
        log.info(tr("Added RGB composite {name}", name=lyr.name))
        return lyr

    def survey_updated(self, layer: SurveyLayer, message: str = ""):
        self.store.notify(layer)
        self.store.changed.emit()
        if message:
            log.info(message)

    def surveys(self) -> List[SurveyLayer]:
        return self.store.surveys()

    def current_survey(self, title: str = "") -> Optional[SurveyLayer]:
        act = self.store.active
        if isinstance(act, SurveyLayer):
            return act
        s = self.store.surveys()
        if s:
            return s[0]
        QMessageBox.information(self, title or APP_NAME, tr("Import a gamma-ray survey first (Data ▸ Import gamma-ray "
                                                             "survey) or open a demo project."))
        return None

    def show_report(self, title: str, summary: Optional[Dict] = None, tables: Optional[Dict[str, pd.DataFrame]] = None,
                    figures: Optional[Dict[str, object]] = None, folder: Optional[str] = None, text: str = ""):
        """Non-modal report window; with ``folder`` the tables (CSV), figures (PNG) and summary are saved there."""
        from gui.dialogs.report_dialog import ReportDialog, save_report
        if folder:
            try:
                save_report(folder, summary, tables, figures, text)
                log.info(tr("Report saved in {path}", path=folder))
            except Exception as exc:  # noqa: BLE001
                log.warning("could not save the report: %s", exc)
        dlg = ReportDialog(title, summary or {}, tables or {}, figures or {}, folder, text, self)
        dlg.show()
        self.keep_dialog(dlg)
        return dlg

    def open_tool(self, module: str, cls: str):
        """Open a tool dialog ``gui.dialogs.<module>.<cls>(win)`` (modal; the dialog runs its own job)."""
        if not self.store.project_path:
            QMessageBox.information(self, APP_NAME, tr("Create or open a project first."))
            return
        try:
            import importlib
            mod = importlib.import_module(f"gui.dialogs.{module}")
            dlg = getattr(mod, cls)(self)
        except Exception as exc:  # noqa: BLE001
            import traceback
            return self.error(cls, exc, traceback.format_exc())
        if getattr(dlg, "NON_MODAL", False):
            dlg.show()
            self.keep_dialog(dlg)
        else:
            dlg.exec_()
        return dlg

    # ================================================================== project (folder based)
    def _choose_project_folder(self, title: str, start: str = "") -> Optional[str]:
        while True:
            folder = QFileDialog.getExistingDirectory(self, title, start)
            if not folder:
                return None
            if project.is_empty_folder(folder):
                return folder
            box = QMessageBox(self)
            box.setIcon(QMessageBox.Warning)
            box.setWindowTitle(title)
            box.setText(tr("The selected folder is not empty."))
            box.setInformativeText(f"{folder}\n\n" + tr("Existing files with the same names may be overwritten."))
            choose = box.addButton(tr("Choose another folder"), QMessageBox.RejectRole)
            cont = box.addButton(tr("Continue"), QMessageBox.AcceptRole)
            box.setDefaultButton(choose)
            box.exec_()
            if box.clickedButton() is cont:
                return folder
            start = folder

    def _maybe_save(self) -> bool:
        if not self.store.project_path or not self.store.dirty:
            return True
        r = QMessageBox.question(self, APP_NAME, tr("The project has unsaved changes. Save them?"),
                                 QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel, QMessageBox.Save)
        if r == QMessageBox.Cancel:
            return False
        if r == QMessageBox.Save:
            return self.save_project()
        return True

    def _remember_project(self):
        from gui import app_settings
        folder = project.project_dir(self.store)
        if folder:
            app_settings.add_recent_project(folder)

    def _fill_recent_menu(self):
        from gui import app_settings
        m = self.recent_menu
        m.clear()
        items = app_settings.recent_projects()
        for i, folder in enumerate(items, start=1):
            exists = project.find_project_file(folder) is not None
            a = m.addAction(f"&{i}  {folder}" + ("" if exists else "  " + tr("(not found)")),
                            lambda _c=False, f=folder: self.open_recent(f))
            a.setEnabled(exists)
        if not items:
            m.addAction(tr("(no recent projects)")).setEnabled(False)
        m.addSeparator()
        clear = m.addAction(theme.icon("mdi6.delete-sweep-outline"), tr("Clear recent projects"), self.clear_recent)
        clear.setEnabled(bool(items))

    def open_recent(self, folder: str):
        if not self._maybe_save():
            return
        self.open_project(folder)

    def clear_recent(self):
        from gui import app_settings
        app_settings.clear_recent_projects()
        self._fill_recent_menu()

    def _project_actions(self):
        return [self.a_save, self.a_save_as, self.a_proj_props, self.a_export_map, self.a_import, self.a_add_r,
                self.a_add_v, self.a_export_csv, self.a_profile, self.a_stats, self.a_outliers, self.a_formula, self.a_smooth,
                self.a_enhance, self.a_terrain, self.a_demcorr, self.a_grid, self.a_contour, self.a_ternary,
                self.a_corr, self.a_pca, self.a_cluster, self.a_signature, self.a_lineament, self.a_alteration, self.a_evidence, self.a_geomap, self.a_validate, self.a_auto, self.a_design, self.a_selftest]

    def _update_project_state(self):
        has = self.store.project_path is not None
        for act in self._project_actions():
            act.setEnabled(has)
        self._update_title()

    def new_project(self):
        if not self._maybe_save():
            return
        folder = self._choose_project_folder(tr("New project — choose a project folder"))
        if not folder:
            return
        try:
            path = project.create_project(self.store, folder)
        except Exception as exc:  # noqa: BLE001
            return self.error(tr("New project"), exc)
        self._update_project_state()
        self._remember_project()
        log.info(tr("Created project {path}", path=path))

    def open_project(self, path: str = None):
        if not path:
            if not self._maybe_save():
                return
            path = QFileDialog.getExistingDirectory(self, tr("Open project — choose a project folder"),
                                                    project.project_dir(self.store) or "")
            if not path:
                return
        try:
            project.resolve_project_file(path)
        except project.ProjectFileError as exc:
            QMessageBox.warning(self, tr("Open project"), str(exc))
            return
        self.busy(True, tr("Loading {name}…", name=os.path.basename(path)))
        try:
            errors = project.open_project(self.store, path)
        except Exception as exc:  # noqa: BLE001
            self.busy(False)
            return self.error(tr("Open project"), exc)
        self.busy(False)
        self.store.prefetch()
        self.canvas.zoom_full()
        self._update_project_state()
        self._remember_project()
        log.info(tr("Opened project {path} ({n} layers)", path=self.store.project_path, n=len(self.store.layers)))
        for e in errors:
            log.warning(tr("could not load {what}", what=e))

    def open_demo(self, name: str, area: str, folder: Optional[str] = None, case: str = ""):
        """Copy a demo project into a new project folder and open it (the demo data stays untouched)."""
        src = demo_project_file(area, case)
        if not src.is_file():
            processed = ROOT / "demo_data" / area / "processed"
            if not processed.is_dir():
                QMessageBox.information(self, tr("Demo data"), tr("Demo data not found:") + f"\n{processed}")
                return
            try:
                from tools.make_demo_projects import build_demo_project
                self.busy(True, tr("Building the demo project…"))
                build_demo_project(ROOT / "demo_data" / area)
            except Exception as exc:  # noqa: BLE001
                self.busy(False)
                return self.error(tr("Demo data"), exc)
            self.busy(False)
        if folder is None:
            if not self._maybe_save():
                return
            folder = self._choose_project_folder(tr("Demo project '{name}' — choose a folder for the new project",
                                                    name=tr(name)))
            if not folder:
                return
        self.busy(True, tr("Copying demo project…"))
        try:
            path, dropped = project.copy_project(str(src), folder)
        except Exception as exc:  # noqa: BLE001
            self.busy(False)
            return self.error(tr("Demo project"), exc)
        self.busy(False)
        for d in dropped:
            log.warning(tr("demo layer {name} skipped (file not found)", name=d))
        self.open_project(path)

    def save_project(self) -> bool:
        if not self.store.project_path:
            return False
        try:
            written = project.save_project(self.store)
        except Exception as exc:  # noqa: BLE001
            self.error(tr("Save project"), exc)
            return False
        self.toc.tree.rebuild()
        self._update_title()
        for w in written:
            log.info(tr("Saved layer {name}", name=w))
        log.info(tr("Saved project {path}", path=self.store.project_path))
        return True

    def save_project_as(self) -> bool:
        if not self.store.project_path:
            return False
        folder = self._choose_project_folder(tr("Save project as — choose the new project folder"))
        if not folder:
            return False
        self.busy(True, tr("Copying project…"))
        try:
            project.save_project_as(self.store, folder)
        except Exception as exc:  # noqa: BLE001
            self.busy(False)
            self.error(tr("Save project as"), exc)
            return False
        self.busy(False)
        self.toc.tree.rebuild()
        self._update_title()
        self._remember_project()
        log.info(tr("Project copied to {path}", path=self.store.project_path))
        return True

    def project_properties(self, tab: str = None):
        from gui.dialogs.project_dialog import ProjectPropertiesDialog
        if not self.store.project_path:
            return
        dlg = ProjectPropertiesDialog(self.store, self, tab)
        if dlg.exec_() and dlg.apply():
            self._update_title()

    # ================================================================== data
    def import_survey(self):
        from gui.dialogs.import_dialog import ImportSurveyDialog
        dlg = ImportSurveyDialog(self.store, self)
        if not dlg.exec_():
            return
        try:
            lyr = dlg.build_layer()
        except Exception as exc:  # noqa: BLE001
            import traceback
            return self.error(tr("Import survey"), exc, traceback.format_exc())
        n0 = len(self.store.layers)
        self.store.add(lyr)
        self._first_layer(n0)
        log.info(tr("Imported survey {name}: {n} points, {l} lines", name=lyr.name, n=len(lyr.gdf),
                    l=lyr.gdf["line"].nunique()))
        for note in lyr.meta.get("notes", []):
            log.info(note)

    def add_data_file(self, kind: str, path: str):
        from core.layers import conform_vector_crs, describe_crs
        s = self.store
        if kind == "vector":
            lyr = VectorLayer.from_file(path)
            if s.crs is not None:
                gdf, moved = conform_vector_crs(lyr.gdf, s.crs, lyr.name)
                if moved:
                    log.info(tr("{name}: reprojected to the project coordinate system {dst}", name=lyr.name,
                                dst=describe_crs(s.crs)[0]))
                lyr = VectorLayer(lyr.name, gdf, source=path)
            s.add(lyr)
            log.info(tr("Added vector {path} ({n} features)", path=path, n=len(lyr.gdf)))
        else:
            lyr = RasterLayer.from_file(path, assume_crs=s.crs)
            if lyr.grid.crs is not None and s.crs is not None and lyr.grid.crs != s.crs:
                log.warning(tr("{name}: coordinate system {src} differs from the project ({dst}) — loaded as stored",
                               name=lyr.name, src=describe_crs(lyr.grid.crs)[0], dst=describe_crs(s.crs)[0]))
            if os.path.basename(path).lower().startswith("dem") or "dem" in lyr.name.lower():
                lyr.cmap = "terrain"
            s.add(lyr)
            log.info(tr("Added raster {path}", path=path))
        return lyr

    def add_raster(self):
        paths, _ = QFileDialog.getOpenFileNames(self, tr("Add raster"), project.project_dir(self.store) or "",
                                                tr("Rasters") + " (*.tif *.tiff *.img *.asc *.vrt *.grd *.nc *.ers);;"
                                                + tr("All files") + " (*)")
        n0 = len(self.store.layers)
        for p in paths:
            try:
                self.add_data_file("raster", p)
            except Exception as exc:  # noqa: BLE001
                self.error(tr("Add raster"), exc)
        self._first_layer(n0)

    def add_vector(self):
        paths, _ = QFileDialog.getOpenFileNames(self, tr("Add vector"), project.project_dir(self.store) or "",
                                                tr("Vectors") + " (*.shp *.gpkg *.geojson *.json *.kml);;"
                                                + tr("All files") + " (*)")
        n0 = len(self.store.layers)
        for p in paths:
            try:
                self.add_data_file("vector", p)
            except Exception as exc:  # noqa: BLE001
                self.error(tr("Add vector"), exc)
        self._first_layer(n0)

    def export_survey_csv(self, layer=None):
        layer = layer if isinstance(layer, SurveyLayer) else self.current_survey(tr("Export survey"))
        if layer is None:
            return
        start = os.path.join(project.project_dir(self.store) or "", project.safe_name(layer.name) + ".csv")
        p, _ = QFileDialog.getSaveFileName(self, tr("Export survey to CSV"), start, "CSV (*.csv)")
        if p:
            layer.frame().to_csv(p, index=False)
            log.info(tr("Exported {n} points to {path}", n=len(layer.gdf), path=p))

    def save_layer(self, layer):
        start = os.path.join(project.project_dir(self.store) or "", project.DATA_DIR, project.safe_name(layer.name))
        if isinstance(layer, (RasterLayer, RGBLayer)):
            p, _ = QFileDialog.getSaveFileName(self, tr("Save raster"), start + ".tif", "GeoTIFF (*.tif)")
        else:
            p, chosen = QFileDialog.getSaveFileName(self, tr("Save vector"), start + ".shp",
                                                    "ESRI Shapefile (*.shp);;GeoPackage (*.gpkg)")
            if p and os.path.splitext(p)[1].lower() not in (".shp", ".gpkg"):
                p += ".gpkg" if "gpkg" in chosen else ".shp"
        if p:
            layer.save(p)
            self.store.notify(layer)
            self.toc.tree.rebuild()
            log.info(tr("Saved {name} -> {path}", name=layer.name, path=p))

    def export_legend(self, layer, path: Optional[str] = None) -> Optional[str]:
        from gui.map_canvas import export_legend
        if path is None:
            safe = project.safe_name(layer.name)
            path, _ = QFileDialog.getSaveFileName(self, tr("Export legend to PNG"),
                                                  os.path.join(project.project_dir(self.store) or "",
                                                               f"{safe}_legend.png"), "PNG (*.png)")
            if not path:
                return None
        try:
            export_legend(layer, path, dpi=300, fontsize=10)
        except Exception as exc:  # noqa: BLE001
            self.error(tr("Export legend to PNG"), exc)
            return None
        log.info(tr("Legend of {name} exported to {path}", name=layer.name, path=path))
        return path

    def export_map(self):
        p, _ = QFileDialog.getSaveFileName(self, tr("Export map image"),
                                           os.path.join(project.project_dir(self.store) or "", "map.png"),
                                           "PNG (*.png);;PDF (*.pdf);;SVG (*.svg)")
        if p:
            self.canvas.export_image(p)
            log.info(tr("Map exported to {path}", path=p))

    # ================================================================== layer dialogs
    def layer_properties(self, layer):
        if isinstance(layer, VectorLayer) and layer.geom_type == "point" and isinstance(layer, SurveyLayer):
            from gui.dialogs.survey_symbology import SurveySymbologyDialog
            dlg = SurveySymbologyDialog(layer, self.store, self)
            if dlg.exec_():
                dlg.apply()
            return
        if isinstance(layer, RGBLayer):
            from gui.dialogs.survey_symbology import RGBPropertiesDialog
            dlg = RGBPropertiesDialog(layer, self.store, self)
            if dlg.exec_():
                dlg.apply()
            return
        from gui.dialogs.layer_dialogs import LayerPropertiesDialog
        dlg = LayerPropertiesDialog(layer, self.store, self)
        if dlg.exec_():
            dlg.apply()

    def attribute_table(self, layer):
        from gui.dialogs.layer_dialogs import AttributeTableDialog
        dlg = AttributeTableDialog(layer, self)
        dlg.show()
        self.keep_dialog(dlg)

    # ================================================================== data view
    def profile_viewer(self, layer=None):
        layer = layer if isinstance(layer, SurveyLayer) else self.current_survey(tr("Profile viewer"))
        if layer is None:
            return
        from gui.dialogs.profile_dialog import ProfileDialog
        dlg = ProfileDialog(self, layer)
        dlg.show()
        self.keep_dialog(dlg)

    def statistics(self):
        layer = self.current_survey(tr("Statistics"))
        if layer is None:
            return
        from gui.dialogs.stats_dialog import StatisticsDialog
        dlg = StatisticsDialog(self, layer)
        dlg.show()
        self.keep_dialog(dlg)

    def outliers(self):
        layer = self.current_survey(tr("Outlier treatment"))
        if layer is None:
            return
        from gui.dialogs.outlier_dialog import OutlierDialog
        OutlierDialog(self, layer).exec_()

    # ================================================================== identify / measure
    def identify(self, x, y):
        self._ensure_identify_dialog()
        if not self.identify_dlg.isVisible():
            self.identify_dlg.show()
            if not self._identify_placed:
                self._place_tool_dialog(self.identify_dlg)
                self._identify_placed = True
        self.identify_dlg.identify(x, y)

    def _ensure_identify_dialog(self):
        if self.identify_dlg is None:
            from gui.dialogs.identify_dialog import IdentifyDialog
            self.identify_dlg = IdentifyDialog(self.store, self.canvas, self)
            self.identify_dlg.closed.connect(self._identify_closed)
            self._identify_placed = False

    def _place_tool_dialog(self, dlg):
        avail = available_geometry(self)
        fg = dlg.frameGeometry()
        x = avail.right() + 1 - 80 - fg.width()
        y = self.map_panel.mapToGlobal(self.map_panel.rect().topLeft()).y() + 16
        y = max(avail.top(), min(y, avail.bottom() + 1 - fg.height()))
        dlg.move(max(avail.left(), x), y)

    def _mode_changed(self, mode):
        if mode == "identify":
            self._ensure_identify_dialog()
            self.identify_dlg.show()
            if not self._identify_placed:
                self._place_tool_dialog(self.identify_dlg)
                self._identify_placed = True
            self.identify_dlg.raise_()
        elif self.identify_dlg is not None and self.identify_dlg.isVisible():
            self.identify_dlg.hide()
        if mode == "measure":
            if self.measure_dlg is None:
                from gui.dialogs.measure_dialog import MeasureDialog
                self.measure_dlg = MeasureDialog(self.store, self.canvas, self)
                self.measure_dlg.closed.connect(self._measure_closed)
                self.measure_dlg.show()
                self._place_tool_dialog(self.measure_dlg)
            self.measure_dlg.show()
            self.measure_dlg.raise_()
        elif self.measure_dlg is not None and self.measure_dlg.isVisible():
            self.measure_dlg.hide()

    def _measure_closed(self):
        if self.canvas.mode == "measure":
            self.a_pan.setChecked(True)
            self.canvas.set_mode("pan")

    def _on_command(self, action):
        if self.canvas.mode == "measure" and action not in self.mode_group.actions():
            self.a_pan.setChecked(True)
            self.canvas.set_mode("pan")

    def _identify_closed(self):
        if self.canvas.mode == "identify":
            self.a_pan.setChecked(True)
            self.canvas.set_mode("pan")

    # ================================================================== help / settings
    def open_manual(self):
        """Open docs/manual.pdf with the system PDF viewer."""
        from PyQt5.QtCore import QUrl
        from PyQt5.QtGui import QDesktopServices
        if not MANUAL.is_file():
            QMessageBox.information(self, tr("User manual"), tr("The manual was not found:") + "\n" + str(MANUAL))
            return
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(MANUAL))):
            QMessageBox.information(self, tr("User manual"), tr("No PDF viewer is installed. The manual is here:")
                                    + "\n" + str(MANUAL))

    def about(self):
        box = QMessageBox(self)
        box.setWindowTitle(tr("About {app}", app=APP_NAME))
        icon = Path(__file__).resolve().parent / "resources" / "app.png"
        if icon.exists():
            box.setIconPixmap(QPixmap(str(icon)).scaled(96, 96, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        box.setText(f"<b style='font-size:13pt'>{APP_NAME}</b>&nbsp;&nbsp;" + tr("version {v}", v=VERSION) + "<br>"
                    + tr("Gamma-ray spectrometric data processing and geological map refinement"))
        box.setInformativeText(tr("Data view · processing (ratios, contrast enhancement, DEM correction, gridding, "
                                  "contours, ternary maps) · analysis (PCA, clustering, unit signatures, machine-"
                                  "learning geological mapping) · validation.") +
                               "<br><br>Python 3.10 · PyQt5 · matplotlib · rasterio · geopandas · scikit-learn")
        box.exec_()

    def general_settings(self, page: str = None):
        from gui.dialogs.settings_dialog import GeneralSettingsDialog
        dlg = GeneralSettingsDialog(self)
        if page:
            dlg.show_page(page)
        dlg.theme_applied.connect(self.apply_theme)
        dlg.exec_()

    def apply_theme(self, mode: str):
        theme.apply(QApplication.instance(), mode)
        self.map_panel.theme_changed()
        self.toc.info.show_layer(self.store.active)
        self.canvas.redraw()

    def _keep_on_screen(self):
        avail = available_geometry(self)
        fg = self.frameGeometry()
        if fg.width() > avail.width() or fg.height() > avail.height() or not avail.intersects(fg):
            if self.isMaximized():
                return
            fit_to_screen(self, min(self.width(), avail.width()), min(self.height(), avail.height()))
            center_on(self)

    def closeEvent(self, ev):
        if not getattr(self, "_restarting", False) and not self._maybe_save():
            ev.ignore()
            return
        s = app_settings.settings()
        s.setValue("geometry", self.saveGeometry())
        s.setValue("state", self.saveState())
        self.store.shutdown()
        super().closeEvent(ev)
