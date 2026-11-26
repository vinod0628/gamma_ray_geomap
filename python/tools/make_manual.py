"""Build docs/manual.pdf — user guide (docs/manual/manual.md, with screenshots) + methodology (docs/basis/0*.md)
+ references.

    .venv\\Scripts\\python.exe python\\tools\\make_manual.py            screenshots + PDF
    .venv\\Scripts\\python.exe python\\tools\\make_manual.py --no-shots reuse docs/manual/images/*.png

Screenshots are taken headless (offscreen Qt) by driving the real application on a copy of the Ironton demo
project in a temporary folder. The PDF is rendered by Qt (QTextDocument -> QPrinter, A4).
"""
from __future__ import annotations

import os
import re
import shutil
import sys
import tempfile
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]                    # python/
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QPA_FONTDIR", os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts"))
DOCS = ROOT / "docs"
MANUAL_DIR = DOCS / "manual"
IMAGES = MANUAL_DIR / "images"
OUT = DOCS / "manual.pdf"
BASIS = ["00_overview", "01_data_view_and_qc", "02_ratios_gridding_maps", "03_contrast_enhancement",
         "04_dem_correction", "05_analysis_methods", "06_ml_geological_mapping", "07_validation",
         "08_software_review", "09_demo_data", "10_method_validation", "11_recommended_parameters"]


# ============================================================================================ screenshots
def take_screenshots():
    from utils import geo_env
    geo_env.isolate()
    tmp_settings = tempfile.mkdtemp(prefix="grs_manual_settings_")
    os.environ["GRS_SETTINGS_FILE"] = os.path.join(tmp_settings, "settings.ini")
    from PyQt5.QtWidgets import QApplication, QMessageBox, QWidget
    app = QApplication.instance() or QApplication([])
    import matplotlib
    matplotlib.use("Qt5Agg")
    from gui import theme
    theme.apply(app, "light")
    from gui.main_window import MainWindow
    QMessageBox.question = staticmethod(lambda *a, **k: QMessageBox.Yes)
    QMessageBox.information = staticmethod(lambda *a, **k: QMessageBox.Ok)
    IMAGES.mkdir(parents=True, exist_ok=True)
    win = MainWindow()
    win.show()
    QWidget.resize(win, 1400, 860)
    proj = Path(tempfile.mkdtemp(prefix="grs_manual_")) / "ironton"
    win.open_demo("Ironton", "usgs_ironton_missouri", folder=str(proj))
    win.store.wait_loaded()
    app.processEvents()

    def shot(widget, name, w=None, h=None):
        try:
            if w:
                QWidget.resize(widget, w, h)
            for _ in range(3):
                app.processEvents()
            if widget is win:
                win.canvas.redraw()
                win.canvas.draw()
                app.processEvents()
            widget.grab().save(str(IMAGES / f"{name}.png"))
            print("  shot", name)
        except Exception:  # noqa: BLE001
            traceback.print_exc()

    def reports():
        from gui.dialogs.report_dialog import ReportDialog
        return [w for w in QApplication.topLevelWidgets() if isinstance(w, ReportDialog) and w.isVisible()]

    def step(name, fn):
        try:
            fn()
        except Exception:  # noqa: BLE001
            print("  FAILED", name)
            traceback.print_exc()

    survey = win.store.surveys()[0]
    geology = win.store.by_name("geology")
    shot(win, "main_window")

    def do_import():
        from gui.dialogs.import_dialog import ImportSurveyDialog
        d = ImportSurveyDialog(win.store, win, path=str(ROOT / "demo_data/ireland_donegal/processed/gamma.csv"))
        d.show()
        shot(d, "import", 760, 820)
        d.close()
    step("import", do_import)

    def do_terrain():
        from gui.dialogs.terrain_dialogs import TerrainDialog
        d = TerrainDialog(win)
        d.show()
        d.which.set_items(d.which.list and [d.which.list.item(i).text() for i in range(d.which.list.count())],
                          ["Slope (°)", "Topographic position index", "Topographic wetness index",
                           "Valley-bottom index"])
        d.resample.setChecked(True)
        d.cell.setValue(90.0)
        d.poly.set_layer(geology)
        app.processEvents()
        i = d.field.findData("UNIT")
        if i >= 0:
            d.field.setCurrentIndex(i)
        shot(d, "terrain", 760, 820)
        d.accept()
        win.wait_tasks()
        app.processEvents()
    step("terrain", do_terrain)

    def do_profile():
        from gui.dialogs.profile_dialog import ProfileDialog
        d = ProfileDialog(win, survey)
        d.show()
        d.step(40)
        shot(d, "profile", 1100, 680)
        d.close()
    step("profile", do_profile)

    def do_stats():
        from gui.dialogs.stats_dialog import StatisticsDialog
        d = StatisticsDialog(win, survey)
        d.show()
        i = d.group.findData("UNIT")
        if i >= 0:
            d.group.setCurrentIndex(i)
        d.plot_col.setCurrentText("K")
        d.update_all()
        d.tabs.setCurrentIndex(2)
        shot(d, "statistics", 1150, 720)
        d.close()
    step("stats", do_stats)

    def do_outliers():
        from gui.dialogs.outlier_dialog import OutlierDialog
        d = OutlierDialog(win, survey)
        d.show()
        d.method.setCurrentIndex(d.method.findData("hampel"))
        d.preview()
        shot(d, "outliers", 760, 900)
        d.accept()
    step("outliers", do_outliers)

    def do_formula():
        from gui.dialogs.process_dialogs import FormulaDialog
        d = FormulaDialog(win)
        d.show()
        shot(d, "formula", 760, 720)
        d.close()
    step("formula", do_formula)

    def do_enhance():
        from gui.dialogs.process_dialogs import EnhanceDialog
        d = EnhanceDialog(win)
        d.show()
        d.src.column.setCurrentIndex(d.src.column.findData("Th"))
        d.method.setCurrentIndex(d.method.findData("piecewise"))
        d.bin.setText("0, 5")                                   # IAEA-TECDOC-1363 Fig. 7.7 curve C
        d.bout.setText("0, 1")
        i = d.unit.findData("UNIT")
        if i < 0:
            i = d.unit.findText("UNIT")
        if i >= 0:
            d.unit.setCurrentIndex(i)
        d.update_preview()
        shot(d, "enhance", 1150, 760)
        d.close()
    step("enhance", do_enhance)

    def do_demcorr():
        from gui.dialogs.terrain_dialogs import DemCorrectionDialog
        d = DemCorrectionDialog(win)
        d.show()
        try:
            d.run_diag()
            win.wait_tasks()
        except Exception:  # noqa: BLE001
            traceback.print_exc()
        shot(d, "demcorr", 900, 760)
        d.close()
    step("demcorr", do_demcorr)

    def do_grid():
        from gui.dialogs.grid_dialog import GridDialog
        d = GridDialog(win)
        d.show()
        QWidget.resize(d, 1180, 900)
        d.cols.set_items(survey.numeric_columns(), ["U"])
        d._columns_changed()
        d.cell.setValue(100)
        d._compute_variogram(fit=True)
        d.v_dir.setChecked(True)
        d.m_angle.setValue(45)
        d.m_ratio.setValue(0.7)
        d._draw_variogram()
        d._cross_validate("kriging")
        shot(d, "grid_kriging", 1180, 900)
        d.method.setCurrentIndex(d.method.findData("idw"))
        d._cross_validate("idw")
        shot(d, "grid_idw", 1180, 900)
        d.close()
        g = GridDialog(win)                                   # grids used by the next steps
        g.cols.set_items(survey.numeric_columns(), ["K", "Th", "U", "TC"])
        g._columns_changed()
        g.cell.setValue(200)
        g.k_per_col.setChecked(True)
        g.accept()
        win.wait_tasks()
        app.processEvents()
    step("grid", do_grid)

    def do_ternary():
        from gui.dialogs.process_dialogs import TernaryDialog
        d = TernaryDialog(win)
        d.show()
        d.update_preview()
        d.accept()
        win.wait_tasks()
        for l in win.store.layers:
            l.visible = l.kind in ("rgb",) or l.name in ("faults",)
        win.store.changed.emit()
        win.canvas.zoom_full()
        shot(win, "ternary")
    step("ternary", do_ternary)

    def do_signatures():
        from gui.dialogs.analysis_dialogs import UnitSignatureDialog
        d = UnitSignatureDialog(win)
        d.show()
        d.geology.set_layer(geology)
        app.processEvents()
        i = d.field.findData("UNIT")
        if i >= 0:
            d.field.setCurrentIndex(i)
        before = set(map(id, reports()))
        d.accept()
        win.wait_tasks()
        app.processEvents()
        reps = [x for x in reports() if id(x) not in before]
        if reps:
            rep = reps[-1]
            tabs = rep.findChildren(__import__("PyQt5.QtWidgets", fromlist=["QTabWidget"]).QTabWidget)
            if tabs:
                tabs[0].setCurrentIndex(max(0, tabs[0].count() - 1))
            shot(rep, "signatures", 1000, 680)
            rep.close()
    step("signatures", do_signatures)

    def do_geomap():
        from gui.dialogs.geomap_dialog import GeoMapDialog
        for l in win.store.layers:
            l.visible = True
        d = GeoMapDialog(win)
        d.show()
        d.geology.set_layer(geology)
        app.processEvents()
        i = d.field.findData("UNIT")
        if i >= 0:
            d.field.setCurrentIndex(i)
        d.scale.setValue(500000)
        d.trees.setValue(150)
        shot(d, "geomap_dialog", 1120, 900)
        before = set(map(id, reports()))
        d.accept()
        win.wait_tasks()
        app.processEvents()
        for l in win.store.layers:
            l.visible = l.name.endswith("_geomap") or l.name in ("faults",)
        gm = [l for l in win.store.layers if l.name.endswith("_geomap")]
        if gm:
            win.store.set_active(gm[0])
        win.store.changed.emit()
        win.canvas.zoom_full()
        shot(win, "geomap_result")
        reps = [x for x in reports() if id(x) not in before]
        if reps:
            from PyQt5.QtWidgets import QTabWidget
            tabs = reps[-1].findChildren(QTabWidget)
            if tabs and tabs[0].count() > 1:
                tabs[0].setCurrentIndex(1)                     # Summary
            shot(reps[-1], "geomap_report", 1000, 700)
            reps[-1].close()
    step("geomap", do_geomap)

    def do_structure():
        from PyQt5.QtWidgets import QTabWidget
        from gui.dialogs.structure_dialogs import AlterationDialog, LineamentDialog
        for cls, name, size in ((LineamentDialog, "lineament", (640, 760)), (AlterationDialog, "alteration", (620, 660))):
            d = cls(win)
            d.show()
            shot(d, f"{name}_dialog", *size)
            before = set(map(id, reports()))
            d.accept()
            win.wait_tasks()
            app.processEvents()
            reps = [x for x in reports() if id(x) not in before]
            if reps:
                tabs = reps[-1].findChildren(QTabWidget)
                if tabs:
                    for i in range(tabs[0].count()):           # first figure tab
                        if tabs[0].tabText(i).lower() in ("rose diagrams", "fault association plot"):
                            tabs[0].setCurrentIndex(i)
                            break
                shot(reps[-1], f"{name}_report", 1000, 640)
                reps[-1].close()
    step("structure", do_structure)

    def do_wizard():
        from gui.dialogs.auto_wizard import AutoWizard
        w = AutoWizard(win)
        w.show()
        QWidget.resize(w, 1180, 820)
        app.processEvents()
        for i in range(1, 6):
            w.nav.setCurrentRow(i)
            app.processEvents()
            if i not in w._suggested:
                w._suggest(i)
        w.nav.setCurrentRow(5)
        shot(w, "wizard", 1180, 820)
        w.close()
    step("wizard", do_wizard)

    def do_validation():
        from gui.dialogs.validation_dialog import ValidationDialog
        d = ValidationDialog(win)
        d.show()
        shot(d, "validation", 760, 760)
        d.close()
    step("validation", do_validation)

    win.store.dirty = False
    win.close()
    shutil.rmtree(proj.parent, ignore_errors=True)
    shutil.rmtree(tmp_settings, ignore_errors=True)


# ============================================================================================ PDF
def _md_to_body_html(md: str) -> str:
    from PyQt5.QtGui import QTextDocument
    doc = QTextDocument()
    doc.setMarkdown(md, QTextDocument.MarkdownDialectGitHub)
    html = doc.toHtml()
    body = html[html.find("<body"):]
    body = body[body.find(">") + 1:body.rfind("</body>")]
    return body


def _fix_images(html: str, width: int) -> str:
    def rep(m):
        src = m.group(1)
        return f'<img src="{src}" width="{width}" />'
    return re.sub(r'<img src="([^"]+)"[^>]*/?>', rep, html)


def build_pdf():
    from PyQt5.QtCore import QMarginsF, QSizeF, QUrl
    from PyQt5.QtGui import QFont, QPageLayout, QPageSize, QTextDocument
    from PyQt5.QtPrintSupport import QPrinter
    from PyQt5.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])  # noqa: F841
    from version import APP_NAME, VERSION
    import datetime
    parts = []
    title = f"""
<div align="center" style="margin-top:220px">
<p style="font-size:30pt; font-weight:bold">{APP_NAME}</p>
<p style="font-size:15pt">User manual and methodology</p>
<p style="font-size:11pt">Gamma-ray spectrometric data processing, DEM-based correction and machine-learning
refinement of geological maps</p>
<p style="font-size:10pt; margin-top:40px">Version {VERSION} · {datetime.date.today():%Y-%m-%d}</p>
</div>"""
    parts.append(title)
    toc = ["<h1>Contents</h1>", "<p><b>Part I — User guide</b>: 1 Introduction · 2 Installation · 3 Quick start · "
           "4 Main window · 5 Importing data · 6 Data view · 7 Processing (ratios, contrast enhancement, DEM "
           "derivatives, DEM / terrain correction, gridding, contours, ternary maps) · 8 Analysis (incl. ML geological "
           "map) · 9 Validation · 10 Files · 11 Troubleshooting</p>",
           "<p><b>Part II — Methodology</b>: " + " · ".join(b.replace("_", " ") for b in BASIS) + "</p>",
           "<p><b>Part III — References</b></p>"]
    parts.append("\n".join(toc))
    guide = (MANUAL_DIR / "manual.md").read_text(encoding="utf-8")
    parts.append(_fix_images(_md_to_body_html(guide), 480))
    parts.append("<h1>Part II — Methodology</h1><p>The following chapters give the scientific basis of every method, "
                 "the logic of the processing chain and the literature behind the defaults. Detailed, annotated "
                 "literature notes (with the verification status of each citation) are in "
                 "docs/basis/research_notes/.</p>")
    for b in BASIS:
        md = (DOCS / "basis" / f"{b}.md").read_text(encoding="utf-8")
        md = re.sub(r"\]\(([^)]+\.md)\)", "]", md)                     # links between the md files -> plain text
        html_b = _md_to_body_html(md).replace('src="images/', 'src="../basis/images/')   # relative to docs/manual
        parts.append(_fix_images(html_b, 640))
    parts.append(_md_to_body_html((DOCS / "basis" / "references.md").read_text(encoding="utf-8")
                                  .replace("# References", "# Part III — References", 1)))
    css = """<style>
body { font-family: 'Segoe UI', Arial; font-size: 10pt; }
h1 { font-size: 18pt; color: #1f4e79; } h2 { font-size: 14pt; color: #1f4e79; } h3 { font-size: 11.5pt; }
table { border-collapse: collapse; } td, th { border: 1px solid #b0b7c3; padding: 3px; font-size: 8.5pt; }
th { background: #e8edf4; } pre, code { font-family: Consolas; font-size: 8.5pt; }
</style>"""
    brk = '<p style="page-break-before: always"></p>'
    html = "<html><head>" + css + "</head><body>" + brk.join(parts) + "</body></html>"
    doc = QTextDocument()
    doc.setDefaultFont(QFont("Segoe UI", 10))
    doc.setBaseUrl(QUrl.fromLocalFile(str(MANUAL_DIR) + os.sep))
    doc.setHtml(html)
    printer = QPrinter(QPrinter.HighResolution)
    printer.setOutputFormat(QPrinter.PdfFormat)
    printer.setOutputFileName(str(OUT))
    printer.setPageLayout(QPageLayout(QPageSize(QPageSize.A4), QPageLayout.Portrait, QMarginsF(18, 16, 18, 16),
                                      QPageLayout.Millimeter))
    printer.setDocName(f"{APP_NAME} — user manual")
    doc.setPageSize(QSizeF(printer.pageRect(QPrinter.Point).size()))
    doc.print_(printer)
    print(f"written {OUT} ({OUT.stat().st_size / 1e6:.1f} MB, {doc.pageCount()} pages)")


def main(argv):
    from PyQt5.QtWidgets import QApplication
    QApplication.instance() or QApplication([])
    if "--no-shots" not in argv:
        print("screenshots …")
        take_screenshots()
    print("PDF …")
    build_pdf()


if __name__ == "__main__":
    main(sys.argv[1:])
