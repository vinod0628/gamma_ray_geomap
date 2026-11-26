"""Visible, slow GUI test: drives the real application on a demo test case with the recommended parameters.

    .venv\\Scripts\\python.exe python\\tests\\gui_selftest.py                  Ironton demo project
    .venv\\Scripts\\python.exe python\\tests\\gui_selftest.py --area donegal   (ironton | donegal | mtpainter)
    .venv\\Scripts\\python.exe python\\tests\\gui_selftest.py --speed 0.5      faster (1 = normal, 2 = twice as slow)

The demo project of each area is a test case: its original geological map contains all four error types at once
(Q3–Q4 cover, wrong lithology, displaced boundaries, missing faults); the true map is a hidden layer.

The mouse pointer moves by itself; every input is highlighted (red frame) and explained in the caption panel on
the right. The project is a copy in a temporary folder (the demo data stay untouched). Workflow = the benchmark of
docs/basis/10 with the optimum parameters of docs/basis/11:

  1 open the test case          2 show / hide layers      3 DEM derivatives (150 m)
  4 kriging of K, eTh, eU (150 m)                          5 log-ratios, local contrast enhancement
  6 ML map refinement — recommended settings               7 result layers and report, refined faults,
    faults as contacts, Identify tool, Smooth geological contacts
  8 validation against the field check points and the true (published) map
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

SPEED = 1.0
AREAS = {   # key: (demo menu text, folder, unit field, survey layer)
    "ironton": ("Ironton, Missouri — USGS airborne survey", "usgs_ironton_missouri", "UNIT", "ironton_survey"),
    "donegal": ("Donegal, Ireland (GSI Tellus airborne survey)", "ireland_donegal", "LITHGRP", "donegal_survey"),
    "mtpainter": ("Mt Painter, Curnamona, South Australia (synthetic lines)", "curnamona_mt_painter", "LITHGRP",
                  "mt_painter_survey"),
}


def main(argv=None):
    global SPEED
    ap = argparse.ArgumentParser()
    ap.add_argument("--speed", type=float, default=1.0, help="pause multiplier (1 = normal, 2 = twice as slow)")
    ap.add_argument("--area", default="ironton", choices=list(AREAS))
    ap.add_argument("--close", action="store_true", help="close the application at the end (batch runs)")
    ap.add_argument("--report", default="", help="append the results to this text file")
    a = ap.parse_args(argv)
    SPEED = a.speed
    AREA_NAME, AREA, UFIELD, SURVEY = AREAS[a.area]
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from _limits import limit_cpu
    print(limit_cpu(2), flush=True)                  # stays below 75 % CPU on a 4-core PC

    from utils import geo_env
    geo_env.isolate()
    os.environ["GRS_SETTINGS_FILE"] = os.path.join(tempfile.mkdtemp(prefix="grs_demo_settings_"), "settings.ini")
    from PyQt5.QtCore import QPoint, QRect, Qt
    from PyQt5.QtGui import QCursor, QFont
    from PyQt5.QtTest import QTest
    from PyQt5.QtWidgets import (QAbstractSpinBox, QApplication, QCheckBox, QComboBox, QFrame, QGroupBox, QLabel,
                                 QLineEdit, QMessageBox, QPushButton, QScrollArea, QTabWidget, QWidget)
    app = QApplication.instance() or QApplication(sys.argv)
    import matplotlib
    matplotlib.use("Qt5Agg")
    from gui import theme
    theme.apply(app, "light")
    from gui.main_window import MainWindow
    from gui.dialogs.report_dialog import ReportDialog
    QMessageBox.question = staticmethod(lambda *a_, **k: QMessageBox.Yes)
    QMessageBox.information = staticmethod(lambda *a_, **k: QMessageBox.Ok)

    scr = app.primaryScreen().availableGeometry()
    PANEL_W = 400

    # ------------------------------------------------------------------ caption panel and highlight frame
    cap = QLabel()
    cap.setWindowFlags(Qt.Tool | Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.WindowDoesNotAcceptFocus)
    cap.setAttribute(Qt.WA_ShowWithoutActivating)
    cap.setAttribute(Qt.WA_TransparentForMouseEvents)
    cap.setWordWrap(True)
    cap.setTextFormat(Qt.RichText)
    cap.setAlignment(Qt.AlignTop | Qt.AlignLeft)
    cap.setFont(QFont("Segoe UI", 11))
    cap.setStyleSheet("QLabel{background:#1f2937;color:#f9fafb;padding:14px;border-left:6px solid #f59e0b;}")
    cap.setFixedWidth(PANEL_W - 10)

    frame = QFrame()
    frame.setWindowFlags(Qt.Tool | Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.WindowDoesNotAcceptFocus
                         | Qt.WindowTransparentForInput)
    frame.setAttribute(Qt.WA_TranslucentBackground)
    frame.setAttribute(Qt.WA_ShowWithoutActivating)
    frame.setAttribute(Qt.WA_TransparentForMouseEvents)
    frame.setStyleSheet("QFrame{border:3px solid #ff1744;border-radius:4px;background:transparent;}")
    state = dict(step=0, title="")
    results = []

    def wait(ms):
        QTest.qWait(max(1, int(ms * SPEED)))

    def say(text, ms=2600, step=False):
        if step:
            state["step"] += 1
            state["title"] = text
            body = ""
        else:
            body = text
        head = (f"<div style='color:#fbbf24;font-size:10pt'>GUI self-test · {AREA_NAME.split(',')[0]} "
                "demo project</div>")
        st = f"<div style='font-size:13pt;font-weight:600;margin-top:6px'>Step {state['step']} — {state['title']}</div>"
        cap.setText(head + st + (f"<div style='margin-top:10px'>{body}</div>" if body else ""))
        cap.adjustSize()
        cap.move(scr.right() - PANEL_W + 4, scr.top() + 70)
        cap.show()
        cap.raise_()
        wait(ms)

    def unframe():
        frame.hide()

    def frame_rect(r: QRect):
        frame.setGeometry(r.adjusted(-5, -5, 5, 5))
        frame.show()
        frame.raise_()

    def ensure_visible(w):
        p = w.parentWidget()
        while p is not None:
            if isinstance(p, QScrollArea):
                p.ensureWidgetVisible(w, 40, 80)
                break
            p = p.parentWidget()
        for _ in range(3):
            app.processEvents()

    def glide(gp: QPoint, ms=600):
        start = QCursor.pos()
        n = 25
        for i in range(1, n + 1):
            t = i / n
            t = t * t * (3 - 2 * t)
            QCursor.setPos(int(start.x() + (gp.x() - start.x()) * t), int(start.y() + (gp.y() - start.y()) * t))
            QTest.qWait(max(1, int(ms * SPEED / n)))

    def wrect(w) -> QRect:
        return QRect(w.mapToGlobal(QPoint(0, 0)), w.size())

    def point_at(w, text="", ms=2600):
        """Scroll to, move the pointer to, frame and explain a widget."""
        ensure_visible(w)
        glide(wrect(w).center())
        frame_rect(wrect(w))
        if text:
            say(text, ms)
        else:
            wait(ms)

    def click(w, text="", ms=1800):
        point_at(w, text, ms)
        QTest.mouseClick(w, Qt.LeftButton, Qt.NoModifier, w.rect().center())
        wait(900)

    def set_check(w, on: bool, text="", ms=2200):
        point_at(w, text, ms)
        if w.isChecked() != on:
            if isinstance(w, QGroupBox):
                w.setChecked(on)
            else:
                QTest.mouseClick(w, Qt.LeftButton, Qt.NoModifier, QPoint(10, w.height() // 2))
        wait(1000)

    def type_spin(w: QAbstractSpinBox, value, text="", ms=2200):
        point_at(w, text, ms)
        w.setFocus()
        w.selectAll()
        wait(500)
        s = w.textFromValue(value) if hasattr(w, "textFromValue") else str(value)
        QTest.keyClicks(w, s, Qt.NoModifier, int(140 * SPEED))
        w.interpretText()
        if abs(float(w.value()) - float(value)) > 1e-9:
            w.setValue(value)
        wait(1100)

    def type_line(w: QLineEdit, s: str, text="", ms=2000):
        point_at(w, text, ms)
        w.setFocus()
        w.selectAll()
        wait(400)
        QTest.keyClicks(w, s, Qt.NoModifier, int(120 * SPEED))
        wait(1100)

    def choose(w: QComboBox, index: int, text="", ms=2000):
        point_at(w, text, ms)
        if index < 0:
            return
        w.showPopup()
        wait(900)
        try:
            v = w.view()
            v.setCurrentIndex(w.model().index(index, 0))
            wait(900)
        except Exception:  # noqa: BLE001
            pass
        w.hidePopup()
        w.setCurrentIndex(index)
        wait(1100)

    def choose_text(w: QComboBox, label: str, text="", ms=2000):
        i = w.findText(label)
        if i < 0:
            i = w.findData(label)
        choose(w, i, text, ms)

    def check_item(lst, label: str, on: bool, ms=1300):
        """Check / uncheck an item of a CheckList (QListWidget)."""
        items = lst.findItems(label, Qt.MatchExactly)
        if not items:
            return
        it = items[0]
        lst.scrollToItem(it)
        app.processEvents()
        r = lst.visualItemRect(it)
        gr = QRect(lst.viewport().mapToGlobal(r.topLeft()), r.size())
        glide(gr.center(), 400)
        frame_rect(gr)
        wait(ms // 2)
        it.setCheckState(Qt.Checked if on else Qt.Unchecked)
        wait(ms // 2)

    def place(d, w=None, h=None):
        """Dialog on the left of the screen, the caption panel on the right."""
        d.show()
        app.processEvents()
        ww = min(w or d.width(), scr.width() - PANEL_W - 24)
        hh = min(h or d.height(), scr.height() - 40)
        QWidget.resize(d, ww, hh)
        d.move(scr.left() + 10, scr.top() + 6)
        d.raise_()
        d.activateWindow()
        for _ in range(3):
            app.processEvents()
        wait(1200)

    def ok_button(d):
        from PyQt5.QtWidgets import QDialogButtonBox
        return d.buttons.button(QDialogButtonBox.Ok)

    def wait_jobs(text):
        say(text, 800)
        wait(800)
        while any(t.isRunning() for t in win._tasks):
            QTest.qWait(300)
        for _ in range(10):
            QTest.qWait(100)

    def reports_now():
        return [w for w in QApplication.topLevelWidgets() if isinstance(w, ReportDialog) and w.isVisible()]

    def show_report(before, per_tab_ms=3500, notes=None):
        reps = [x for x in reports_now() if id(x) not in before]
        if not reps:
            return None
        rep = reps[-1]
        QWidget.resize(rep, scr.width() - PANEL_W - 24, scr.height() - 60)
        rep.move(scr.left() + 10, scr.top() + 6)
        rep.raise_()
        tabs = rep.findChildren(QTabWidget)
        if tabs:
            tw = tabs[0]
            for i in range(tw.count()):
                tw.setCurrentIndex(i)
                bar = tw.tabBar()
                glide(bar.mapToGlobal(bar.tabRect(i).center()), 400)
                frame_rect(QRect(bar.mapToGlobal(bar.tabRect(i).topLeft()), bar.tabRect(i).size()))
                name = tw.tabText(i)
                say(f"Report tab <b>{name}</b>" + (f"<br><br>{notes[name]}" if notes and name in notes else ""),
                    per_tab_ms)
        unframe()
        return rep

    def toc_item(name):
        tree = win.toc.tree
        for i in range(tree.topLevelItemCount()):
            it = tree.topLevelItem(i)
            if it.text(0) == name:
                return tree, it
        return tree, None

    def layer(pred):
        for l in win.store.layers:
            if pred(l.name):
                return l
        return None

    def toggle(name, on: bool, text="", ms=2600):
        tree, it = toc_item(name)
        if it is None:
            return
        tree.scrollToItem(it)
        app.processEvents()
        r = tree.visualItemRect(it)
        gr = QRect(tree.viewport().mapToGlobal(r.topLeft()), r.size())
        glide(QPoint(gr.left() + 12, gr.center().y()), 500)
        frame_rect(gr)
        tree.setCurrentItem(it)
        wait(600)
        it.setCheckState(0, Qt.Checked if on else Qt.Unchecked)
        app.processEvents()
        unframe()
        if text:
            say(text, ms)
        else:
            wait(ms)

    def summary_lines(rep, keys):
        out = []
        for k, v in (rep.summary or {}).items():
            if any(s in str(k).lower() for s in keys):
                out.append(f"{k}: {v:.3f}" if isinstance(v, float) else f"{k}: {v}")
        return out

    def step(name, fn):
        try:
            fn()
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            say(f"<span style='color:#fca5a5'>Step failed: {name}</span><br>{traceback.format_exc(limit=1)}", 5000)
        unframe()

    # ============================================================================ the test
    win = MainWindow()
    win.showMaximized()
    for _ in range(5):
        app.processEvents()
    QCursor.setPos(scr.center())

    def s_intro():
        say("Start", 0, step=True)
        say("This test drives the real application.<br><br><b>Please do not touch the mouse or keyboard</b> — the "
            "pointer moves by itself. Every input is framed in red and explained here.<br><br>Workflow = the "
            "benchmark of docs/basis/10 with the <b>recommended (optimum) parameters</b> of docs/basis/11.", 7000)

    def s_open():
        say("Open the demo test case", 0, step=True)
        mb = win.menuBar()
        pm = mb.actions()[0]
        glide(mb.mapToGlobal(mb.actionGeometry(pm).center()))
        menu = pm.menu()
        menu.popup(mb.mapToGlobal(mb.actionGeometry(pm).bottomLeft()))
        wait(1000)
        chain = [menu]
        for label in ("Open demo project", AREA_NAME):
            m = chain[-1]
            act = next((x for x in m.actions() if x.text().replace("&", "") == label), None)
            if act is None:
                break
            m.setActiveAction(act)
            glide(m.mapToGlobal(m.actionGeometry(act).center()), 500)
            wait(1300)
            if act.menu() is not None:
                chain.append(act.menu())
        say("Project ▸ Open demo project ▸ <b>" + AREA_NAME + "</b><br><br>The published map is the TRUE map; "
            "the ORIGINAL map of the project has <b>four kinds of error at once</b>: Q3–Q4 cover, wrong lithology, "
            "displaced boundaries, missing faults (≈ 65 % agreement with the true map). The demo is copied to a new "
            "project folder (here a temporary folder).", 6000)
        for m in reversed(chain):
            m.hide()
        folder = Path(tempfile.mkdtemp(prefix="grs_demo_")) / f"{a.area}_test"
        win.open_demo(AREA_NAME, AREA, folder=str(folder))
        win.store.wait_loaded()
        for _ in range(5):
            app.processEvents()
        win.canvas.zoom_full()
        say("Project opened: survey points (≈ 5 000), DEM, faults and the <b>original (preliminary) geological map</b>."
            " The true map, the true faults, the field check points and four answer keys are in the project but "
            "hidden.", 4500)

    def s_layers():
        say("Show / hide layers", 0, step=True)
        toggle(SURVEY, False, "Hide the survey points to see the original geological map.")
        toggle("geology_TRUE (reference for validation)", True,
               "Show the <b>true map</b> (published USGS map) — used only for validation, never as input.", 3500)
        toggle("geology_TRUE (reference for validation)", False, "Hide it again.")
        for key, txt in (("ANSWER_KEY_1_cover_areas", "Error 1: <b>Q3–Q4 sediment cover</b> hiding the bedrock "
                                                          "contacts."),
                         ("ANSWER_KEY_2_mislabelled_polygons", "Error 2: polygons with a <b>wrong lithology</b>."),
                         ("ANSWER_KEY_3_boundary_errors", "Error 3: <b>displaced boundaries</b>."),
                         ("ANSWER_KEY_4_fault_errors", "Error 4: <b>missing faults</b> (not in the fault map).")):
            if toc_item(key)[1] is not None:
                toggle(key, True, "Answer key — " + txt, 3800)
                toggle(key, False, "", 400)
        toggle("ground_survey", False, "Hide the <b>ground survey</b> points (field observations: lithology, "
                                       "contact, fault) …", 2500)
        toggle("ground_survey", True, "… and show them again — they are evidence for the ML map.", 3000)
        toggle("field_checkpoints", True, "Show the <b>field check points</b> (25 per unit) — independent "
                                          "validation data, not used for training.", 3500)
        toggle("field_checkpoints", False, "Hide them.")

    def s_terrain():
        from gui.dialogs.terrain_dialogs import TerrainDialog
        say("DEM derivatives on the 150 m grid", 0, step=True)
        d = TerrainDialog(win)
        place(d, 700, 820)
        say("Process ▸ <b>Terrain derivatives</b>. Terrain features help to find bedrock under Q3–Q4 cover "
            "(valleys, wet low ground).", 3500)
        point_at(d.dem, "DEM: <b>dem</b>")
        want = ["Slope (°)", "Topographic position index", "Topographic wetness index", "Valley-bottom index"]
        point_at(d.which, "Derivatives used in the benchmark: <b>slope, TPI, TWI, valley-bottom index</b>.")
        for i in range(d.which.list.count()):
            t = d.which.list.item(i).text()
            on = t in want
            if (d.which.list.item(i).checkState() == Qt.Checked) != on:
                check_item(d.which.list, t, on)
        type_spin(d.tpi_r, 300.0, "TPI radius <b>300 m</b> (benchmark setting).")
        set_check(d.resample, True, "Resample the DEM first …")
        type_spin(d.cell, 150.0, "… to <b>150 m</b> = the grid of the radiometric channels (¼ of the line spacing).")
        point_at(d.cells_info, "Grid size check.")
        set_check(d.g2, False, "Sampling at survey points is not needed for the map refinement — off.")
        click(ok_button(d), "<b>Run</b>")
        wait_jobs("Computing the terrain derivatives …")
        sl = layer(lambda n: n.lower().startswith("slope"))
        if sl is not None:
            toggle(sl.name, True, "New layer: slope (150 m).")
            toggle(sl.name, False, "")

    def s_grid():
        from gui.dialogs.grid_dialog import GridDialog
        say("Kriging of K, eTh, eU", 0, step=True)
        d = GridDialog(win)
        place(d, 1160, 840)
        say("Process ▸ <b>Gridding</b>.", 2000)
        point_at(d.survey, f"Survey: <b>{SURVEY}</b>")
        point_at(d.cols, "Columns: <b>K, Th, U</b> (total count TC is not used).")
        point_at(d.spacing, "The line spacing is estimated from the survey (L); recommended cell = ¼ L.", 3500)
        type_spin(d.cell, 150.0, "Cell size: <b>150 m</b> (benchmark grid).")
        point_at(d.blank, "Blanking distance = <b>one line spacing</b> (suggested automatically).")
        choose(d.method, d.method.findData("kriging"), "Method: <b>ordinary kriging</b>.")
        if hasattr(d, "k_per_col"):
            ensure_visible(d.k_per_col)
            d.k_per_col.setChecked(True)
            point_at(d.k_per_col, "Variogram <b>fitted automatically for each channel</b>.")
        click(ok_button(d), "<b>Run</b> — kriging takes about a minute; progress in the status bar.")
        wait_jobs("Kriging K, eTh, eU …")
        for c, txt in (("K", "Potassium grid"), ("Th", "Thorium grid"), ("U", "Uranium grid")):
            if toc_item(c)[1] is not None:
                for o in ("K", "Th", "U"):
                    if o != c and toc_item(o)[1] is not None and toc_item(o)[1].checkState(0) == Qt.Checked:
                        toggle(o, False, "", 300)
                toggle(c, True, f"{txt} (150 m).", 2600)
        for o in ("Th", "U"):
            toggle(o, False, "", 300)

    def s_ratios():
        from gui.dialogs.process_dialogs import FormulaDialog
        say("Log-ratios", 0, step=True)
        for expr, mind, name in (("log10(Th/K)", 0.05, "lTh_K"), ("log10(U/Th)", 0.3, "lU_Th"),
                                 ("log10(U/K)", 0.05, "lU_K")):
            d = FormulaDialog(win)
            place(d, 720, 640)
            choose(d.target, d.target.findData("raster"), "Process ▸ <b>Ratio / formula</b> — target: raster layers.")
            type_line(d.expr, expr, f"Formula <b>{expr}</b> (log-ratios are symmetric and better for classification).")
            type_spin(d.min_den, mind, f"Minimum denominator <b>{mind}</b> — ratios of near-zero counts are unstable.")
            type_line(d.out, name, f"Output name <b>{name}</b>.")
            point_at(d.preview, "Preview of the result statistics.", 1800)
            click(ok_button(d), "<b>Compute</b>")
            wait_jobs(f"Computing {name} …")

    def s_contrast():
        from gui.dialogs.process_dialogs import EnhanceDialog
        say("Contrast enhancement (local)", 0, step=True)
        say("A <b>global</b> transfer function (stretch, equalisation) does not change the ML result — the Random "
            "Forest splits on the order of the values. <b>Local</b> contrast (value relative to its surroundings) "
            "removes the regional background and amplifies small differences between neighbouring units.", 6000)
        for ch, name in (("K", "K_ctr60"), ("Th", "Th_ctr60"), ("U", "U_ctr60")):
            d = EnhanceDialog(win)
            place(d, 1000, 760)
            choose(d.src.kind, d.src.kind.findData("raster"), "Process ▸ <b>Contrast enhancement</b> — input: "
                                                               "raster layer.")
            choose_text(d.src.raster, ch, f"Raster: <b>{ch}</b>.")
            choose(d.method, d.method.findData("contrast"), "Method: <b>contrast coefficient</b> — value / local "
                                                             "background (median).")
            type_spin(d.radius, 6000.0, "Window radius <b>6 km</b> — larger than the units, so that only the "
                                        "regional background is removed (a small window removes the unit signal "
                                        "itself: correlation 0.06 at 1.5 km, 0.32 at 6 km).", 4500)
            type_line(d.out, name, f"Output name <b>{name}</b>.")
            try:
                d.update_preview()
            except Exception:  # noqa: BLE001
                pass
            point_at(d.canvas, "Preview: the transfer of the values, before / after.", 3500)
            click(ok_button(d), "<b>Create</b>")
            wait_jobs(f"Computing {name} …")
        say("The local-contrast grids now go through the <b>correlation test</b> of the ML dialog like any other "
            "grid.", 3500)

    gm = {}

    def s_geomap():
        from gui.dialogs.geomap_dialog import GeoMapDialog
        say("ML map refinement — recommended settings", 0, step=True)
        d = GeoMapDialog(win)
        place(d, 960, 840)
        say("Analysis ▸ <b>ML geological map generation</b>.", 2200)
        choose_text(d.geology, "geology_original", "Original (preliminary) geological map: <b>geology_original</b> "
                                                   "(never the true map).")
        i = d.field.findData(UFIELD)
        choose(d.field, i, f"Unit field: <b>{UFIELD}</b>.")
        point_at(d.unit_info, "Units and polygons of the original map.")
        point_at(d.cover, "Cover units (Q3–Q4 sediments) <b>detected by name</b>: not used as rock classes — the "
                          "bedrock below them is predicted from the survey.", 4000)
        point_at(d.faults, "Fault traces: <b>faults</b> (picked automatically).")
        point_at(d.ground, "Ground survey points: <b>ground_survey</b> — field observations fix the observed unit, "
                           "open the original map where it is contradicted and add fault segments.", 4000)
        set_check(d.f_feat, True, "Faults as a <b>capped distance feature</b> (a graded buffer — no fixed "
                                  "binary buffer).")
        set_check(d.f_barrier, True, "Faults as <b>barriers</b> of the MRF smoothing (contacts may be offset "
                                     "across a fault).")
        point_at(d.f_buf, "Fault tolerance: <b>auto</b> (= inner buffer; distance capped at max(1 km, 4 × tol.)).")
        point_at(d.features, "Feature rasters: <b>K, Th, U, 3 log-ratios, DEM, slope, TPI, TWI, valley</b> — "
                             "all checked automatically.", 3500)
        click(d.rel_btn, "<b>Test correlation with the original map</b>: how strongly every grid is related to the "
                         "mapped units (ε², mutual information, accuracy over chance).", 2500)
        point_at(d.rel_table, "Correlation table — grids at the top are related to the units; grids with low ε² "
                              "would lower the accuracy.", 6000)
        type_spin(d.rel_min, 0.05, "Threshold ε² ≥ <b>0.05</b> …")
        click(d.rel_apply, "… <b>Check grids with ε² ≥ 0.05</b> (any grid can still be ticked by hand).", 2500)
        point_at(d.features, "The evidence layers chosen for the ML model.", 3000)
        point_at(d.grid_info, "The first checked raster defines the grid: 150 m.")
        point_at(d.scale, "Legacy map scale: <b>unknown</b> → the inner buffer is ½ line spacing.")
        btn = next(b for b in d.findChildren(QPushButton) if b.text() == "Recommended settings")
        click(btn, "Press <b>Recommended settings</b> — the optimum of the benchmark (docs/basis/11).", 3000)
        choose(d.model, d.model.findData("rf"), "Classifier: <b>Random Forest</b>.")
        type_spin(d.trees, 300, "Trees: <b>300</b>.")
        point_at(d.texture, "Texture features: <b>none</b>.")
        point_at(d.context, "Spatial context features: <b>none</b> (−1 to −2 points on gridded line data).")
        point_at(d.buffer, "Inner buffer: <b>auto</b>.")
        choose(d.fusion, d.fusion.findData("constrained"), "Strategy: <b>constrained relabelling</b>.")
        set_check(d.evidence, True, "<b>Original map as evidence</b> — trained on displaced copies; best variant in "
                                    "every test case.", 3500)
        set_check(d.calib, True, "Calibrated threshold: <b>on</b> …")
        type_spin(d.precision, 0.90, "… target precision <b>0.90</b>.")
        point_at(d.cand, "Candidate radius: <b>auto</b> (contacts move, units do not jump).")
        type_spin(d.pairlr, 5.0, "Pairwise evidence gate: <b>LR ≥ 5</b>.")
        set_check(d.aoa, True, "Area of applicability: <b>on</b>.")
        set_check(d.audit, True, "Polygon audit: <b>on</b> (suspect polygons are reported) …")
        set_check(d.audit_apply, False, "… <b>report only</b> — automatic relabelling is not reliable enough.")
        type_spin(d.mrf, 1.0, "MRF regularisation <b>β = 1</b>.")
        point_at(d.minw, "<b>Minimum change width: auto = 1.25 × line spacing</b> — the most effective accuracy "
                         "safeguard (reverts slivers caused by gridding smear).", 4000)
        point_at(d.mmu, "Minimum mapping unit: <b>auto</b>.")
        point_at(d.simplify, "Simplify tolerance: <b>auto = 1 cell</b>.")
        point_at(d.csmooth, "<b>Contact smoothing: auto = 2 cells</b> — the contacts follow their regional course "
                            "(Process ▸ Smooth geological contacts tries other lengths).", 3500)
        point_at(d.auto_info, "Resulting automatic values.", 3000)
        before = set(map(id, reports_now()))
        click(ok_button(d), "<b>Run</b> — training, prediction, audit and clean-up take 1–3 minutes.")
        wait_jobs("ML map refinement running … (progress in the status bar)")
        gm["report_before"] = before

    def s_result():
        say("Result layers and report", 0, step=True)
        rep = show_report(gm.get("report_before", set()), 3800, notes={
            "Summary": "Cross-validated accuracy, changed cells, cover resolved …"})
        if rep is not None:
            say("Close the report.", 1500)
            rep.close()
        g = layer(lambda n: n.endswith("_geomap"))
        orig = "geology_original"
        for l in list(win.store.layers):                     # start from a clean view
            it = toc_item(l.name)[1]
            if it is not None and it.checkState(0) == Qt.Checked and l.name != orig:
                it.setCheckState(0, Qt.Unchecked)
        app.processEvents()
        toggle(orig, True, "The <b>original map</b> …", 3000)
        if g is not None:
            toggle(g.name, True, "… and the <b>refined map</b> (polygons).", 3500)
            toggle(orig, False, "Original hidden: only the refined map.", 3000)
        ch = layer(lambda n: n.endswith("_changed"))
        if ch is not None:
            toggle(ch.name, True, "<b>changed</b>: cells relabelled by the refinement (orange).", 3500)
            for key in ("ANSWER_KEY_1_cover_areas", "ANSWER_KEY_2_mislabelled_polygons",
                        "ANSWER_KEY_3_boundary_errors"):
                if toc_item(key)[1] is not None:
                    toggle(key, True, f"Compare the changes with <b>{key[11:]}</b> (where the original map was "
                                      "wrong).", 3800)
                    toggle(key, False, "", 400)
            toggle(ch.name, False, "")
        en = layer(lambda n: n.endswith("_entropy"))
        if en is not None:
            toggle(en.name, True, "<b>entropy</b>: uncertainty — bright = uncertain, check in the field.", 3500)
            toggle(en.name, False, "")
        rf = layer(lambda n: n.endswith("_faults") and not n.startswith("faults"))
        if rf is not None:
            toggle(rf.name, True, "<b>Refined faults</b>: original faults (black), faults relocated onto the "
                                  "observed position of ground-survey fault points (orange) and faults added from "
                                  "the ground survey (red).", 4500)
        sp = layer(lambda n: n.endswith("_suspect_polygons"))
        if sp is not None:
            toggle(sp.name, True, "<b>suspect_polygons</b> (magenta): ranked areas whose recorded unit does not fit "
                                  "the survey — field-check them, most suspect first.", 4000)
            toggle(sp.name, False, "")
        if g is not None:
            toggle("geology_TRUE (reference for validation)", True, "The <b>true map</b> for comparison …", 3500)
            toggle("geology_TRUE (reference for validation)", False, "… and back to the refined map.", 2500)


    def map_point(x, y):
        """Global screen position of map coordinates (x, y)."""
        cv = win.canvas
        px, py = cv.ax.transData.transform((x, y))
        dpr = cv._dpr() if hasattr(cv, "_dpr") else 1.0
        return cv.mapToGlobal(QPoint(int(px / dpr), int(cv.height() - py / dpr)))

    def fault_focus():
        """A relocated / added fault of the refined fault map (or any fault) and a view around it."""
        rf = layer(lambda n: n.endswith("_faults") and not n.startswith("faults"))
        if rf is None or not len(rf.gdf):
            return None, None
        g = rf.gdf
        sel = g[g["status"] != "original"] if "status" in g.columns else g
        row = (sel if len(sel) else g).iloc[0]
        return rf, row

    def s_faults():
        say("Refined faults and faults as contacts", 0, step=True)
        rf, row = fault_focus()
        if rf is None:
            say("No refined faults in this run.", 2500)
            return
        gml = layer(lambda n: n.endswith("_geomap"))
        for l in win.store.layers:
            it = toc_item(l.name)[1]
            if it is not None:
                it.setCheckState(0, Qt.Checked if l in (rf, gml) else Qt.Unchecked)
        app.processEvents()
        state["view"] = (win.canvas.ax.get_xlim(), win.canvas.ax.get_ylim())
        x0, y0, x1, y1 = row.geometry.bounds
        pad = max(2000.0, 0.6 * max(x1 - x0, y1 - y0))
        win.canvas.set_extent(x0 - pad, y0 - pad, x1 + pad, y1 + pad)
        app.processEvents()
        c = row.geometry.interpolate(0.5, normalized=True)
        glide(map_point(c.x, c.y), 800)
        say(f"Zoom to a fault with status <b>{row.get('status', 'original')}</b>: its position comes from the ground "
            "survey (orange = relocated onto the observed fault points, red = added).", 5000)
        say("Where a fault separates two units, the <b>contact follows the fault trace</b> exactly — the refined map "
            "and the refined faults match (rebuilt contacts and relocated / added faults).", 5500)

    def s_identify():
        from PyQt5.QtWidgets import QToolBar
        say("Identify tool", 0, step=True)
        btn = None
        for tb in win.findChildren(QToolBar):
            w = tb.widgetForAction(win.a_ident)
            if w is not None and w.isVisible():
                btn = w
                break
        if btn is not None:
            click(btn, "Toolbar: <b>Identify</b>.", 2000)
        else:
            win.canvas.set_mode("identify")
        rf, row = fault_focus()
        if row is not None:
            c = row.geometry.interpolate(0.5, normalized=True)
            x, y = c.x, c.y
        else:
            gml = layer(lambda n: n.endswith("_geomap"))
            pt = gml.gdf.geometry.iloc[0].representative_point()
            x, y = pt.x, pt.y
        glide(map_point(x, y), 700)
        say("Click on the map …", 1200)
        win.identify(x, y)
        say("… the feature of the <b>topmost identifiable vector layer</b> flashes once and stays highlighted "
            "(thin yellow outline); its attributes are listed on the right.", 5000)
        d = win.identify_dlg
        if d is not None:
            t = d.tree
            target = None
            for i in range(t.topLevelItemCount()):
                it = t.topLevelItem(i)
                if it.text(0).endswith("_geomap"):
                    target = it
                    break
            if target is not None:
                r = t.visualItemRect(target)
                gr = QRect(t.viewport().mapToGlobal(r.topLeft()), r.size())
                glide(gr.center(), 600)
                frame_rect(gr)
                t.setCurrentItem(target)
                unframe()
                say("Select another layer in the list: <b>its</b> feature flashes — here the refined-map polygon "
                    "under the cursor.", 5000)
            d.close()
        win.canvas.set_mode("pan")
        wait(800)

    def s_smooth():
        from gui.dialogs.smooth_dialog import SmoothContactsDialog
        say("Smooth geological contacts", 0, step=True)
        gml = layer(lambda n: n.endswith("_geomap"))
        if gml is None:
            say("No refined map — skipped.", 2000)
            return
        d = SmoothContactsDialog(win)
        place(d, 640, 420)
        say("Process ▸ <b>Smooth geological contacts</b> — re-smooth a finished map with another length.", 3000)
        choose_text(d.layer, gml.name, f"Polygon map: <b>{gml.name}</b> (smoothed with 2 cells = 300 m).")
        type_spin(d.length, 600.0, "Smoothing length <b>600 m</b> — smoother contacts.")
        rf, _row = fault_focus()
        if rf is not None:
            choose_text(d.faults, rf.name, f"Faults: <b>{rf.name}</b> — contacts formed by a fault are snapped to "
                                           "the fault trace.")
        choose(d.field, d.field.findData("unit"), "Unit field: <b>unit</b>.")
        click(ok_button(d), "<b>Smooth</b>")
        wait_jobs("Smoothing the contacts …")
        new = layer(lambda n: n.startswith(gml.name + "_smooth600m"))
        if new is not None:
            toggle(gml.name, False, "", 300)
            toggle(new.name, True, "Contacts smoothed with <b>600 m</b> …", 4000)
            toggle(new.name, False, "", 300)
            toggle(gml.name, True, "… and the run's own <b>300 m</b> — choose the length that looks geologically "
                                   "right.", 4000)
        if state.get("view"):
            (xa, xb), (ya, yb) = state["view"]
            win.canvas.set_extent(xa, ya, xb, yb, margin=0.0)
        else:
            win.canvas.zoom_full()
        app.processEvents()

    def s_validate():
        from gui.dialogs.validation_dialog import ValidationDialog
        say("Validation", 0, step=True)
        g = layer(lambda n: n.endswith("_geomap"))
        if g is None:
            say("No refined map — validation skipped.", 3000)
            return
        d = ValidationDialog(win)
        place(d, 680, 560)
        say("Validation ▸ <b>Validate a geological map</b> — against the independent field check points.", 2500)
        choose_text(d.pts, "field_checkpoints", "Check points: <b>field_checkpoints</b>.")
        choose(d.pts_field, d.pts_field.findData("lithology"), "Observed unit: <b>lithology</b>.")
        choose_text(d.map_a, g.name, "Map A: the <b>refined map</b> …")
        choose(d.map_a_field, d.map_a_field.findData("unit"), "… field <b>unit</b>.")
        choose_text(d.map_b, "geology_original", "Map B: the <b>original map</b> …")
        choose(d.map_b_field, d.map_b_field.findData(UFIELD), f"… field <b>{UFIELD}</b>.")
        before = set(map(id, reports_now()))
        click(ok_button(d), "<b>Validate</b>")
        wait_jobs("Validating …")
        rep = show_report(before, 3500)
        if rep is not None:
            results.extend(summary_lines(rep, ("overall", "kappa", "mcnemar p")))
            rep.close()
        for a_name, a_field, label in (("geology_original", UFIELD, "original"), (g.name, "unit", "refined")):
            d = ValidationDialog(win)
            place(d, 680, 560)
            d.tabs.setCurrentIndex(1)
            bar = d.tabs.tabBar()
            glide(bar.mapToGlobal(bar.tabRect(1).center()))
            say(f"Tab <b>Map comparison</b>: the <b>{label}</b> map against the <b>true map</b>.", 2500)
            choose_text(d.cmp_a, a_name, f"Map to evaluate: <b>{a_name}</b>")
            choose(d.cmp_a_field, d.cmp_a_field.findData(a_field), f"Unit field <b>{a_field}</b>")
            choose_text(d.cmp_b, "geology_TRUE (reference for validation)", "Reference: the <b>true map</b>.")
            choose(d.cmp_b_field, d.cmp_b_field.findData(UFIELD), f"Reference field <b>{UFIELD}</b>.")
            type_spin(d.cell, 150.0, "Comparison cell <b>150 m</b>.")
            before = set(map(id, reports_now()))
            click(ok_button(d), "<b>Validate</b>")
            wait_jobs("Comparing with the true map …")
            rep = show_report(before, 2800)
            if rep is not None:
                results.extend(f"{label} vs true — {s}" for s in summary_lines(rep, ("overall",)))
                rep.close()

    for name, fn in (("intro", s_intro), ("open", s_open), ("layers", s_layers), ("terrain", s_terrain),
                     ("grid", s_grid), ("ratios", s_ratios), ("contrast", s_contrast), ("geomap", s_geomap), ("result", s_result),
                     ("faults", s_faults), ("identify", s_identify), ("smooth", s_smooth), ("validate", s_validate)):
        step(name, fn)
        if name == "open" and not win.store.layers:
            break

    unframe()
    for r in results:
        print("RESULT", r)
    say("Finished", 0, step=True)
    txt = "<br>".join(results[:12]) if results else "(see the reports in the project's results folder)"
    say(f"{txt}<br><br>" + ("The application closes in a few seconds." if a.close else
                            "The application stays open — you can explore the layers now. Close it when done "
                            "(the project is a temporary copy)."), 100)
    win.store.dirty = False
    if a.report:
        import datetime
        if os.path.dirname(a.report):
            os.makedirs(os.path.dirname(a.report), exist_ok=True)
        with open(a.report, "a", encoding="utf-8") as fh:
            fh.write(f"\n== {AREA_NAME}  ({datetime.datetime.now():%Y-%m-%d %H:%M})\n")
            for r in results:
                fh.write(f"   {r}\n")
    if a.close:
        wait(8000)
        win.close()
        app.quit()
        return
    app.exec_()


if __name__ == "__main__":
    main()
