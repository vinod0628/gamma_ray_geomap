"""Profile viewer: 2-D graphs of survey channels along each prospect / flight line, linked to the map."""
from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (QCheckBox, QComboBox, QDialog, QHBoxLayout, QLabel, QListWidget, QListWidgetItem,
                             QPushButton, QSplitter, QVBoxLayout, QWidget)

from gamma import survey as sv
from gui import theme
from gui.widgets import fit_to_screen
from i18n import tr

X_AXES = {"distance": "Distance along line", "x": "X", "y": "Y", "number": "Point number"}


class ProfileDialog(QDialog):
    def __init__(self, win, layer):
        super().__init__(win)
        self.win, self.layer = win, layer
        self.setWindowTitle(tr("Profiles — {name}", name=layer.name))
        self.setWindowFlag(Qt.WindowMaximizeButtonHint, True)
        self._cur = None                        # current line table
        lay = QVBoxLayout(self)
        top = QHBoxLayout()
        self.prev = QPushButton(theme.icon("mdi6.chevron-left"), "")
        self.next = QPushButton(theme.icon("mdi6.chevron-right"), "")
        self.prev.setToolTip(tr("Previous line (Page Up)"))
        self.next.setToolTip(tr("Next line (Page Down)"))
        self.line = QComboBox()
        self.line.setMinimumWidth(160)
        self.xaxis = QComboBox()
        for k, v in X_AXES.items():
            self.xaxis.addItem(tr(v), k)
        self.logy = QCheckBox(tr("Log Y"))
        self.flags = QCheckBox(tr("Mark outliers"))
        self.flags.setChecked(True)
        self.raw = QCheckBox(tr("Show original values"))
        self.raw.setToolTip(tr("Overlay <channel>_orig (values before outlier treatment) in grey"))
        self.raw.setChecked(True)
        self.info = QLabel()
        self.info.setObjectName("hint")
        for w in (QLabel(tr("Line")), self.prev, self.line, self.next, QLabel(tr("X axis")), self.xaxis, self.logy,
                  self.flags, self.raw):
            top.addWidget(w)
        top.addStretch(1)
        lay.addLayout(top)

        split = QSplitter(Qt.Horizontal)
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.addWidget(QLabel(tr("Channels")))
        self.cols = QListWidget()
        ll.addWidget(self.cols, 1)
        split.addWidget(left)
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        self.fig = Figure(facecolor=theme.PANEL)
        self.canvas = FigureCanvasQTAgg(self.fig)
        rl.addWidget(NavigationToolbar2QT(self.canvas, right))
        rl.addWidget(self.canvas, 1)
        rl.addWidget(self.info)
        split.addWidget(right)
        split.setStretchFactor(1, 4)
        split.setSizes([170, 900])
        lay.addWidget(split, 1)

        self._fill()
        self.prev.clicked.connect(lambda: self.step(-1))
        self.next.clicked.connect(lambda: self.step(1))
        self.line.currentIndexChanged.connect(lambda _i: self.plot())
        self.xaxis.currentIndexChanged.connect(lambda _i: self.plot())
        for cb in (self.logy, self.flags, self.raw):
            cb.toggled.connect(lambda _c: self.plot())
        self.cols.itemChanged.connect(lambda _i: self.plot())
        self.canvas.mpl_connect("button_press_event", self._click)
        win.store.layer_changed.connect(self._layer_changed)
        fit_to_screen(self, 1200, 760)
        self.plot()

    # ------------------------------------------------------------------ data
    def _fill(self):
        cur = self.line.currentText()
        self.line.blockSignals(True)
        self.line.clear()
        self.line.addItems(sv.line_ids(self.layer.gdf))
        if cur:
            i = self.line.findText(cur)
            if i >= 0:
                self.line.setCurrentIndex(i)
        self.line.blockSignals(False)
        checked = {self.cols.item(i).text() for i in range(self.cols.count())
                   if self.cols.item(i).checkState() == Qt.Checked} or set(self.layer.channels())
        self.cols.blockSignals(True)
        self.cols.clear()
        skip = {"number"}
        for c in self.layer.numeric_columns():
            if c in skip or c.endswith("_orig") or c.startswith("out_"):
                continue
            it = QListWidgetItem(c)
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            it.setCheckState(Qt.Checked if c in checked else Qt.Unchecked)
            self.cols.addItem(it)
        self.cols.blockSignals(False)

    def _layer_changed(self, layer):
        if layer is self.layer and self.isVisible():
            self._fill()
            self.plot()

    def keyPressEvent(self, ev):
        if ev.key() == Qt.Key_PageDown:
            return self.step(1)
        if ev.key() == Qt.Key_PageUp:
            return self.step(-1)
        super().keyPressEvent(ev)

    def step(self, d):
        i = self.line.currentIndex() + d
        if 0 <= i < self.line.count():
            self.line.setCurrentIndex(i)

    def channels(self):
        return [self.cols.item(i).text() for i in range(self.cols.count())
                if self.cols.item(i).checkState() == Qt.Checked]

    # ------------------------------------------------------------------ plot
    def plot(self):
        self.fig.clear()
        lid = self.line.currentText()
        gdf = self.layer.gdf
        if not lid or "line" not in gdf:
            self.canvas.draw_idle()
            return
        g = pd.DataFrame(gdf.loc[gdf["line"].astype(str) == lid].drop(columns=gdf.geometry.name))
        g = g.loc[sv.order_along_line(g)]
        xy = g[["x", "y"]].to_numpy(float)
        dist = sv.distance_along(xy)
        xmode = self.xaxis.currentData()
        xv = {"distance": dist, "x": xy[:, 0], "y": xy[:, 1]}.get(xmode, g["number"].to_numpy(float))
        g = g.assign(_x=xv, _d=dist)
        self._cur = g
        chans = self.channels()
        if not chans:
            self.canvas.draw_idle()
            return
        axes = self.fig.subplots(len(chans), 1, sharex=True, squeeze=False)[:, 0]
        colors = theme.SERIES
        for i, (ax, c) in enumerate(zip(axes, chans)):
            y = g[c].to_numpy(float)
            if self.raw.isChecked() and f"{c}_orig" in g:
                ax.plot(xv, g[f"{c}_orig"].to_numpy(float), color=theme.MUTED, lw=0.8, alpha=0.7)
            ax.plot(xv, y, color=colors[i % len(colors)], lw=1.1)
            if self.flags.isChecked() and f"out_{c}" in g:
                m = g[f"out_{c}"].to_numpy() == 1
                if m.any():
                    yy = g[f"{c}_orig"].to_numpy(float)[m] if f"{c}_orig" in g else y[m]
                    ax.plot(xv[m], yy, "x", color=theme.BAD, ms=6, mew=1.5)
            if self.logy.isChecked() and np.nanmin(y) > 0:
                ax.set_yscale("log")
            unit = sv.UNITS.get(c, "")
            ax.set_ylabel(f"{c}\n{unit}" if unit else c, fontsize=8)
            ax.tick_params(labelsize=7)
            ax.grid(True, alpha=0.5)
        axes[-1].set_xlabel(tr(X_AXES[xmode]) + (" (m)" if xmode == "distance" else ""))
        self.fig.suptitle(tr("Line {line} — {n} points, {km:.2f} km", line=lid, n=len(g), km=dist[-1] / 1000
                             if len(dist) else 0), fontsize=10)
        self.fig.tight_layout()
        self.canvas.draw_idle()
        self.win.canvas.set_highlight(xy)
        self.info.setText(tr("Click a graph to locate the point on the map. Page Up / Page Down: previous / next line."))

    def _click(self, ev):
        if ev.inaxes is None or ev.xdata is None or self._cur is None or not len(self._cur):
            return
        g = self._cur
        i = int(np.nanargmin(np.abs(g["_x"].to_numpy(float) - ev.xdata)))
        row = g.iloc[i]
        self.win.canvas.set_highlight(g[["x", "y"]].to_numpy(float), points=np.array([[row["x"], row["y"]]]))
        vals = "  ".join(f"{c}={row[c]:.4g}" for c in self.channels() if c in row and np.isfinite(row[c]))
        self.info.setText(tr("Point {n} at {d:.0f} m: X {x:,.1f}  Y {y:,.1f}   {vals}", n=row["number"], d=row["_d"],
                             x=row["x"], y=row["y"], vals=vals))

    def closeEvent(self, ev):
        try:
            self.win.canvas.set_highlight(None)
            self.win.store.layer_changed.disconnect(self._layer_changed)
        except Exception:  # noqa: BLE001
            pass
        super().closeEvent(ev)
