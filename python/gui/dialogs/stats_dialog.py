"""Statistics of survey channels: summary table, histogram / Q-Q / box plots, grouped by line or geological unit."""
from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (QCheckBox, QComboBox, QDialog, QFileDialog, QHBoxLayout, QLabel, QPushButton,
                             QSpinBox, QTabWidget, QVBoxLayout, QWidget)

from gamma import stats as st
from gui import theme
from gui.widgets import CheckList, fit_to_screen, make_table
from i18n import tr


class StatisticsDialog(QDialog):
    NON_MODAL = True

    def __init__(self, win, layer):
        super().__init__(win)
        self.win, self.layer = win, layer
        self.setWindowTitle(tr("Statistics — {name}", name=layer.name))
        self.setWindowFlag(Qt.WindowMaximizeButtonHint, True)
        lay = QVBoxLayout(self)
        top = QHBoxLayout()
        self.cols = CheckList(layer.numeric_columns(), layer.channels(), height=90)
        top.addWidget(self.cols, 2)
        opts = QVBoxLayout()
        self.group = QComboBox()
        self.group.addItem(tr("— whole survey —"), None)
        for c in layer.gdf.columns:
            if c in ("geometry",) or (pd.api.types.is_numeric_dtype(layer.gdf[c]) and c != "line"):
                continue
            self.group.addItem(c, c)
        gl = QHBoxLayout()
        gl.addWidget(QLabel(tr("Group by")))
        gl.addWidget(self.group, 1)
        opts.addLayout(gl)
        pl = QHBoxLayout()
        self.plot_col = QComboBox()
        self.plot_col.addItems(layer.numeric_columns())
        if layer.channels():
            self.plot_col.setCurrentText(layer.channels()[-1])
        self.bins = QSpinBox()
        self.bins.setRange(5, 500)
        self.bins.setValue(60)
        self.log = QCheckBox(tr("log10"))
        pl.addWidget(QLabel(tr("Plot")))
        pl.addWidget(self.plot_col, 1)
        pl.addWidget(QLabel(tr("bins")))
        pl.addWidget(self.bins)
        pl.addWidget(self.log)
        opts.addLayout(pl)
        b = QPushButton(theme.icon("mdi6.refresh"), tr("Update"))
        b.setProperty("primary", True)
        b.clicked.connect(self.update_all)
        opts.addWidget(b)
        top.addLayout(opts, 1)
        lay.addLayout(top)

        self.tabs = QTabWidget()
        self.table_holder = QWidget()
        QVBoxLayout(self.table_holder).setContentsMargins(0, 0, 0, 0)
        self.tabs.addTab(self.table_holder, tr("Summary"))
        self.group_holder = QWidget()
        QVBoxLayout(self.group_holder).setContentsMargins(0, 0, 0, 0)
        self.tabs.addTab(self.group_holder, tr("By group"))
        self.fig = Figure(facecolor=theme.PANEL)
        self.canvas = FigureCanvasQTAgg(self.fig)
        w = QWidget()
        wl = QVBoxLayout(w)
        wl.addWidget(NavigationToolbar2QT(self.canvas, w))
        wl.addWidget(self.canvas, 1)
        self.tabs.addTab(w, tr("Histogram / Q-Q / box plot"))
        lay.addWidget(self.tabs, 1)
        row = QHBoxLayout()
        row.addStretch(1)
        exp = QPushButton(theme.icon("mdi6.file-delimited-outline"), tr("Export tables (CSV)…"))
        exp.clicked.connect(self.export)
        row.addWidget(exp)
        close = QPushButton(tr("Close"))
        close.clicked.connect(self.close)
        row.addWidget(close)
        lay.addLayout(row)
        for wdg in (self.plot_col, self.group):
            wdg.currentIndexChanged.connect(lambda _i: self.update_all())
        self.log.toggled.connect(lambda _c: self.update_plots())
        self.bins.valueChanged.connect(lambda _v: self.update_plots())
        fit_to_screen(self, 1150, 780)
        self.update_all()

    def _set_table(self, holder, df):
        l = holder.layout()
        while l.count():
            it = l.takeAt(0)
            if it.widget():
                it.widget().deleteLater()
        l.addWidget(make_table(df, float_fmt="{:.4g}"))

    def update_all(self):
        df = self.layer.frame()
        cols = self.cols.checked() or self.layer.channels()
        self.summary = st.summary_table(df, cols)
        self._set_table(self.table_holder, self.summary)
        g = self.group.currentData()
        c = self.plot_col.currentText()
        self.grouped = st.grouped_table(df, c, g) if g and c else pd.DataFrame()
        self._set_table(self.group_holder, self.grouped if len(self.grouped) else
                        pd.DataFrame({tr("info"): [tr("Choose a 'Group by' column (line, geological unit …).")]}))
        self.update_plots()

    def update_plots(self):
        df = self.layer.frame()
        c = self.plot_col.currentText()
        self.fig.clear()
        if not c or c not in df:
            self.canvas.draw_idle()
            return
        v = df[c].to_numpy(float)
        v = v[np.isfinite(v)]
        log = self.log.isChecked()
        if log:
            v = np.log10(v[v > 0])
        g = self.group.currentData()
        ax1, ax2, ax3 = self.fig.subplots(1, 3, gridspec_kw=dict(width_ratios=[2, 1.2, 2]))
        ax1.hist(v, bins=self.bins.value(), color=theme.ACCENT, alpha=0.85)
        if v.size:
            for q, ls in ((np.median(v), "-"), (np.percentile(v, 25), ":"), (np.percentile(v, 75), ":")):
                ax1.axvline(q, color=theme.WARN, ls=ls, lw=1)
        ax1.set_title(f"{'log10 ' if log else ''}{c}  (n = {v.size:,})")
        qx, qy = st.qq_points(df[c], log=log)
        ax2.plot(qx, qy, ".", ms=2, color=theme.ACCENT)
        if qy.size > 2:
            a, b = np.polyfit(qx, qy, 1)
            ax2.plot(qx, a * qx + b, color=theme.BAD, lw=1)
        ax2.set_title(tr("Normal Q-Q"))
        ax2.set_xlabel(tr("theoretical quantile"))
        if g:
            groups = [(k, gg[c].to_numpy(float)) for k, gg in df.groupby(g, sort=True)]
            groups = [(k, x[np.isfinite(x)]) for k, x in groups]
            if log:
                groups = [(k, np.log10(x[x > 0])) for k, x in groups]
            groups = [(k, x) for k, x in groups if x.size][:40]
            if groups:
                ax3.boxplot([x for _k, x in groups], vert=False, showfliers=False)
                ax3.set_yticks(range(1, len(groups) + 1))
                ax3.set_yticklabels([str(k)[:28] for k, _x in groups], fontsize=7)
            ax3.set_title(tr("{c} by {g}", c=c, g=g))
        else:
            ax3.boxplot([v], vert=False, showfliers=True, flierprops=dict(markersize=2))
            ax3.set_title(tr("Box plot (whiskers 1.5 IQR)"))
        self.fig.tight_layout()
        self.canvas.draw_idle()

    def export(self):
        from PyQt5.QtWidgets import QFileDialog as FD
        d = FD.getExistingDirectory(self, tr("Export statistics"), self.win.project_folder() or "")
        if not d:
            return
        import os
        self.summary.to_csv(os.path.join(d, f"stats_{self.layer.name}.csv"), index=False)
        if len(self.grouped):
            self.grouped.to_csv(os.path.join(d, f"stats_{self.layer.name}_by_{self.group.currentData()}.csv"),
                                index=False)
        self.fig.savefig(os.path.join(d, f"stats_{self.layer.name}_{self.plot_col.currentText()}.png"), dpi=150)
