"""Outlier detection and treatment for survey channels (preview with histogram + fences before applying)."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from PyQt5.QtWidgets import QCheckBox, QFormLayout, QGroupBox, QHBoxLayout, QPushButton

from gamma import stats as st
from gui import theme
from gui.widgets import BaseDialog, CheckList, MplWidget, combo, hint, ispin, make_table, spin
from i18n import tr

log = logging.getLogger("gamma")

METHODS = {"mad": "Robust z (median ± t·1.4826·MAD)", "iqr": "Tukey fences (Q1/Q3 ± k·IQR)",
           "sigma": "Mean ± t·σ", "percentile": "Outside percentiles [lo, hi]",
           "hampel": "Hampel filter along lines (spikes)", "range": "Outside a valid range [lo, hi]"}
ACTIONS = {"flag": "Flag only (column out_<channel>)", "nan": "Set value to missing (keep the point)",
           "interp": "Interpolate from neighbours along the line", "median": "Replace by the moving median (line)",
           "clip": "Clip to the fence (winsorise)", "median_all": "Replace by the global median",
           "remove": "Remove the whole point"}
DEFAULT_T = {"mad": 3.5, "iqr": 1.5, "sigma": 3.0, "hampel": 3.0, "percentile": 0, "range": 0}


class OutlierDialog(BaseDialog):
    def __init__(self, win, layer):
        super().__init__(tr("Outlier treatment — {name}", name=layer.name),
                         tr("Detect outliers per channel, preview, then remove or replace them. Original values are kept "
                            "in <channel>_orig and can be restored."), win, ok_text=tr("Apply"))
        self.win, self.layer = win, layer
        self.cols = CheckList(layer.numeric_columns(), [c for c in ("U", "Th", "K") if c in layer.gdf], height=110)
        self.body.addWidget(self.cols)
        g = QGroupBox(tr("Detection"))
        f = QFormLayout(g)
        self.method = combo(METHODS, "mad")
        self.t = spin(3.5, 0, 100, 2, 0.5)
        self.lo = spin(0.5, -1e9, 1e9, 3)
        self.hi = spin(99.5, -1e9, 1e9, 3)
        self.window = ispin(5, 1, 200, tr(" points each side"))
        self.log = QCheckBox(tr("on log10 values (positively skewed concentrations)"))
        self.per_line = QCheckBox(tr("fences per survey line"))
        f.addRow(tr("Method"), self.method)
        f.addRow(tr("Threshold t / k"), self.t)
        f.addRow(tr("Lower (percentile / value)"), self.lo)
        f.addRow(tr("Upper (percentile / value)"), self.hi)
        f.addRow(tr("Hampel window"), self.window)
        f.addRow("", self.log)
        f.addRow("", self.per_line)
        self.body.addWidget(g)
        g2 = QGroupBox(tr("Treatment"))
        f2 = QFormLayout(g2)
        self.action = combo(ACTIONS, "interp")
        f2.addRow(tr("Action"), self.action)
        self.body.addWidget(g2)
        row = QHBoxLayout()
        b = QPushButton(theme.icon("mdi6.magnify"), tr("Preview"))
        b.clicked.connect(self.preview)
        r = QPushButton(theme.icon("mdi6.restore"), tr("Restore original values of checked channels"))
        r.clicked.connect(self.restore)
        row.addWidget(b)
        row.addWidget(r)
        row.addStretch(1)
        self.body.addLayout(row)
        self.plot = MplWidget(7, 2.6)
        self.plot.setMinimumHeight(220)
        self.body.addWidget(self.plot)
        self.table_box = QHBoxLayout()
        self.body.addLayout(self.table_box)
        self.note = hint("")
        self.body.addWidget(self.note)
        self.method.currentIndexChanged.connect(self._method_changed)
        self._method_changed()
        self.resize(760, 900)

    def _method_changed(self, *_):
        m = self.method.currentData()
        self.t.setEnabled(m in ("mad", "iqr", "sigma", "hampel"))
        self.t.setValue(DEFAULT_T.get(m, self.t.value()) or self.t.value())
        self.lo.setEnabled(m in ("percentile", "range"))
        self.hi.setEnabled(m in ("percentile", "range"))
        self.window.setEnabled(m == "hampel")
        if m == "range":
            self.lo.setValue(0.0)
            self.hi.setValue(1e6)
        elif m == "percentile":
            self.lo.setValue(0.5)
            self.hi.setValue(99.5)

    def _detect(self, df, c):
        m = self.method.currentData()
        lo = self.lo.value() if m in ("percentile", "range") else None
        hi = self.hi.value() if m in ("percentile", "range") else None
        return st.detect(df, c, m, self.t.value(), log=self.log.isChecked(), lo=lo, hi=hi,
                         window=self.window.value(), per_line=self.per_line.isChecked())

    def preview(self):
        df = self.layer.frame()
        cols = self.cols.checked()
        rows = []
        fig = self.plot.fig
        fig.clear()
        axes = fig.subplots(1, max(1, min(len(cols), 4)), squeeze=False)[0]
        for i, c in enumerate(cols):
            mask, info = self._detect(df, c)
            v = df[c].to_numpy(float)
            rows.append(dict(channel=c, outliers=int(mask.sum()), pct=100 * mask.mean(),
                             lower=info.get("lower", np.nan), upper=info.get("upper", np.nan),
                             min_outlier=np.nanmin(v[mask]) if mask.any() else np.nan,
                             max_outlier=np.nanmax(v[mask]) if mask.any() else np.nan))
            if i < len(axes):
                ax = axes[i]
                ok = np.isfinite(v)
                ax.hist(v[ok & ~mask], bins=60, color=theme.ACCENT, alpha=0.85)
                if mask.any():
                    ax.hist(v[mask], bins=30, color=theme.BAD, alpha=0.9)
                for k in ("lower", "upper"):
                    if np.isfinite(info.get(k, np.nan)):
                        ax.axvline(info[k], color=theme.WARN, lw=1, ls="--")
                ax.set_title(f"{c}: {int(mask.sum())}", fontsize=9)
                ax.tick_params(labelsize=7)
        fig.tight_layout()
        self.plot.draw_idle()
        while self.table_box.count():
            it = self.table_box.takeAt(0)
            if it.widget():
                it.widget().deleteLater()
        t = make_table(pd.DataFrame(rows), float_fmt="{:.4g}")
        t.setMaximumHeight(140)
        self.table_box.addWidget(t)

    def restore(self):
        df = self.layer.frame()
        n = 0
        for c in self.cols.checked():
            if f"{c}_orig" in df or f"out_{c}" in df:
                df = st.restore(df, c)
                n += 1
        if n:
            self.layer.update_columns(df)
            self.win.survey_updated(self.layer, tr("Restored original values of {n} channel(s)", n=n))
            self.note.setText(tr("Restored {n} channel(s).", n=n))

    def validate(self):
        if not self.cols.checked():
            return tr("Check at least one channel.")
        return None

    def accept(self):
        df = self.layer.frame()
        action = self.action.currentData()
        msgs = []
        removed = np.zeros(len(df), bool)
        for c in self.cols.checked():
            mask, info = self._detect(df, c)
            if action == "remove":
                removed |= mask
                df[f"out_{c}"] = mask.astype(np.int8)
            else:
                df = st.treat(df, c, mask, action, info, window=self.window.value())
            msgs.append(f"{c}: {int(mask.sum())}")
        if action == "remove" and removed.any():
            df = df.loc[~removed].reset_index(drop=True)
            self.layer.update_columns(df, drop_rows=True)
        else:
            self.layer.update_columns(df)
        self.win.survey_updated(self.layer, tr("Outliers ({m}, {a}): {d}", m=self.method.currentData(), a=action,
                                               d=", ".join(msgs)))
        super().accept()
