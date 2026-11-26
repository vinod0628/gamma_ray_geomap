"""Report window (summary metrics, tables, figures)."""
from __future__ import annotations

import os
from typing import Dict, Optional

import numpy as np
import pandas as pd
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg, NavigationToolbar2QT
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (QDialog, QFileDialog, QHBoxLayout, QLabel, QPushButton, QTabWidget, QTextBrowser,
                             QVBoxLayout, QWidget)

from gui import theme
from gui.widgets import fit_to_screen, make_table
from i18n import tr


def _fmt(v) -> str:
    if isinstance(v, (float, np.floating)):
        if not np.isfinite(v):
            return "—"
        if abs(v) >= 1000:
            return f"{v:,.1f}"
        return f"{v:.4g}"
    return str(v)


def save_report(folder: str, summary: Optional[Dict] = None, tables: Optional[Dict[str, pd.DataFrame]] = None,
                figures: Optional[Dict[str, object]] = None, text: str = ""):
    os.makedirs(folder, exist_ok=True)
    from core.project import safe_name
    if summary:
        pd.DataFrame([(k, v) for k, v in summary.items()], columns=["metric", "value"]) \
            .to_csv(os.path.join(folder, "summary.csv"), index=False)
    for name, df in (tables or {}).items():
        if isinstance(df, pd.DataFrame):
            df.to_csv(os.path.join(folder, safe_name(name, 60) + ".csv"), index=False)
    for name, fig in (figures or {}).items():
        try:
            fig.savefig(os.path.join(folder, safe_name(name, 60) + ".png"), dpi=150)
        except Exception:  # noqa: BLE001
            pass
    if text:
        with open(os.path.join(folder, "report.md"), "w", encoding="utf-8") as fh:
            fh.write(text)


class ReportDialog(QDialog):
    """Non-modal window: summary (two-column table) + one tab per table + one tab per figure."""

    def __init__(self, title: str, summary: Dict, tables: Dict[str, pd.DataFrame], figures: Dict[str, object],
                 folder: Optional[str] = None, text: str = "", parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setWindowFlag(Qt.WindowMaximizeButtonHint, True)
        self.summary, self.tables, self.figures, self.folder, self.text = summary, tables, figures, folder, text
        lay = QVBoxLayout(self)
        t = QLabel(title)
        t.setObjectName("title")
        lay.addWidget(t)
        if folder:
            f = QLabel(tr("Saved in {path}", path=folder))
            f.setObjectName("hint")
            f.setTextInteractionFlags(Qt.TextSelectableByMouse)
            lay.addWidget(f)
        tabs = QTabWidget()
        if text:
            tb = QTextBrowser()
            tb.setMarkdown(text.replace(chr(10), "  " + chr(10)))     # keep single line breaks
            tabs.addTab(tb, tr("Notes"))
        if summary:
            df = pd.DataFrame([(k.replace("_", " "), _fmt(v)) for k, v in summary.items()], columns=[tr("Metric"),
                                                                                                   tr("Value")])
            tabs.addTab(make_table(df), tr("Summary"))
        for name, df in tables.items():
            if isinstance(df, pd.DataFrame) and len(df.columns):
                tabs.addTab(make_table(df, float_fmt="{:.4g}"), name.replace("_", " "))
        for name, fig in figures.items():
            w = QWidget()
            wl = QVBoxLayout(w)
            canvas = FigureCanvasQTAgg(fig)
            wl.addWidget(NavigationToolbar2QT(canvas, w))
            wl.addWidget(canvas, 1)
            tabs.addTab(w, name.replace("_", " "))
        lay.addWidget(tabs, 1)
        row = QHBoxLayout()
        row.addStretch(1)
        save = QPushButton(theme.icon("mdi6.content-save-outline"), tr("Save report to folder…"))
        save.clicked.connect(self._save)
        row.addWidget(save)
        close = QPushButton(tr("Close"))
        close.clicked.connect(self.close)
        row.addWidget(close)
        lay.addLayout(row)
        fit_to_screen(self, 1000, 700)

    def _save(self):
        d = QFileDialog.getExistingDirectory(self, tr("Save report"), self.folder or "")
        if d:
            save_report(d, self.summary, self.tables, self.figures, self.text)
