"""Symbology of survey point layers (colour by a channel) and properties of RGB composite layers."""
from __future__ import annotations

import numpy as np
import pandas as pd
from PyQt5.QtWidgets import QComboBox, QFormLayout, QLineEdit, QPushButton, QSlider
from PyQt5.QtCore import Qt

from gui.widgets import BaseDialog, hint, spin
from i18n import tr

RAMPS = ["turbo", "viridis", "plasma", "inferno", "magma", "cividis", "jet", "rainbow", "Spectral_r", "RdYlBu_r",
         "coolwarm", "RdBu_r", "terrain", "gist_earth", "gray", "Greys", "YlOrRd", "Reds", "Greens", "Blues", "Purples"]


class SurveySymbologyDialog(BaseDialog):
    def __init__(self, layer, store, parent=None):
        super().__init__(tr("Survey symbology — {name}", name=layer.name),
                         tr("Colour the survey points by a channel or derived column."), parent)
        self.layer, self.store = layer, store
        g = dict(layer.graduated or {})
        f = QFormLayout()
        self.name = QLineEdit(layer.name)
        f.addRow(tr("Name"), self.name)
        self.field = QComboBox()
        self.field.addItems(layer.numeric_columns())
        if g.get("field"):
            self.field.setCurrentText(g["field"])
        f.addRow(tr("Colour by"), self.field)
        self.cmap = QComboBox()
        self.cmap.addItems(RAMPS + [r + "_r" for r in RAMPS if not r.endswith("_r")])
        self.cmap.setCurrentText(g.get("cmap", "turbo"))
        f.addRow(tr("Colour ramp"), self.cmap)
        self.vmin = spin(g.get("vmin", 0.0), -1e12, 1e12, 4)
        self.vmax = spin(g.get("vmax", 1.0), -1e12, 1e12, 4)
        f.addRow(tr("Minimum"), self.vmin)
        f.addRow(tr("Maximum"), self.vmax)
        b = QPushButton(tr("2–98 % of the values"))
        b.clicked.connect(self.auto_range)
        f.addRow("", b)
        self.size = spin(g.get("size", 6.0), 0.5, 200, 1, 1)
        f.addRow(tr("Point size"), self.size)
        self.opacity = QSlider(Qt.Horizontal)
        self.opacity.setRange(5, 100)
        self.opacity.setValue(int(layer.opacity * 100))
        f.addRow(tr("Opacity"), self.opacity)
        self.body.addLayout(f)
        self.body.addWidget(hint(tr("Points without a value are drawn as small grey dots.")))
        self.field.currentIndexChanged.connect(lambda _i: self.auto_range())
        if not g:
            self.auto_range()
        self.resize(460, 0)

    def auto_range(self):
        c = self.field.currentText()
        if not c:
            return
        v = pd.to_numeric(self.layer.gdf[c], errors="coerce").to_numpy(float)
        v = v[np.isfinite(v)]
        if v.size:
            lo, hi = np.percentile(v, [2, 98])
            self.vmin.setValue(lo)
            self.vmax.setValue(hi)

    def apply(self):
        l = self.layer
        l.name = self.name.text().strip() or l.name
        l.opacity = self.opacity.value() / 100
        l.set_graduated(self.field.currentText(), self.cmap.currentText(), self.vmin.value(), self.vmax.value(),
                        self.size.value())
        self.store.notify(l)
        self.store.changed.emit()


class RGBPropertiesDialog(BaseDialog):
    def __init__(self, layer, store, parent=None):
        super().__init__(tr("RGB composite — {name}", name=layer.name),
                         tr("Bands: {b}", b=", ".join(f"{c} = {b}" for c, b in zip("RGB", layer.bands))), parent)
        self.layer, self.store = layer, store
        f = QFormLayout()
        self.name = QLineEdit(layer.name)
        f.addRow(tr("Name"), self.name)
        self.opacity = QSlider(Qt.Horizontal)
        self.opacity.setRange(5, 100)
        self.opacity.setValue(int(layer.opacity * 100))
        f.addRow(tr("Opacity"), self.opacity)
        self.body.addLayout(f)
        self.resize(420, 0)

    def apply(self):
        self.layer.name = self.name.text().strip() or self.layer.name
        self.layer.opacity = self.opacity.value() / 100
        self.store.notify(self.layer)
        self.store.changed.emit()
