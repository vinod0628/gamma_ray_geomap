"""Import gamma-ray survey data (CSV / TXT / XYZ / Shapefile / GeoPackage) with column-role mapping."""
from __future__ import annotations

import os
from typing import Optional

import numpy as np
from PyQt5.QtWidgets import (QCheckBox, QComboBox, QFormLayout, QGroupBox, QHBoxLayout, QLineEdit, QPlainTextEdit,
                             QSpinBox)

from core.layers import SurveyLayer
from gamma import survey
from gui.widgets import BaseDialog, PathEdit, combo, hint, make_table
from i18n import tr

DELIMS = {None: "auto", ",": "comma ,", ";": "semicolon ;", "\t": "tab", " ": "whitespace", "|": "pipe |"}


class ImportSurveyDialog(BaseDialog):
    def __init__(self, store, parent=None, path: Optional[str] = None):
        super().__init__(tr("Import gamma-ray survey"),
                         tr("Point data with x, y, z, TC, U (eU ppm), Th (eTh ppm), K (%) and a line identifier. "
                            "Columns are recognised by name; check the mapping below."), parent)
        self.store = store
        self.df = None
        self.file_crs = None
        f = QFormLayout()
        self.path = PathEdit("open", "Survey data (*.csv *.txt *.xyz *.dat *.shp *.gpkg *.geojson);;All files (*)")
        self.path.edit.editingFinished.connect(self.load)
        self.path.edit.textChanged.connect(lambda _t: None)
        f.addRow(tr("File"), self.path)
        row = QHBoxLayout()
        self.delim = combo(DELIMS)
        self.skip = QSpinBox()
        self.skip.setRange(0, 1000)
        self.nodata = QLineEdit("-9999, -99999, 1e30, *")
        self.nodata.setToolTip(tr("Values treated as missing (comma separated)"))
        reload_ = combo({0: "reload"})
        reload_.hide()
        for w, lab in ((self.delim, tr("Delimiter")), (self.skip, tr("Skip lines")), (self.nodata, tr("NoData"))):
            row.addWidget(QLabelSmall(lab))
            row.addWidget(w)
        f.addRow(row)
        self.delim.currentIndexChanged.connect(lambda _i: self.load())
        self.skip.valueChanged.connect(lambda _i: self.load())
        self.body.addLayout(f)

        self.preview = QPlainTextEdit()
        self.preview.setReadOnly(True)
        self.preview.setMaximumHeight(110)
        self.preview.setLineWrapMode(QPlainTextEdit.NoWrap)
        self.body.addWidget(self.preview)

        g = QGroupBox(tr("Column mapping"))
        gf = QFormLayout(g)
        self.role_combos = {}
        for role in survey.ROLES:
            cb = QComboBox()
            self.role_combos[role] = cb
            gf.addRow(tr(survey.ROLE_LABELS[role]), cb)
        self.body.addWidget(g)

        o = QGroupBox(tr("Options"))
        of = QFormLayout(o)
        self.name = QLineEdit()
        of.addRow(tr("Layer name"), self.name)
        self.crs = QLineEdit()
        self.crs.setPlaceholderText(tr("e.g. EPSG:32650 — empty: the file's / project's coordinate system"))
        of.addRow(tr("Coordinate system"), self.crs)
        self.negative = combo({"keep": "keep (recommended for statistics / gridding)", "nan": "set to missing",
                               "zero": "set to 0"}, "keep")
        of.addRow(tr("Negative concentrations"), self.negative)
        self.reproject = QCheckBox(tr("Reproject to the project coordinate system"))
        self.reproject.setChecked(True)
        of.addRow("", self.reproject)
        self.body.addWidget(o)
        self.info = hint("")
        self.body.addWidget(self.info)
        if store.crs is not None:
            self.crs.setPlaceholderText(tr("empty: project coordinate system ({crs})", crs=store.crs.to_string()))
        if path:
            self.path.setText(path)
            self.load()
        self.path.edit.returnPressed.connect(self.load)
        self.path.edit.textChanged.connect(self._maybe_load)
        self.resize(760, 860)

    def _maybe_load(self, text):
        if os.path.isfile(text):
            self.load()

    def _nodata(self):
        out = []
        for t in self.nodata.text().split(","):
            t = t.strip()
            try:
                out.append(float(t))
            except ValueError:
                pass
        return out

    def load(self):
        p = self.path.text()
        if not os.path.isfile(p):
            return
        self.preview.setPlainText(survey.read_text_preview(p) if not p.lower().endswith((".shp", ".gpkg")) else p)
        try:
            ext = os.path.splitext(p)[1].lower()
            if ext in (".shp", ".gpkg", ".geojson", ".json"):
                self.df, self.file_crs = survey.read_survey_file(p)
            else:
                self.df, self.file_crs = survey.read_table(p, delimiter=self.delim.currentData(),
                                                           skiprows=self.skip.value(), nodata=self._nodata()), None
        except Exception as exc:  # noqa: BLE001
            self.info.setText(tr("Could not read the file: {err}", err=exc))
            self.df = None
            return
        guess = survey.guess_roles(self.df.columns)
        for role, cb in self.role_combos.items():
            cb.clear()
            cb.addItem(tr("— none —"), None)
            for c in self.df.columns:
                cb.addItem(str(c), str(c))
            if guess.get(role):
                cb.setCurrentIndex(cb.findData(guess[role]))
        if not self.name.text():
            self.name.setText(os.path.splitext(os.path.basename(p))[0])
        if self.file_crs is not None and not self.crs.text():
            try:
                from pyproj import CRS
                epsg = CRS.from_user_input(self.file_crs).to_epsg()
                self.crs.setText(f"EPSG:{epsg}" if epsg else "")
            except Exception:  # noqa: BLE001
                pass
        missing = [r for r in ("x", "y", "U", "Th", "K") if not guess.get(r)]
        self.info.setText(tr("{n} rows, {c} columns.", n=len(self.df), c=len(self.df.columns))
                          + (" " + tr("Not recognised: {cols} — please map them.", cols=", ".join(missing))
                             if missing else ""))

    def roles(self):
        return {r: cb.currentData() for r, cb in self.role_combos.items()}

    def validate(self):
        if self.df is None:
            return tr("Choose a readable survey file.")
        r = self.roles()
        if not r["x"] or not r["y"]:
            return tr("X and Y columns are required.")
        if not any(r[c] for c in survey.CHANNELS):
            return tr("Map at least one radiometric channel (TC, U, Th or K).")
        txt = self.crs.text().strip()
        if txt:
            try:
                from pyproj import CRS
                CRS.from_user_input(txt)
            except Exception:  # noqa: BLE001
                return tr("Unknown coordinate system: {crs}", crs=txt)
        return None

    def build_layer(self) -> SurveyLayer:
        df = survey.standardize(self.df, self.roles(), negative=self.negative.currentData())
        txt = self.crs.text().strip()
        crs = txt or (self.file_crs if self.file_crs is not None else self.store.crs)
        gdf = survey.to_geodataframe(df, crs=crs)
        notes = []
        if self.store.crs is not None and crs is not None and self.reproject.isChecked():
            from pyproj import CRS
            if CRS.from_user_input(crs) != CRS.from_user_input(self.store.crs.to_wkt()):
                gdf = gdf.to_crs(self.store.crs.to_wkt())
                gdf["x"], gdf["y"] = gdf.geometry.x, gdf.geometry.y
                notes.append(tr("Survey reprojected to the project coordinate system"))
        n_neg = {c: int((df[c] < 0).sum()) for c in survey.CHANNELS if c in df}
        if any(n_neg.values()):
            notes.append(tr("Negative values: {d}", d=", ".join(f"{k} {v}" for k, v in n_neg.items() if v)))
        line_sp, st = survey.estimate_spacing(df)
        if np.isfinite(line_sp):
            notes.append(tr("Estimated line spacing {a:.0f}, station spacing {b:.1f} map units; suggested grid cell "
                            "{c:g}", a=line_sp, b=st, c=survey.suggest_cell_size(df)))
        meta = dict(file=self.path.text(), roles=self.roles(), negative=self.negative.currentData(), notes=notes,
                    line_spacing=float(line_sp) if np.isfinite(line_sp) else None)
        lyr = SurveyLayer(self.name.text().strip() or "survey", gdf, meta=meta)
        return lyr


def QLabelSmall(text):
    from PyQt5.QtWidgets import QLabel
    l = QLabel(text)
    l.setObjectName("hint")
    return l
