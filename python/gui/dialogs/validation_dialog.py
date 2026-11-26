"""Validation of geological maps (docs/basis/07_validation.md).

Tab 1 — independent check points (field observations, outcrops, boreholes): confusion matrix, overall /
balanced accuracy, macro-F1, quantity / allocation disagreement (Pontius & Millones 2011; κ only for reference),
optional area-adjusted accuracy (Olofsson et al. 2014), and a McNemar test when two maps (e.g. refined vs
legacy) are evaluated on the same points.

Tab 2 — map-to-map comparison on a common grid: per-unit IoU, boundary precision / recall / F1 within a
tolerance and the 95th-percentile contact displacement (HD95).
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from PyQt5.QtWidgets import QCheckBox, QFormLayout, QTabWidget, QWidget

from gamma import validation as val
from gui.dialogs.analysis_dialogs import heatmap, new_figure
from gui.widgets import BaseDialog, ColumnCombo, LayerCombo, PathEdit, form_row, hint, spin
from i18n import tr
from utils.raster_tools import Grid

log = logging.getLogger("gamma")
_UNIT_FIELDS = ("unit", "LITHGRP", "UNIT", "lithology", "LITHOLOGY", "LITH", "geo_unit")


def _pick(cb: ColumnCombo):
    for name in _UNIT_FIELDS:
        i = cb.findData(name)
        if i >= 0:
            cb.setCurrentIndex(i)
            return


def _bind(layer_combo: LayerCombo, field_combo: ColumnCombo):
    def fill(*_):
        l = layer_combo.layer()
        field_combo.set_frame(l.gdf if l is not None else None)
        _pick(field_combo)
    layer_combo.currentIndexChanged.connect(fill)
    fill()


def _confusion_figure(cm: pd.DataFrame, title: str):
    m = cm.copy()
    norm = m.div(m.sum(axis=1).replace(0, np.nan), axis=0) * 100
    norm.index = [str(i)[:22] for i in norm.index]
    norm.columns = [str(c)[:22] for c in norm.columns]
    f = new_figure(max(6, 0.6 * len(m) + 3), max(5, 0.5 * len(m) + 2))
    ax = f.add_subplot(111)
    heatmap(ax, norm, cmap="viridis", vmin=0, vmax=100, fmt="{:.0f}", title=title)
    ax.set_xlabel(tr("map"))
    ax.set_ylabel(tr("reference"))
    return f


class ValidationDialog(BaseDialog):
    def __init__(self, win):
        super().__init__(tr("Validate a geological map"),
                         tr("Agreement with the legacy map shows only how well it was reproduced; improvement must "
                            "be shown on independent field / check points that were not used for training."),
                         win, ok_text=tr("Validate"))
        self.win = win
        st = win.store
        self.tabs = QTabWidget()
        # ---------------------------------------------------------------- points
        w = QWidget()
        f = QFormLayout(w)
        self.pts = form_row(f, tr("Check points"), LayerCombo(st, "point"))
        self.pts_field = ColumnCombo(None, numeric=False)
        form_row(f, tr("Observed unit field"), self.pts_field)
        _bind(self.pts, self.pts_field)
        self.map_a = form_row(f, tr("Map A (e.g. refined)"), LayerCombo(st, "polygon"))
        self.map_a_field = ColumnCombo(None, numeric=False)
        form_row(f, tr("Map A unit field"), self.map_a_field)
        _bind(self.map_a, self.map_a_field)
        self.map_b = form_row(f, tr("Map B (e.g. legacy, optional)"), LayerCombo(st, "polygon", allow_none=True))
        self.map_b_field = ColumnCombo(None, numeric=False)
        form_row(f, tr("Map B unit field"), self.map_b_field)
        _bind(self.map_b, self.map_b_field)
        self.alias = form_row(f, tr("Name aliases (CSV, optional)"), PathEdit("open", "CSV (*.csv)"),
                              tr("Two columns: point_name, map_unit — translates field names to map unit names"))
        self.olofsson = form_row(f, tr("Area-adjusted accuracy (Olofsson 2014)"), QCheckBox(),
                                 tr("For check points sampled at random (stratified by map unit): area-weighted "
                                    "accuracy with standard errors and error-adjusted unit areas"))
        f.addRow(hint(tr("κ is reported for comparison only; quantity and allocation disagreement are the "
                         "recommended summary (Pontius & Millones 2011).")))
        self.tabs.addTab(w, tr("Field / check points"))
        # ---------------------------------------------------------------- map comparison
        w = QWidget()
        f = QFormLayout(w)
        self.cmp_a = form_row(f, tr("Map to evaluate"), LayerCombo(st, "polygon"))
        self.cmp_a_field = ColumnCombo(None, numeric=False)
        form_row(f, tr("Unit field"), self.cmp_a_field)
        _bind(self.cmp_a, self.cmp_a_field)
        self.cmp_b = form_row(f, tr("Reference map"), LayerCombo(st, "polygon"))
        self.cmp_b_field = ColumnCombo(None, numeric=False)
        form_row(f, tr("Reference unit field"), self.cmp_b_field)
        _bind(self.cmp_b, self.cmp_b_field)
        self.cell = form_row(f, tr("Comparison cell size (m)"), spin(st.cell_size or 25.0, 0.1, 1e5, 1, 5))
        self.tol = form_row(f, tr("Boundary tolerance (m)"), spin(100.0, 0, 1e5, 0, 25),
                            tr("A contact counts as matched if it lies within this distance of a reference contact "
                               "(e.g. the positional accuracy of the reference map: 0.5 mm × scale)"))
        self.tabs.addTab(w, tr("Map comparison"))
        self.body.addWidget(self.tabs)
        self.resize(620, 520)

    def validate(self):
        if self.tabs.currentIndex() == 0:
            if self.pts.layer() is None or not self.pts_field.column():
                return tr("Choose the check point layer and its unit field.")
            if self.map_a.layer() is None or not self.map_a_field.column():
                return tr("Choose map A and its unit field.")
        else:
            if None in (self.cmp_a.layer(), self.cmp_b.layer()) or not self.cmp_a_field.column() \
                    or not self.cmp_b_field.column():
                return tr("Choose both maps and their unit fields.")
        return None

    def accept(self):
        super().accept()
        if self.tabs.currentIndex() == 0:
            self.job_args = self._points_args()
            self.win.run_task(self.job_points, self.done_points, tr("Validation"))
        else:
            self.job_args = self._compare_args()
            self.win.run_task(self.job_compare, self.done_compare, tr("Map comparison"))

    # ------------------------------------------------------------------ check points
    def _points_args(self):
        maps = {self.map_a.layer().name: (self.map_a.layer().gdf.copy(), self.map_a_field.column())}
        if self.map_b.layer() is not None and self.map_b_field.column():
            name = self.map_b.layer().name
            if name in maps:
                name += " (B)"
            maps[name] = (self.map_b.layer().gdf.copy(), self.map_b_field.column())
        alias = None
        if self.alias.text():
            a = pd.read_csv(self.alias.text())
            alias = {str(k).strip(): str(v).strip() for k, v in zip(a.iloc[:, 0], a.iloc[:, 1])}
        return dict(points=self.pts.layer().gdf.copy(), field=self.pts_field.column(), maps=maps, alias=alias,
                    olofsson=self.olofsson.isChecked())

    def job_points(self, progress=None):
        a = self.job_args
        pts = a["points"]
        maps = {}
        for name, (gdf, fld) in a["maps"].items():
            if gdf.crs is not None and pts.crs is not None and gdf.crs != pts.crs:
                gdf = gdf.to_crs(pts.crs)
            maps[name] = (gdf, fld)
        res = val.point_validation(pts, a["field"], maps, a["alias"])
        if a["olofsson"]:
            for name, (gdf, fld) in maps.items():
                cm = res[name]["confusion"]
                areas = gdf.geometry.area.groupby(gdf[fld].astype(str).str.strip()).sum().to_dict()
                s, per = val.area_adjusted(cm.T, areas)
                res[name]["area_adjusted"] = (s, per)
        return res

    def done_points(self, res):
        summary, tables, figs = {}, {}, {}
        for name, r in res.items():
            if name == "mcnemar":
                continue
            for k, v in r["summary"].items():
                key = k if k != "kappa" else "kappa (for reference only)"
                summary[f"{name}: {key}"] = v
            tables[f"{name}_per_unit"] = r["per_class"]
            tables[f"{name}_confusion"] = r["confusion"].reset_index()
            figs[f"{name}_confusion"] = _confusion_figure(r["confusion"], tr("{name}: % of reference unit", name=name))
            if "area_adjusted" in r:
                s, per = r["area_adjusted"]
                for k, v in s.items():
                    summary[f"{name}: area-adjusted {k}"] = v
                tables[f"{name}_area_adjusted"] = per
        if "mcnemar" in res:
            m = res["mcnemar"]
            summary["McNemar"] = m.get("maps", "")
            for k in ("only_a_correct", "only_b_correct", "chi2", "p_value"):
                summary[f"McNemar {k}"] = m[k]
        run_id, folder = self.win.new_run("validation")
        self.win.show_report(tr("Validation against check points"), summary, tables, figs, folder)
        first = next(k for k in res if k != "mcnemar")
        s = res[first]["summary"]
        log.info(tr("Validation of {name}: {n} points, overall accuracy {oa:.3f}, balanced accuracy {ba:.3f}",
                    name=first, n=s.get("n", 0), oa=s.get("overall_accuracy", np.nan),
                    ba=s.get("balanced_accuracy", np.nan)))
        self.result = res

    # ------------------------------------------------------------------ map comparison
    def _compare_args(self):
        return dict(a=self.cmp_a.layer().gdf.copy(), fa=self.cmp_a_field.column(), b=self.cmp_b.layer().gdf.copy(),
                    fb=self.cmp_b_field.column(), cell=self.cell.value(), tol=self.tol.value(),
                    names=(self.cmp_a.layer().name, self.cmp_b.layer().name))

    def job_compare(self, progress=None):
        a = self.job_args
        A, B = a["a"], a["b"]
        if A.crs is not None and B.crs is not None and A.crs != B.crs:
            B = B.to_crs(A.crs)
        ba, bb = A.total_bounds, B.total_bounds
        left, bottom = max(ba[0], bb[0]), max(ba[1], bb[1])
        right, top = min(ba[2], bb[2]), min(ba[3], bb[3])
        if right <= left or top <= bottom:
            raise ValueError(tr("The two maps do not overlap."))
        cell = a["cell"]
        n = (right - left) * (top - bottom) / cell ** 2
        if n > 25e6:
            raise ValueError(tr("{n:,.0f} cells — use a larger cell size.", n=n))
        grid = Grid.from_bounds(left, bottom, right, top, cell, crs=A.crs, snap=True)
        ra, labels = val.rasterize_classes(A.assign(_u=A[a["fa"]].astype(str).str.strip()), "_u", grid)
        rb, labels = val.rasterize_classes(B.assign(_u=B[a["fb"]].astype(str).str.strip()), "_u", grid, labels)
        out = val.compare_rasters(ra, rb, labels, cell, a["tol"])
        out["names"] = a["names"]
        return out

    def done_compare(self, out):
        s = dict(evaluated=out["names"][0], reference=out["names"][1], **out["summary"])
        if "kappa" in s:
            s["kappa (for reference only)"] = s.pop("kappa")
        per = out["per_class"]
        figs = {"confusion": _confusion_figure(out["confusion"], tr("% of reference unit area"))}
        f = new_figure(7, max(3, 0.3 * len(per) + 1))
        ax = f.add_subplot(111)
        d = per.sort_values("iou")
        ax.barh([str(u)[:28] for u in d["unit"]], d["iou"])
        ax.set_xlim(0, 1)
        ax.set_title(tr("Intersection over union per unit"))
        figs["iou"] = f
        run_id, folder = self.win.new_run("map_comparison")
        self.win.show_report(tr("Map comparison"), s, {"per_unit": per, "confusion": out["confusion"].reset_index()},
                             figs, folder)
        log.info(tr("Map comparison: agreement {oa:.3f}, mean IoU {iou:.3f}, boundary F1 {bf:.3f}, HD95 {hd:.0f} m",
                    oa=s.get("overall_accuracy", np.nan), iou=s.get("mean_iou", np.nan),
                    bf=s.get("boundary_f1", np.nan), hd=s.get("contact_displacement_hd95", np.nan)))
        self.result = out
