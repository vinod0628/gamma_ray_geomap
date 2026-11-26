"""Analysis ▸ Evidence layers: generate the gamma-ray grids (elements, ratios, indices) and test which of them are
reliable evidence of the geological map (gamma.mapping.evidence). The selection is stored in the project
(evidence_selection.json) and pre-checked in the ML geological map dialog."""
from __future__ import annotations

import json
import logging
import os

import numpy as np
from PyQt5.QtWidgets import QFormLayout, QGroupBox

from gamma.mapping import evidence as ev, pipeline as pl
from gamma import validation as val
from gui.widgets import BaseDialog, CheckList, ColumnCombo, LayerCombo, form_row, hint, pick_layer, spin
from i18n import tr

log = logging.getLogger("gamma")
SELECTION_FILE = "evidence_selection.json"


def read_selection(win):
    """Names of the evidence layers selected for the project (or None)."""
    folder = win.project_folder() if hasattr(win, "project_folder") else None
    if not folder:
        return None
    p = os.path.join(folder, SELECTION_FILE)
    try:
        with open(p, encoding="utf-8") as fh:
            return list(json.load(fh).get("selected", []))
    except (OSError, ValueError):
        return None


def _pick_raster(combo, names):
    for i in range(combo.count()):
        t = combo.itemText(i)
        if t in names or t.lower() in [n.lower() for n in names]:
            combo.setCurrentIndex(i)
            return


class EvidenceDialog(BaseDialog):
    def __init__(self, win):
        super().__init__(tr("Evidence layers — generate and test"),
                         tr("Generates every gamma-ray grid that can be derived from K, eTh and eU (ratios, log-ratios, "
                            "F-parameter, Kd / Ud, ternary proportions, principal components) and tests every layer "
                            "against the units of the geological map (inner cells, cover excluded): effect size ε², "
                            "mutual information, single-layer accuracy over chance and redundancy. A forward selection "
                            "keeps a layer only if it raises the spatially cross-validated accuracy — layers with low "
                            "relevance would LOWER the accuracy of the ML map."), win, ok_text=tr("Generate and test"))
        self.win = win
        st = win.store
        g = QGroupBox(tr("Gamma-ray grids"))
        f = QFormLayout(g)
        self.k = form_row(f, "K", LayerCombo(st, "raster", predicate=lambda l: not l.categorical))
        self.th = form_row(f, "eTh", LayerCombo(st, "raster", predicate=lambda l: not l.categorical))
        self.u = form_row(f, "eU", LayerCombo(st, "raster", predicate=lambda l: not l.categorical))
        self.tc = form_row(f, tr("TC / dose (optional)"),
                           LayerCombo(st, "raster", allow_none=True, predicate=lambda l: not l.categorical))
        _pick_raster(self.k, ["K"])
        _pick_raster(self.th, ["Th", "eTh"])
        _pick_raster(self.u, ["U", "eU"])
        _pick_raster(self.tc, ["TC", "dose"])
        self.products = CheckList([f"{k} — {v}" for k, v in ev.PRODUCTS.items() if k not in ("K", "Th", "U", "TC")],
                                  [f"{k} — {v}" for k, v in ev.PRODUCTS.items() if k not in ("K", "Th", "U", "TC")],
                                  height=170)
        self.products.setToolTip(tr("Ratios / indices and the local (background-relative) contrast grids — local "
                                    "standardisation, regional–residual, contrast coefficient at 3 and 6 km. A "
                                    "global transfer function (stretch, equalisation) is not offered: it does not "
                                    "change a Random Forest."))
        f.addRow(tr("Grids to generate"), self.products)
        self.body.addWidget(g)
        g2 = QGroupBox(tr("Test against the geological map"))
        f2 = QFormLayout(g2)
        others = [l.name for l in st.rasters() if not l.categorical
                  and not l.name.lower().startswith(("geomap", "ev_", "cluster", "pca_", "validation"))]
        self.others = CheckList(others, [n for n in others if n not in ("K", "Th", "U", "TC")], height=110)
        f2.addRow(tr("Other rasters to test (terrain …)"), self.others)
        self.geology = form_row(f2, tr("Geological map"), LayerCombo(st, "polygon"))
        pick_layer(self.geology)
        self.field = form_row(f2, tr("Unit field"), ColumnCombo(None, numeric=False))
        self.cover = form_row(f2, tr("Cover units (excluded)"), CheckList(height=60))
        self.min_eps2 = form_row(f2, tr("Minimum relevance ε²"), spin(0.05, 0.0, 1.0, 3, 0.01),
                                 tr("Kruskal–Wallis effect size: share of the rank variance between units"))
        self.min_gain = form_row(f2, tr("Minimum gain (balanced accuracy)"), spin(0.003, 0.0, 0.1, 3, 0.001),
                                 tr("A layer is selected only if it raises the spatial-CV balanced accuracy by this"))
        self.body.addWidget(g2)
        self.body.addWidget(hint(tr("Result: new rasters ev_*, a report (relevance table, selection) and the selection "
                                    "saved in the project — the ML map dialog then pre-checks the selected layers.")))
        self.geology.currentIndexChanged.connect(self._fill)
        self._fill()
        self.resize(720, 820)

    def _fill(self):
        g = self.geology.layer()
        self.field.set_frame(g.gdf if g is not None else None)
        for name in ("LITHGRP", "UNIT", "unit", "LITHOLOGY", "lithology"):
            i = self.field.findData(name)
            if i >= 0:
                self.field.setCurrentIndex(i)
                break
        units = sorted(set(g.gdf[self.field.column()].astype(str))) if g is not None and self.field.column() else []
        self.cover.set_items(units, pl.detect_cover_units(units))

    def validate(self):
        if None in (self.k.layer(), self.th.layer(), self.u.layer()):
            return tr("Choose the K, eTh and eU grids.")
        if self.geology.layer() is None or not self.field.column():
            return tr("Choose the geological map and its unit field.")
        return None

    def accept(self):
        super().accept()
        from utils.raster_tools import align_to_grid
        kl = self.k.layer()
        grid = kl.grid

        def on(l):
            return l.data if l.grid.same_as(grid) else align_to_grid(l.data, l.grid, grid, "bilinear")
        K, Th, U = on(kl), on(self.th.layer()), on(self.u.layer())
        TC = on(self.tc.layer()) if self.tc.layer() is not None else None
        which = [t.split(" — ")[0] for t in self.products.checked()]
        by = {l.name: l for l in self.win.store.rasters()}
        others = {n: on(by[n]) for n in self.others.checked() if n in by}
        geo = self.geology.layer().gdf.copy()
        if geo.crs is not None and grid.crs is not None and geo.crs != grid.crs:
            geo = geo.to_crs(grid.crs)
        field, cover = self.field.column(), self.cover.checked()
        names_in = {"K": kl.name, "Th": self.th.layer().name, "U": self.u.layer().name}
        ls = 0.0
        sv = self.win.store.surveys()
        if sv:
            try:
                from gamma import survey as gs
                ls = float(gs.estimate_spacing(sv[0].frame())[0])
            except Exception:  # noqa: BLE001
                ls = 0.0
        min_eps2, min_gain = self.min_eps2.value(), self.min_gain.value()
        self.job_args = (K, Th, U, TC, which, others, geo, field, cover, grid, names_in, ls, min_eps2, min_gain)
        self.win.run_task(self.run_job, self.on_done, tr("Evidence layers"))

    def run_job(self, progress=None):
        K, Th, U, TC, which, others, geo, field, cover, grid, names_in, ls, min_eps2, min_gain = self.job_args
        prog = progress or (lambda *_: None)
        prog(2, "generating grids")
        gen = ev.generate(K, Th, U, TC, which=list(which) + ["K", "Th", "U"], cell=float(grid.res[0]))
        layers = {}
        for n, a in gen.items():
            layers[names_in.get(n, f"ev_{n}")] = a
        for n, a in others.items():
            layers.setdefault(n, np.ma.filled(np.ma.asarray(a, float), np.nan))
        prog(10, "testing")
        leg, labels = val.rasterize_classes(geo, field, grid)
        cell = float(grid.res[0])
        inner = pl.inner_labels(leg, max(2.0, 0.5 * ls / cell) if ls else 2.0)
        cov = np.isin(leg, [labels.index(u) for u in cover if u in labels])
        sel, tab = ev.select(layers, inner, (inner >= 0) & ~cov, min_eps2=min_eps2, min_gain=min_gain,
                             progress=lambda p, m: prog(10 + int(0.85 * p), f"testing {m}"))
        all_cv = ev.cv_accuracy(layers, inner, (inner >= 0) & ~cov, list(layers))
        return dict(gen={n: a for n, a in layers.items() if n.startswith("ev_")}, sel=sel, tab=tab, grid=grid,
                    all_cv=all_cv)

    def on_done(self, out):
        win = self.win
        run_id, folder = win.new_run("evidence")
        sel, tab = out["sel"], out["tab"]
        for n, a in out["gen"].items():
            win.add_result_raster(win.store.unique_name(n) if win.store.by_name(n) else n, a, out["grid"],
                                  folder=folder, cmap="viridis", visible=False,
                                  description=ev.PRODUCTS.get(n[3:], n) + (" — SELECTED evidence" if n in sel else ""))
        pf = win.project_folder()
        if pf:
            with open(os.path.join(pf, SELECTION_FILE), "w", encoding="utf-8") as fh:
                json.dump(dict(selected=sel, run=run_id), fh, indent=2)
        summary = {"layers tested": len(tab), "layers selected": len(sel), "selected": ", ".join(sel),
                   "spatial-CV balanced accuracy, selected layers": round(tab.attrs.get("cv_selected", np.nan), 4),
                   "spatial-CV balanced accuracy, ALL layers": round(out["all_cv"], 4) if out["all_cv"] == out["all_cv"]
                   else np.nan}
        from gui.dialogs.analysis_dialogs import new_figure
        fig = new_figure(8, 0.28 * len(tab) + 1.2)
        ax = fig.add_subplot(111)
        t = tab.iloc[::-1]
        colors = ["#2e7d32" if str(s).startswith(("selected", "kept")) else "#9e9e9e" for s in t["status"]]
        ax.barh(t["layer"], t["eps2"], color=colors)
        ax.set_xlabel("relevance ε² (Kruskal–Wallis effect size) — green = selected")
        fig.tight_layout()
        win.show_report(tr("Evidence layers"), summary, dict(evidence_layers=tab), dict(relevance_plot=fig), folder)
        log.info("Evidence layers: selected %s", ", ".join(sel))
