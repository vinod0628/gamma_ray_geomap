"""Structure and alteration tools: lineament / fault detection (case 4 'missing faults') and hydrothermal alteration
mapping (lithology-normalised K / U enrichment). Opened from the Analysis menu (``win.open_tool``)."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from PyQt5.QtWidgets import QCheckBox, QFormLayout, QGroupBox

from gamma import alteration as alt, lineaments as lin
from gui import theme
from gui.dialogs.analysis_dialogs import load_rasters, new_figure
from gui.widgets import BaseDialog, CheckList, ColumnCombo, LayerCombo, combo, form_row, hint, spin
from i18n import tr

log = logging.getLogger("gamma")


def _pick_field(cb: ColumnCombo):
    for name in ("LITHGRP", "UNIT", "unit", "LITHOLOGY", "lithology", "LITH"):
        i = cb.findData(name)
        if i >= 0:
            cb.setCurrentIndex(i)
            return


def _find_layer(store, kind, words):
    """First layer whose name contains one of ``words`` — never an answer key / reference layer."""
    for l in (store.rasters() if kind == "raster" else store.vectors(kind)):
        n = l.name.lower()
        if any(x in n for x in ("answer", "key", "true", "reference", "missing")):
            continue
        if any(w in n for w in words):
            return l
    return None


# ============================================================================================ lineaments
class LineamentDialog(BaseDialog):
    def __init__(self, win):
        super().__init__(tr("Lineament / fault detection"),
                         tr("Straight edges in the radiometric (and DEM) grids and long straight contacts of the "
                            "geological map are candidate faults. Segments along mapped faults are labelled 'mapped "
                            "fault'; the rest are candidates for structural interpretation and field checking. "
                            "Benchmark (docs/basis/10): straight contacts are the most reliable source; detection is "
                            "only moderately better than chance, so treat the result as a ranked list of targets."),
                         win, ok_text=tr("Detect"))
        self.win = win
        st = win.store
        g = QGroupBox(tr("Inputs"))
        f = QFormLayout(g)
        rasters = [l for l in st.rasters() if not l.categorical]
        rec = [l.name for l in rasters if l.name.split("_")[0] in ("K", "Th", "U", "eTh", "eU") or "th_k" in l.name.lower()]
        self.rasters = CheckList([l.name for l in rasters], rec, height=120)
        f.addRow(tr("Grids for edge detection (the first defines the grid)"), self.rasters)
        self.geology = form_row(f, tr("Geological map (optional)"), LayerCombo(st, "polygon", allow_none=True),
                                tr("Its long straight contacts are candidates (a fault juxtaposing two units is drawn "
                                   "as a contact even when the fault is not mapped)"))
        self.field = form_row(f, tr("Unit field"), ColumnCombo(None, numeric=False))
        self.use_contacts = form_row(f, "", QCheckBox(tr("use straight contacts as candidates")))
        self.use_contacts.setChecked(True)
        self.faults = form_row(f, tr("Mapped faults (optional)"), LayerCombo(st, "line", allow_none=True),
                               tr("Segments along these faults are labelled 'mapped fault'"))
        self.reference = form_row(f, tr("Reference faults for scoring (optional)"),
                                  LayerCombo(st, "line", allow_none=True),
                                  tr("e.g. the answer key of demo case 4: recall / precision of the candidates and "
                                     "the chance level of randomly placed segments"))
        self.body.addWidget(g)
        g = QGroupBox(tr("Parameters"))
        f = QFormLayout(g)
        self.sigma = form_row(f, tr("Smoothing σ (cells)"), spin(1.5, 0.5, 10, 1, 0.5))
        self.minlen = form_row(f, tr("Minimum length (m)"), spin(1000, 100, 1e5, 0, 100))
        self.gap = form_row(f, tr("Maximum gap (m)"), spin(200, 0, 1e4, 0, 50))
        self.lo = form_row(f, tr("Edge thresholds (percentile) low"), spin(70, 1, 99, 0, 5))
        self.hi = form_row(f, tr("high"), spin(90, 2, 99.9, 1, 1))
        self.tol = form_row(f, tr("Tolerance (m)"), spin(300, 10, 1e4, 0, 50),
                            tr("Distance for 'along a contact / fault' and for the scores"))
        self.body.addWidget(g)
        self.geology.currentIndexChanged.connect(self._fields)
        geo = _find_layer(st, "polygon", ("geolog", "original"))
        if geo is not None:
            self.geology.set_layer(geo)
        fl = _find_layer(st, "line", ("fault",))
        if fl is not None:
            self.faults.set_layer(fl)
        self._fields()
        self.resize(620, 720)

    def _fields(self):
        g = self.geology.layer()
        self.field.set_frame(g.gdf if g is not None else None)
        _pick_field(self.field)

    def _layers(self):
        by = {l.name: l for l in self.win.store.rasters()}
        return [by[n] for n in self.rasters.checked() if n in by]

    def validate(self):
        if not self._layers() and self.geology.layer() is None:
            return tr("Check at least one grid or choose a geological map.")
        if not self._layers():
            return tr("Check at least one grid (it defines the analysis grid).")
        return None

    def accept(self):
        super().accept()
        layers = self._layers()
        geo = self.geology.layer()
        args = dict(geo=geo.gdf.copy() if geo is not None else None, field=self.field.column(),
                    faults=self.faults.layer().gdf.copy() if self.faults.layer() is not None else None,
                    ref=self.reference.layer().gdf.copy() if self.reference.layer() is not None else None,
                    sigma=self.sigma.value(), minlen=self.minlen.value(), gap=self.gap.value(), lo=self.lo.value(),
                    hi=self.hi.value(), tol=self.tol.value(), contacts=self.use_contacts.isChecked())

        def job(progress):
            progress(5, "loading grids")
            grids, grid = load_rasters(layers)
            geo_ = args["geo"]
            if geo_ is not None and geo_.crs is not None and grid.crs is not None and geo_.crs != grid.crs:
                geo_ = geo_.to_crs(grid.crs)
            progress(30, "edges and Hough segments")
            det, E = lin.detect(grids, grid, args["sigma"], args["minlen"], args["gap"], args["lo"], args["hi"],
                                geology=geo_, unit_field=args["field"] or None, use_contacts=args["contacts"],
                                faults=args["faults"], tol_m=args["tol"])
            scores = None
            if args["ref"] is not None and len(det):
                progress(80, "scores")
                ref = args["ref"].to_crs(grid.crs) if args["ref"].crs != grid.crs else args["ref"]
                cand = det[det["kind"] != "mapped fault"]
                rows = []
                for name, sub in [("all candidates", cand)] + [(k, cand[cand["kind"] == k]) for k in lin.KINDS[1:]]:
                    if len(sub):
                        s = lin.evaluate(sub, ref, grid.bounds, args["tol"], n_random=5)
                        rows.append(dict(candidates=name, n=len(sub), **{k: round(v, 3) for k, v in s.items()}))
                scores = pd.DataFrame(rows)
            return dict(det=det, E=E, grid=grid, scores=scores)

        self.win.run_task(job, self._done, tr("Lineament detection"))

    def _done(self, r):
        det, grid = r["det"], r["grid"]
        run_id, folder = self.win.new_run("lineaments")
        if r["E"] is not None:
            self.win.add_result_raster(f"{run_id}_edge_strength", r["E"], grid, folder=folder, cmap="magma",
                                       visible=False, description="Normalised edge strength (max over the grids)")
        colors = {"mapped fault": "#9e9e9e", "straight contact": "#ff9800", "survey lineament": "#00b0ff"}
        for k in lin.KINDS:
            sub = det[det["kind"] == k]
            if len(sub):
                self.win.add_result_vector(f"{run_id}_{k.replace(' ', '_')}", sub, folder=folder,
                                           style=dict(color=colors[k], linewidth=1.6 if k != "mapped fault" else 0.8))
        figs = {}
        if len(det):
            f1 = new_figure(9, 4.2)
            for i, k in enumerate(("straight contact", "survey lineament")):
                sub = det[det["kind"] == k]
                ax = f1.add_subplot(1, 2, i + 1, projection="polar")
                if len(sub):
                    lin.rose(ax, sub, color=colors[k])
                ax.set_title(tr(k) + f" (n = {len(sub)})", fontsize=9)
            figs["rose_diagrams"] = f1
        counts = det["kind"].value_counts().to_dict() if len(det) else {}
        summary = dict(run=run_id, lineaments=len(det), **{f"n_{k.replace(' ', '_')}": int(v) for k, v in counts.items()},
                       total_km=round(float(det.geometry.length.sum() / 1000), 1) if len(det) else 0)
        tables = {"lineaments": det.drop(columns=det.geometry.name)}
        text = ""
        if r["scores"] is not None and len(r["scores"]):
            tables["scores_vs_reference"] = r["scores"]
            s = r["scores"].iloc[0]
            summary.update(recall=s["recall"], recall_chance=s["recall_chance"], precision=s["precision"],
                           precision_chance=s["precision_chance"])
            text = tr("Against the reference faults: recall {r:.2f} (chance {rc:.2f}), precision {p:.2f} (chance "
                      "{pc:.2f}). A lift well above 1 means the candidates carry structural information.",
                      r=s["recall"], rc=s["recall_chance"], p=s["precision"], pc=s["precision_chance"])
        self.win.show_report(tr("Lineament / fault detection — {run}", run=run_id), summary, tables, figs, folder,
                             text=text)


# ============================================================================================ alteration
class AlterationDialog(BaseDialog):
    def __init__(self, win):
        super().__init__(tr("Hydrothermal alteration mapping"),
                         tr("K and U enrichment relative to the immobile Th and to the normal level of the host unit: "
                            "Th-normalised Kd / Ud, F = K·eU/eTh and robust z-scores per geological unit. In "
                            "sedimentary terrain the host matters most (shale is K-rich, sandstone and limestone are "
                            "K-poor): with a geological map every unit is normalised on its own. Anomalies are related "
                            "to the mapped faults (fluid pathways) by distance bands."), win, ok_text=tr("Run"))
        self.win = win
        st = win.store
        g = QGroupBox(tr("Inputs"))
        f = QFormLayout(g)
        self.k = form_row(f, "K", LayerCombo(st, "raster"))
        self.th = form_row(f, "eTh", LayerCombo(st, "raster"))
        self.u = form_row(f, "eU", LayerCombo(st, "raster"))
        for cb, words in ((self.k, ("k_", "k ", "potass")), (self.th, ("th",)), (self.u, ("u_", "u ", "uran"))):
            for l in st.rasters():
                n = l.name.lower()
                if n in (words[0].strip("_ "),) or any(n.startswith(w) for w in words):
                    if not (cb is self.k and n.startswith("k") and "th" in n):
                        cb.set_layer(l)
                        break
        self.geology = form_row(f, tr("Geological map (host units)"), LayerCombo(st, "polygon", allow_none=True),
                                tr("Recommended: indicators are normalised within every unit"))
        self.field = form_row(f, tr("Unit field"), ColumnCombo(None, numeric=False))
        self.faults = form_row(f, tr("Faults (optional)"), LayerCombo(st, "line", allow_none=True))
        self.body.addWidget(g)
        g = QGroupBox(tr("Parameters"))
        f = QFormLayout(g)
        self.style = form_row(f, tr("Alteration style"), combo({"potassic": "Potassic / sericitic (K enrichment)",
                                                               "uranium": "Uranium enrichment",
                                                               "k_and_u": "K and U enrichment"}, "potassic"))
        self.zmin = form_row(f, tr("Anomaly threshold (robust z)"), spin(2.0, 0.5, 10, 1, 0.25))
        self.area = form_row(f, tr("Minimum anomaly area (m²)"), spin(0, 0, 1e9, 0, 10000, special=tr("4 cells")))
        self.selftest = form_row(f, tr("Sensitivity self-test"), QCheckBox(tr("inject K halos along faults")),
                                 tr("Raises K by 25–200 % around a quarter of the faults (or random lines) of the REAL "
                                    "grids and reports how much of it is recovered — the minimum detectable "
                                    "enrichment for this survey and these settings"))
        self.selftest.setChecked(True)
        self.body.addWidget(g)
        self.geology.currentIndexChanged.connect(self._fields)
        geo = _find_layer(st, "polygon", ("geolog", "original"))
        if geo is not None:
            self.geology.set_layer(geo)
        fl = _find_layer(st, "line", ("fault",))
        if fl is not None:
            self.faults.set_layer(fl)
        self._fields()
        self.resize(600, 640)

    def _fields(self):
        g = self.geology.layer()
        self.field.set_frame(g.gdf if g is not None else None)
        _pick_field(self.field)

    def validate(self):
        if None in (self.k.layer(), self.th.layer(), self.u.layer()):
            return tr("Choose the K, eTh and eU grids (Process ▸ Gridding).")
        return None

    def accept(self):
        super().accept()
        layers = [self.k.layer(), self.th.layer(), self.u.layer()]
        geo = self.geology.layer()
        a = dict(geo=geo.gdf.copy() if geo is not None else None, field=self.field.column() if geo else None,
                 faults=self.faults.layer().gdf.copy() if self.faults.layer() is not None else None,
                 style=self.style.currentData(), zmin=self.zmin.value(), area=self.area.value(),
                 test=self.selftest.isChecked())

        def job(progress):
            progress(5, "loading grids")
            d, grid = load_rasters(layers)
            K, Th, U = (d[l.name] for l in layers)
            geo_ = a["geo"]
            if geo_ is not None and geo_.crs is not None and grid.crs is not None and geo_.crs != grid.crs:
                geo_ = geo_.to_crs(grid.crs)
            progress(20, "indicators")
            res = alt.run(K, Th, U, grid, geo_, a["field"], a["style"], a["zmin"], a["area"], faults=a["faults"])
            if a["test"]:
                progress(60, "sensitivity self-test")
                res["tables"]["sensitivity_self_test"] = alt.self_test(K, Th, U, grid, geo_, a["field"], a["faults"],
                                                                       z_min=a["zmin"], style=a["style"])
            res["grid"] = grid
            return res

        self.win.run_task(job, self._done, tr("Alteration mapping"))

    def _done(self, r):
        grid = r["grid"]
        run_id, folder = self.win.new_run("alteration")
        for k in ("F", "Ud", "Kd"):
            self.win.add_result_raster(f"{run_id}_{k}", r["grids"][k], grid, folder=folder, cmap="RdYlBu_r",
                                       visible=False, description=alt.INDICATORS.get(k, k))
        self.win.add_result_raster(f"{run_id}_index", r["grids"]["index"], grid, folder=folder, cmap="inferno",
                                   description="Composite alteration index (mean positive robust z)")
        if len(r["polygons"]):
            self.win.add_result_vector(f"{run_id}_anomalies", r["polygons"], folder=folder,
                                       style=dict(facecolor="none", edgecolor="#ff1744", linewidth=1.4))
        figs = {}
        fa = r["tables"].get("fault_association")
        if fa is not None and len(fa):
            f1 = new_figure(7, 3.5)
            ax = f1.add_subplot(111)
            ax.bar(fa["band"], fa["enrichment"], color=theme.ACCENT)
            ax.axhline(1.0, color=theme.MUTED, lw=1, ls="--")
            ax.set_ylabel(tr("anomaly density / mean"))
            ax.set_title(tr("Association of the anomalies with the faults"))
            ax.tick_params(axis="x", labelsize=7)
            figs["fault_association_plot"] = f1
        stt = r["tables"].get("sensitivity_self_test")
        if stt is not None and len(stt):
            f2 = new_figure(6, 3.5)
            ax = f2.add_subplot(111)
            ax.plot(stt["k_gain_pct"], stt["recall"], "o-", color=theme.ACCENT, label=tr("recall"))
            ax.plot(stt["k_gain_pct"], stt["precision"], "s--", color=theme.WARN, label=tr("precision"))
            ax.set_xlabel(tr("injected K enrichment (%)"))
            ax.set_ylim(0, 1.05)
            ax.legend()
            ax.set_title(tr("Detection sensitivity (synthetic halos on the real grids)"))
            figs["sensitivity_plot"] = f2
        tables = dict(r["tables"])
        if len(r["polygons"]):
            tables["anomalies"] = r["polygons"].drop(columns=r["polygons"].geometry.name)
        self.win.show_report(tr("Hydrothermal alteration — {run}", run=run_id), dict(run=run_id, **r["summary"]),
                             tables, figs, folder,
                             text=tr("Anomalies are ranked by their mean index. Check them against the host unit "
                                     "(a K high in shale is lithology, not alteration) and against the faults."))
