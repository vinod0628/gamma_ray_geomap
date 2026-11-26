"""Process ▸ Smooth geological contacts: re-smooth the contacts of a polygon map (refined map, original map …) with a
chosen smoothing length. Neighbouring polygons stay seamless; all attributes are kept; the result is a new layer, so
several lengths can be compared side by side."""
from __future__ import annotations

import logging

import pandas as pd

from PyQt5.QtWidgets import QFormLayout, QGroupBox

from gamma.mapping.smooth import smooth_layer
from gui.widgets import BaseDialog, ColumnCombo, LayerCombo, form_row, hint, spin
from i18n import tr

log = logging.getLogger("gamma")


class SmoothContactsDialog(BaseDialog):
    def __init__(self, win):
        super().__init__(tr("Smooth geological contacts"),
                         tr("Smooths every contact along its length with a Gaussian of the given smoothing length: "
                            "cell steps and small zig-zags disappear, the regional course of the contact is kept. "
                            "Points where three units meet stay fixed and neighbouring polygons keep sharing the same "
                            "line (no gaps or overlaps). The result is added as a new layer."), win,
                         ok_text=tr("Smooth"))
        self.win = win
        g = QGroupBox(tr("Contacts"))
        f = QFormLayout(g)
        self.layer = form_row(f, tr("Polygon map"), LayerCombo(win.store, "polygon"))
        for i in range(self.layer.count()):
            if self.layer.itemText(i).endswith("_geomap"):
                self.layer.setCurrentIndex(i)
        self.length = form_row(f, tr("Smoothing length (m)"), spin(300.0, 10.0, 1e5, 0, 50),
                               tr("About the wavelength of the bends that are removed. Typical: 1–2 cells of the "
                                  "survey grid (contact detail the survey can resolve) up to ½ line spacing × map "
                                  "scale factor for a generalised map. Larger values give smoother contacts and "
                                  "round off small polygons."))
        self.simplify = form_row(f, tr("Pre-simplify (m)"), spin(0.0, 0.0, 1e4, 0, 10, special=tr("off")),
                                 tr("Removes vertex noise before smoothing (optional)"))
        self.faults = form_row(f, tr("Faults (optional)"), LayerCombo(win.store, "line", allow_none=True),
                               tr("Where a fault separates two units the contact is snapped to the fault trace "
                                  "(within ± half the smoothing length) — the fault IS the contact there."))
        for i in range(self.faults.count()):
            t = self.faults.itemText(i).lower()
            if t.endswith("_faults") or (t.startswith("fault") and not any(x in t for x in ("true", "answer"))):
                self.faults.setCurrentIndex(i)
        self.field = form_row(f, tr("Unit field (for faults)"), ColumnCombo(None, numeric=False))
        self.layer.currentIndexChanged.connect(self._fill_field)
        self._fill_field()
        self.body.addWidget(g)
        self.body.addWidget(hint(tr("Tip: run it with 2–3 lengths (e.g. 150, 300, 600 m) and compare the layers; "
                                    "the ML map dialog has the same setting (Contact smoothing).")))
        self.resize(560, 360)

    def _fill_field(self):
        lyr = self.layer.layer()
        self.field.set_frame(lyr.gdf if lyr is not None else None)
        for name in ("unit", "UNIT", "LITHGRP", "lithology"):
            i = self.field.findData(name)
            if i >= 0:
                self.field.setCurrentIndex(i)
                break

    def validate(self):
        return None if self.layer.layer() is not None else tr("Choose a polygon layer.")

    def accept(self):
        super().accept()
        src = self.layer.layer()
        fl = self.faults.layer()
        self.job_args = (src, src.gdf.copy(), self.length.value(), self.simplify.value(),
                         fl.gdf.copy() if fl is not None else None, self.field.column())
        self.win.run_task(self.run_job, self.on_done, tr("Smooth contacts"))

    def run_job(self, progress=None):
        src, gdf, length, simp, faults, field = self.job_args
        if progress:
            progress(10, "smoothing")
        out = smooth_layer(gdf, length, simp)
        if faults is not None and len(faults) and field and field in out.columns:
            from gamma.mapping.smooth import snap_to_faults
            if progress:
                progress(70, "snapping contacts to faults")
            snapped, km = snap_to_faults(out, faults, field, tol_m=max(length / 2.0, 50.0))
            if km:
                # other attributes: from the smoothed polygon with the largest overlap (the unit is the snapped one)
                import geopandas as gpd
                import numpy as np
                from gamma.mapping.smooth import _source_of_faces
                extra = [c for c in out.columns if c not in (field, out.geometry.name)]
                if extra:
                    best = _source_of_faces(np.asarray(snapped.geometry, dtype=object),
                                            np.asarray(out.geometry, dtype=object))
                    attrs = out[extra].iloc[np.maximum(best, 0)].reset_index(drop=True)
                    snapped = gpd.GeoDataFrame(pd.concat([snapped[[field]].reset_index(drop=True), attrs], axis=1),
                                               geometry=list(snapped.geometry), crs=snapped.crs)
                out = snapped
        return out

    def on_done(self, out):
        src, _gdf, length, _s, _f, _fld = self.job_args
        run_id, folder = self.win.new_run("smooth")
        name = self.win.store.unique_name(f"{src.name}_smooth{int(length)}m")
        style = dict(getattr(src, "style", {}) or {})
        lyr = self.win.add_result_vector(name, out, folder=folder, style=style or None)
        if getattr(src, "renderer", None) == "categorized" and getattr(src, "categorized", None):
            lyr.renderer = "categorized"
            lyr.categorized = dict(src.categorized)
            self.win.store.changed.emit()
        log.info("Smoothed contacts of %s (length %.0f m): %d polygons → %s", src.name, length, len(out), name)
