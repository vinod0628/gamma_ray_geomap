"""Build the GammaRay Studio demo projects from demo_data/<area>/processed/.

    .venv\\Scripts\\python.exe python\\tools\\make_demo_projects.py [area ...]

Each project is written to demo_data/<area>/project/ (survey as GeoPackage + project file referencing the processed
geology, DEM and fault layers). The application copies a demo project into a folder chosen by the user, so the demo
data itself is never modified.
"""
from __future__ import annotations

import os
import shutil

import numpy as np
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = HERE.parent
AREAS = {
    # area: (label field of the geology, survey name)
    "usgs_ironton_missouri": ("UNIT", "ironton_survey"),
    "ireland_donegal": ("LITHGRP", "donegal_survey"),
    "curnamona_mt_painter": ("LITHGRP", "mt_painter_survey"),
}


KEY_STYLE = dict(facecolor="none", edgecolor="#d500f9", color="#d500f9", linewidth=1.4)


def _categorized(layer, field, values, sym):
    cats = sym.build_categories(np.asarray(sorted(set(values)), dtype=object), "unique", cmap="tab20")
    for c in cats:
        c["edgecolor"] = "#404040"
    layer.renderer = "categorized"
    layer.categorized = dict(field=field, method="unique", cmap="tab20", classes=cats)
    layer.opacity = 0.55


def build_demo_project(area_dir, label_field: str = None) -> Path:
    """ONE demo project per area, demo_data/<area>/project/<area>.grs.json: survey, DEM and the ORIGINAL
    (preliminary) geological map with all four error types of demo_data/<area>/cases/ (make_cases.py), the
    incomplete fault map; hidden: the true (published) map and faults, the field check points and the four answer
    keys. Opening the demo copies the project into a new folder, so the demo data are never modified."""
    from core.layers import LayerStore, RasterLayer, SurveyLayer, VectorLayer
    from core import symbology as sym
    from gamma import survey
    area_dir = Path(area_dir)
    area = area_dir.name
    label_field = label_field or AREAS.get(area, ("UNIT", ""))[0]
    proc = area_dir / "processed"
    cases = area_dir / "cases"
    out = area_dir / "project"
    if out.exists():
        shutil.rmtree(out)
    (out / "data").mkdir(parents=True)
    (out / "results").mkdir()
    truth = VectorLayer.from_file(str(proc / "geology.shp"))
    crs = truth.gdf.crs
    df, _ = survey.read_survey_file(str(proc / "gamma.csv"))
    df = survey.standardize(df, survey.guess_roles(df.columns))
    gdf = survey.to_geodataframe(df, crs=crs)
    name = AREAS.get(area, (None, f"{area}_survey"))[1]
    sl = SurveyLayer(name, gdf, meta=dict(file=str(proc / "gamma.csv"),
                                          notes=["z = ground elevation (m); TC = dose rate (nGy/h)"]))
    sl.save(str(out / "data" / f"{name}.gpkg"))
    sl = SurveyLayer(name, gdf.copy(), source=str(out / "data" / f"{name}.gpkg"), meta=dict(sl.meta))
    orig_file = cases / "geology_original.shp"
    units = set(truth.gdf[label_field].astype(str))
    if orig_file.exists():
        units |= set(VectorLayer.from_file(str(orig_file)).gdf[label_field].astype(str))

    store = LayerStore()                             # bottom first (each add goes on top)
    dem = RasterLayer.from_file(str(proc / "dem.tif"))
    dem.cmap = "terrain"
    store.add(dem)
    truth.name = "geology_TRUE (reference for validation)"
    _categorized(truth, label_field, units, sym)
    truth.visible = False
    store.add(truth)
    if (proc / "faults.shp").exists():
        tf = VectorLayer.from_file(str(proc / "faults.shp"), style=dict(color="#7b1fa2", linewidth=0.9))
        tf.name = "TRUE_fault_map (reference)"
        tf.visible = False
        store.add(tf)
    for key in sorted((cases / "answer_key").glob("*.shp")) if (cases / "answer_key").is_dir() else []:
        kl = VectorLayer.from_file(str(key), style=dict(KEY_STYLE))
        kl.name = "ANSWER_KEY_" + key.stem
        kl.visible = False
        store.add(kl)
    if orig_file.exists():
        orig = VectorLayer.from_file(str(orig_file))
        orig.name = "geology_original"
        _categorized(orig, label_field, units, sym)
        store.add(orig)
    ff = cases / "faults_original.shp"
    if ff.exists():
        fl = VectorLayer.from_file(str(ff), style=dict(color="#d32f2f", linewidth=0.9))
        fl.name = "faults"
        store.add(fl)
    if (cases / "ground_survey.shp").exists():
        gs_ = VectorLayer.from_file(str(cases / "ground_survey.shp"),
                                    style=dict(color="#ffd600", edgecolor="#000000", markersize=16, marker="o"))
        gs_.name = "ground_survey"
        store.add(gs_)
    if (cases / "field_checkpoints.shp").exists():
        cp = VectorLayer.from_file(str(cases / "field_checkpoints.shp"),
                                   style=dict(color="#ffffff", edgecolor="#000000", markersize=10, marker="^"))
        cp.name = "field_checkpoints"
        cp.visible = False
        store.add(cp)
    store.add(sl)
    store.crs = store.layers[0].crs
    path = out / f"{area}.grs.json"
    store.save_project(str(path), name=area)
    return path


def main(argv):
    areas = argv or list(AREAS)
    for a in areas:
        d = ROOT / "demo_data" / a
        if not (d / "processed").is_dir():
            print(f"skip {a}: no processed data")
            continue
        p = build_demo_project(d)
        print(f"{a}: {p}")


if __name__ == "__main__":
    main(sys.argv[1:])
