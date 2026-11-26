"""Optimise the ML refinement parameters per demo project (combined test case: the original map has all four error
types; scored against the true map).

    .venv\\Scripts\\python.exe python\\tools\\optimize_geomap.py --area usgs_ironton_missouri [--rounds 2]

Coordinate search: start from the recommended settings (benchmark variant "recommended" = pipeline.RECOMMENDED as
used by the GUI); for each parameter try the alternative values (all other parameters fixed), keep the best overall
accuracy against the true map; repeat ``--rounds`` times. Results:

    demo_data/<area>/cases/optimum_parameters.json   best parameters, accuracy, history
    %TEMP%/grs_benchmark/optimize_<area>.csv          every run (all benchmark metrics)

NOTE: the objective uses the TRUE map — possible only in a test case. In a real project use the recommended
settings (or the optimum of the most similar demo area) and the spatial cross-validation / field check points.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import benchmark_geomap as B  # noqa: E402

SPACE = [
    ("min_change_width_m", [0.0, 300.0, -1.0]),        # auto (1.25 L) / 2 cells / off
    ("target_precision", [0.9, 0.8, 0.7]),
    ("pair_lr_min", [5.0, 2.0, 0.0]),
    ("candidate_radius_m", [-1.0, 3000.0, 6000.0]),    # auto / 3 km / 6 km
    ("legacy_evidence", [True, False]),
    ("mrf_beta", [1.0, 2.0]),
    ("audit_apply", [False, True]),
    ("feature_selection", [False, True]),
    ("features", ["BASE", "GEN"]),                     # 12 layers / all generated gamma grids + terrain
]
DEFAULTS = dict(min_change_width_m=0.0, target_precision=0.9, pair_lr_min=5.0, candidate_radius_m=-1.0,
                legacy_evidence=True, mrf_beta=1.0, audit_apply=False, feature_selection=False,
                features="BASE")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--area", required=True, choices=list(B.AREAS))
    ap.add_argument("--rounds", type=int, default=2)
    a = ap.parse_args()
    B.CASE.update(name="combined", faults="original")
    start = dict(B.VARIANTS["recommended"])
    start["polygon_audit"] = True
    best = {**DEFAULTS, **start}
    rows, history = [], []
    t0 = time.time()

    def run(cands):
        for n, c in cands.items():
            B.VARIANTS[n] = c
        rr = B.evaluate_area(a.area, list(cands))
        base = rr[0]
        out = {r["variant"]: r for r in rr[1:]}
        for r in rr[1:]:
            rows.append(r)
        pd.DataFrame(rows).to_csv(B.CACHE / f"optimize_{a.area}.csv", index=False)
        return base, out

    base, out = run({"start": dict(best)})
    best_r = out["start"]
    history.append(dict(step="start (recommended)", oa=best_r["oa"]))
    print(f"### start OA {best_r['oa']:.4f} (original map {base['oa']:.4f})", flush=True)
    for rnd in range(a.rounds):
        improved = False
        for key, values in SPACE:
            cands = {f"r{rnd + 1}_{key}={v}": {**best, key: v} for v in values if v != best.get(key)}
            if not cands:
                continue
            _b, out = run(cands)
            name, r = max(out.items(), key=lambda kv: kv[1]["oa"])
            if r["oa"] > best_r["oa"] + 0.001:
                best = dict(cands[name])
                best_r = r
                improved = True
                history.append(dict(step=name, oa=r["oa"]))
                print(f"### {name}: OA {r['oa']:.4f} — accepted", flush=True)
            else:
                print(f"### {key}: no improvement (best alternative {name} OA {r['oa']:.4f})", flush=True)
        if not improved:
            break
    keep = dict(best)
    res = dict(area=a.area, case="combined (all four error types)", grid_cell_m=B.AREAS[a.area][1],
               original_map_oa=round(base["oa"], 4), recommended_oa=round(history[0]["oa"], 4),
               optimum_oa=round(best_r["oa"], 4),
               optimum_points_oa=round(best_r.get("points_oa", float("nan")), 4),
               original_points_oa=round(base.get("points_oa", float("nan")), 4),
               cover_oa=best_r.get("cover_oa"), boundary_oa=best_r.get("boundary_oa"),
               mislabelled_oa=best_r.get("key_oa"), correct_zone_oa=best_r.get("correct_zone_oa"),
               parameters={k: v for k, v in keep.items()}, history=history,
               minutes=round((time.time() - t0) / 60, 1))
    p = B.ROOT / "demo_data" / a.area / "cases" / "optimum_parameters.json"
    p.write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    print("### RESULT " + json.dumps({k: res[k] for k in ("original_map_oa", "recommended_oa", "optimum_oa")}),
          flush=True)
    print(f"written {p}", flush=True)


if __name__ == "__main__":
    main()
