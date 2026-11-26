"""Accuracy self-test of the ML refinement on the demo projects (no GUI) — the numbers of docs/basis/10 §4.

    .venv\\Scripts\\python.exe python\\tests\\accuracy_selftest.py                  all three demo projects
    .venv\\Scripts\\python.exe python\\tests\\accuracy_selftest.py --area donegal   one project (ironton | donegal | mtpainter)
    .venv\\Scripts\\python.exe python\\tests\\accuracy_selftest.py --quick          without the no-harm test

For each demo project the ML refinement runs on the ORIGINAL map (all four error types) with the recommended settings,
without and with the ground survey, and is scored against the TRUE map (cells) and the field check points. The
no-harm test runs the same on the TRUE map given as original (every change is an error). Results are printed and
written to python/tests/results/accuracy_<date>.txt. Runs on 2 CPUs; about 3–6 minutes per project.
"""
from __future__ import annotations

import argparse
import datetime
import io
import sys
from contextlib import redirect_stdout
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "tools"))
from _limits import limit_cpu  # noqa: E402

AREAS = {"ironton": "usgs_ironton_missouri", "donegal": "ireland_donegal", "mtpainter": "curnamona_mt_painter"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--area", choices=list(AREAS), action="append")
    ap.add_argument("--quick", action="store_true", help="skip the no-harm test")
    a = ap.parse_args()
    print(limit_cpu(2), flush=True)
    import benchmark_geomap as B
    areas = [AREAS[x] for x in (a.area or list(AREAS))]
    rows = []
    for area in areas:
        print(f"\n== {area}: refining the original map (without / with the ground survey) …", flush=True)
        B.CASE.update(name="combined", faults="original")
        buf = io.StringIO()
        with redirect_stdout(buf):
            rr = B.evaluate_area(area, ["recommended", "rec_ground"])
        base = rr[0]
        res = {r["variant"]: r for r in rr[1:]}
        row = dict(area=area, original=base["oa"], default=res["recommended"]["oa"], ground=res["rec_ground"]["oa"],
                   pts_original=base.get("points_oa"), pts_default=res["recommended"].get("points_oa"),
                   pts_ground=res["rec_ground"].get("points_oa"),
                   cover=res["rec_ground"].get("cover_oa"), boundary=res["rec_ground"].get("boundary_oa"),
                   correct=res["rec_ground"].get("correct_zone_oa"))
        if not a.quick:
            print(f"== {area}: no-harm test (true map as original) …", flush=True)
            B.CASE.update(name="case4_noharm", faults="none")
            with redirect_stdout(io.StringIO()):
                nh = B.evaluate_area(area, ["recommended", "rec_ground"])
            row.update(noharm_default=nh[1]["oa"], noharm_ground=nh[2]["oa"])
        rows.append(row)
        print(f"   original map {row['original']:.3f} → refined {row['default']:.3f} → with ground survey "
              f"{row['ground']:.3f}   (check points {row['pts_original']:.3f} → {row['pts_ground']:.3f})"
              + (f"   no-harm {row['noharm_default']:.3f} / {row['noharm_ground']:.3f}" if not a.quick else ""),
              flush=True)
    lines = [f"GammaRay Studio — accuracy self-test {datetime.datetime.now():%Y-%m-%d %H:%M}",
             "Overall accuracy against the TRUE map (cells, 150 m grid); check points = field_checkpoints.shp", "",
             f"{'project':24s} {'original':>9s} {'refined':>9s} {'+ground':>9s} {'pts orig':>9s} {'pts +gr':>9s}"
             + ("" if a.quick else f" {'no-harm':>9s} {'nh +gr':>9s}")]
    for r in rows:
        lines.append(f"{r['area']:24s} {r['original']:9.3f} {r['default']:9.3f} {r['ground']:9.3f} "
                     f"{r['pts_original']:9.3f} {r['pts_ground']:9.3f}"
                     + ("" if a.quick else f" {r['noharm_default']:9.3f} {r['noharm_ground']:9.3f}"))
    lines += ["", "Expected (docs/basis/10 §4): refined 0.695 / 0.746 / 0.752, with ground 0.710 / 0.758 / 0.775, "
                  "no-harm ≥ 0.995."]
    text = "\n".join(lines)
    print("\n" + text, flush=True)
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    f = out / f"accuracy_{datetime.datetime.now():%Y%m%d_%H%M}.txt"
    f.write_text(text + "\n", encoding="utf-8")
    print(f"\nwritten {f}")


if __name__ == "__main__":
    main()
