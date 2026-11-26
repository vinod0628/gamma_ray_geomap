"""Build the GammaRay Studio Windows release.

    .venv\\Scripts\\python.exe python\\packaging\\build_release.py [--skip-build] [--no-zip] [--keep-work]
    (or build_release.bat in the repository root)

All outputs go to distribute\\ (build\\, dist\\, release\\) in the repository root:
1. PyInstaller one-folder build  -> distribute\\dist\\GammaRayStudio\\ (GammaRayStudio.exe + _internal\\)
2. add demo data (processed layers + demo projects), docs\\basis, README.txt
3. self-test the built exe headless (synthetic survey -> full processing chain, ML map, validation)
4. zip                           -> distribute\\release\\GammaRay_Studio_<version>_win64.zip
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]          # python/
ROOT = SRC.parent                                  # repository root (demo_data/, docs/)
sys.path.insert(0, str(SRC))
from version import APP_NAME, EXE_NAME, VERSION  # noqa: E402

OUT = ROOT / "distribute"
DIST = OUT / "dist"
WORK = OUT / "build"
RELEASE = OUT / "release"
APP_DIR = DIST / EXE_NAME
DEMOS = ["usgs_ironton_missouri", "ireland_donegal", "curnamona_mt_painter"]


def step(msg):
    print(f"\n=== {msg}", flush=True)


def stop_running_app():
    if os.name != "nt":
        return
    ps = (f"Get-Process -Name '{EXE_NAME}' -ErrorAction SilentlyContinue | "
          f"Where-Object {{ $_.Path -like '{DIST}\\*' }} | Stop-Process -Force")
    subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=False)


def build():
    step(f"PyInstaller build of {APP_NAME} {VERSION}")
    stop_running_app()
    for d in (APP_DIR, WORK):
        if d.exists():
            shutil.rmtree(d)
    t0 = time.time()
    cmd = [sys.executable, "-m", "PyInstaller", str(SRC / "packaging" / "gamma_studio.spec"), "--noconfirm",
           "--clean", "--distpath", str(DIST), "--workpath", str(WORK), "--log-level", "WARN"]
    subprocess.run(cmd, check=True, cwd=SRC)
    print(f"built in {time.time() - t0:.0f}s -> {APP_DIR}")


def add_payload():
    step("Adding demo data, docs and README")
    demo_dst = APP_DIR / "demo_data"
    for name in DEMOS:
        for part in ("processed", "cases", "project"):
            src = ROOT / "demo_data" / name / part
            dst = demo_dst / name / part
            if dst.exists():
                shutil.rmtree(dst)
            if src.exists():
                shutil.copytree(src, dst)
    if (ROOT / "demo_data" / "README.md").exists():
        shutil.copy2(ROOT / "demo_data" / "README.md", demo_dst / "README.md")
    docs = APP_DIR / "docs" / "basis"
    if docs.exists():
        shutil.rmtree(docs)
    shutil.copytree(ROOT / "docs" / "basis", docs)
    if (ROOT / "docs" / "manual.pdf").exists():                 # Help > User manual opens docs\manual.pdf
        shutil.copy2(ROOT / "docs" / "manual.pdf", APP_DIR / "docs" / "manual.pdf")
    else:
        print("WARNING: docs/manual.pdf not found - run python/tools/make_manual.py first")
    (APP_DIR / "README.txt").write_text(f"""{APP_NAME} {VERSION} - gamma-ray spectrometric data processing
=====================================================================

Start:   double-click "{EXE_NAME}.exe", then Project > New project... (choose a project folder)
Demo:    Project > Open demo project > Ironton (USGS) / Donegal (Ireland) / Mt Painter (Australia)
         (test case: the original geological map has 4 errors - Q3-Q4 cover, wrong lithology,
          wrong boundaries, missing faults; the true map and answer keys are hidden layers)
         (the demo is copied into a project folder of your choice; results go to <project>\\results\\)
Manual:  docs\\manual.pdf  (also Help > User manual inside the application); methodology: docs\\basis\\*.md

Requirements: Windows 10/11 64-bit. No Python installation needed.
Keep the folder structure: "{EXE_NAME}.exe" needs the "_internal" folder beside it.
Command line: "{EXE_NAME}.exe" [project folder] | --version | --selftest report.txt

Demo data: GSI Tellus (CC BY 4.0), USGS (public domain), Geoscience Australia / SA government
(CC BY 4.0), Copernicus GLO-30 DEM - see demo_data\\README.md for sources and attribution.
""", encoding="utf-8")


def selftest():
    step("Self-test of the built executable (headless)")
    exe = APP_DIR / f"{EXE_NAME}.exe"
    report = WORK / "selftest_report.txt"
    report.parent.mkdir(parents=True, exist_ok=True)
    if report.exists():
        report.unlink()
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen",
               QT_QPA_FONTDIR=os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts"))
    for k in ("PYTHONPATH", "PYTHONHOME"):
        env.pop(k, None)
    t0 = time.time()
    proc = subprocess.Popen([str(exe), "--selftest", str(report)], env=env, cwd=APP_DIR)
    try:
        code = proc.wait(timeout=900)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
        code = "timeout"
    text = report.read_text(encoding="utf-8") if report.exists() else "(no report written)"
    print(text)
    print(f"exit code {code}, {time.time() - t0:.0f}s")
    if code != 0 or "SELFTEST OK" not in text:
        log = Path(os.environ.get("LOCALAPPDATA", "")) / "GammaRay Studio" / "gammaray_studio.log"
        if log.exists():
            print("--- tail of", log)
            print("".join(log.read_text(encoding="utf-8", errors="replace").splitlines(True)[-30:]))
        raise SystemExit("SELF-TEST FAILED")


def make_zip():
    step("Creating release zip")
    RELEASE.mkdir(parents=True, exist_ok=True)
    base = RELEASE / f"{APP_NAME.replace(' ', '_')}_{VERSION}_win64"
    zip_path = shutil.make_archive(str(base), "zip", root_dir=DIST, base_dir=EXE_NAME)
    print(f"{zip_path}  ({Path(zip_path).stat().st_size / 1e6:.0f} MB)")
    return zip_path


def folder_size(p: Path) -> float:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1e6


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skip-build", action="store_true", help="reuse dist/ (only payload, test, zip)")
    ap.add_argument("--no-zip", action="store_true")
    ap.add_argument("--keep-work", action="store_true", help="keep the build/ work folder")
    a = ap.parse_args()
    if not a.skip_build:
        build()
    add_payload()
    selftest()
    print(f"\napplication folder: {APP_DIR}  ({folder_size(APP_DIR):.0f} MB)")
    if not a.no_zip:
        make_zip()
    if not a.keep_work and WORK.exists():
        shutil.rmtree(WORK)
    print("\nRELEASE OK")


if __name__ == "__main__":
    main()
