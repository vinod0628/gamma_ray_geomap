"""Prepare the offline installation package: all wheels + Python / VC++ installers in the shared wheel store
E:\\python_packages\\ (common to all projects; override with the PYTHON_PACKAGES environment variable).

Run on a PC WITH internet (prepare_offline.bat does this); then copy the repository folder and the wheel store
to the offline PC and run install_env.bat there.

    python python\\tools\\build_offline_env.py [--relock] [--no-runtime]

--relock      re-resolve requirements.txt in a temporary venv and rewrite requirements-lock.txt first
--no-runtime  do not download the Python 3.10.11 and VC++ runtime installers

Wheels are downloaded for Windows x64 / CPython 3.10 only (``--only-binary :all:``), so the result installs with
``pip install --no-index --find-links E:\\python_packages``.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]           # python/
ROOT = SRC.parent
WHL = Path(os.environ.get("PYTHON_PACKAGES") or r"E:\python_packages")   # shared by all projects
RUNTIME = WHL / "runtime"
REQ = SRC / "requirements.txt"
LOCK = SRC / "requirements-lock.txt"
PY_URL = "https://www.python.org/ftp/python/3.10.11/python-3.10.11-amd64.exe"
VC_URL = "https://aka.ms/vs/17/release/vc_redist.x64.exe"


def run(cmd):
    print(">", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True)


def relock(python: str):
    tmp = Path(tempfile.mkdtemp(prefix="grs_lock_"))
    try:
        run([python, "-m", "venv", tmp / "venv"])
        vpy = tmp / "venv" / "Scripts" / "python.exe"
        run([vpy, "-m", "pip", "install", "--upgrade", "pip", "wheel", "-q"])
        run([vpy, "-m", "pip", "install", "-r", REQ, "-q"])
        out = subprocess.run([str(vpy), "-m", "pip", "freeze"], check=True, capture_output=True, text=True).stdout
        LOCK.write_text(out, encoding="utf-8")
        print(f"wrote {LOCK}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def download(url: str, dst: Path):
    if dst.exists() and dst.stat().st_size > 1_000_000:
        print(f"  {dst.name} already present")
        return
    print(f"  downloading {url}")
    with urllib.request.urlopen(url, timeout=120) as r, open(dst, "wb") as fh:
        shutil.copyfileobj(r, fh)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--relock", action="store_true")
    ap.add_argument("--no-runtime", action="store_true")
    a = ap.parse_args()
    py = sys.executable
    if sys.version_info[:2] != (3, 10):
        print(f"note: running on Python {sys.version.split()[0]}; wheels are still fetched for CPython 3.10")
    if a.relock or not LOCK.exists():
        relock(py)
    WHL.mkdir(exist_ok=True)
    common = ["--only-binary", ":all:", "--platform", "win_amd64", "--python-version", "3.10",
              "--implementation", "cp", "-d", WHL]
    run([py, "-m", "pip", "download", "pip", "wheel", "setuptools", *common])
    run([py, "-m", "pip", "download", "--no-deps", "-r", LOCK, *common])
    if not a.no_runtime:
        RUNTIME.mkdir(exist_ok=True)
        download(PY_URL, RUNTIME / "python-3.10.11-amd64.exe")
        download(VC_URL, RUNTIME / "vc_redist.x64.exe")
    n = len(list(WHL.glob("*.whl")))
    size = sum(f.stat().st_size for f in WHL.rglob("*") if f.is_file()) / 1e6
    print(f"\nOFFLINE PACKAGE READY: {n} wheels, {size:.0f} MB in {WHL}")


if __name__ == "__main__":
    main()
