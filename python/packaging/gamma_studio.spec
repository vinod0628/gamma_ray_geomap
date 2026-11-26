# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller recipe for GammaRay Studio (one-folder Windows build).

Run through build_release.bat / python/packaging/build_release.py, or directly from the python folder:
    ..\\.venv\\Scripts\\pyinstaller.exe packaging\\gamma_studio.spec --noconfirm --distpath ..\\distribute\\dist
"""
import os
import sys

from PyInstaller.utils.hooks import collect_all, collect_submodules
from PyInstaller.utils.win32.versioninfo import (FixedFileInfo, StringFileInfo, StringStruct, StringTable,
                                                 VarFileInfo, VarStruct, VSVersionInfo)

SRC = os.path.abspath(os.path.join(SPECPATH, ".."))        # python/
sys.path.insert(0, SRC)
from version import APP_NAME, EXE_NAME, VERSION  # noqa: E402

ICON = os.path.join(SRC, "gui", "resources", "app.ico")
_v = tuple(int(x) for x in VERSION.split(".")) + (0,) * (4 - len(VERSION.split(".")))

version_info = VSVersionInfo(
    ffi=FixedFileInfo(filevers=_v, prodvers=_v, mask=0x3F, flags=0x0, OS=0x40004, fileType=0x1, subtype=0x0),
    kids=[
        StringFileInfo([StringTable("040904B0", [
            StringStruct("CompanyName", APP_NAME),
            StringStruct("FileDescription", f"{APP_NAME} — gamma-ray spectrometric data processing"),
            StringStruct("FileVersion", VERSION),
            StringStruct("InternalName", EXE_NAME),
            StringStruct("OriginalFilename", f"{EXE_NAME}.exe"),
            StringStruct("ProductName", APP_NAME),
            StringStruct("ProductVersion", VERSION),
        ])]),
        VarFileInfo([VarStruct("Translation", [0x0409, 1200])]),
    ],
)

EXCLUDES = [
    "torch", "tensorflow", "jax", "IPython", "ipykernel", "jupyter", "notebook", "nbformat", "nbconvert",
    "pytest", "_pytest", "tkinter", "PyQt5.QtWebEngineWidgets", "PyQt5.QtWebEngineCore", "PyQt5.QtQml",
    "PyQt5.QtQuick", "PyQt5.Qt3DCore", "PyQt5.QtMultimedia", "PyQt5.QtBluetooth", "PyQt5.QtSql",
    "sphinx", "docutils", "PyInstaller",
]

# dialogs are imported lazily by name (MainWindow.open_tool): collect the whole gui / gamma packages
HIDDEN = collect_submodules("gui") + collect_submodules("gamma") + ["tools.make_demo_projects"]
HIDDEN += ["matplotlib.backends.backend_qt5agg"]
HIDDEN += collect_submodules("sklearn.ensemble") + collect_submodules("sklearn.neural_network") \
    + ["sklearn.svm", "sklearn.neighbors", "sklearn.mixture", "sklearn.cluster", "sklearn.decomposition"]

DATAS = [(os.path.join(SRC, "gui", "resources"), os.path.join("gui", "resources"))]
BINARIES = []
for pkg in ("rasterio", "pyogrio", "pyproj", "shapely", "geopandas", "qtawesome", "skimage"):
    d, b, h = collect_all(pkg)
    DATAS += d
    BINARIES += b
    HIDDEN += [m for m in h if not any(t in m for t in (".tests", "conftest", ".testing"))]

a = Analysis(
    [os.path.join(SRC, "main.py")],
    pathex=[SRC],
    binaries=BINARIES,
    datas=DATAS,
    hiddenimports=HIDDEN,
    hookspath=[],
    runtime_hooks=[os.path.join(SPECPATH, "rthook_gamma.py")],
    excludes=EXCLUDES,
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name=EXE_NAME,
    icon=ICON,
    version=version_info,
    console=False,
    upx=False,
    debug=False,
    strip=False,
)

coll = COLLECT(exe, a.binaries, a.datas, name=EXE_NAME, upx=False, strip=False)
