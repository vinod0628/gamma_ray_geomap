"""Gamma-ray survey data: reading CSV / text / Shapefile / GeoPackage, column roles, line geometry.

A survey is a point table with (at least) the columns

    number, x, y, z, TC, U, Th, K   (+ line: survey / prospect line identifier, a string)

``U`` and ``Th`` are equivalent concentrations (eU, eTh, ppm), ``K`` is potassium in %, ``TC`` the total count
(cps) or air-absorbed dose rate (nGy/h), ``z`` the elevation (or sensor altitude). Real files use many different
names (``eU``, ``U_ppm``, ``URAN``, ``POTA`` …): :func:`guess_roles` maps file columns to these *roles*, the import
dialog lets the user correct the mapping, and :func:`standardize` renames them to the canonical names.

Everything here is GUI-free (pure pandas / geopandas) so it is usable from scripts and tests.
"""
from __future__ import annotations

import csv
import io
import os
import re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

ROLES = ("number", "x", "y", "z", "TC", "U", "Th", "K", "line")
CHANNELS = ("TC", "U", "Th", "K")                 # radiometric channels
ROLE_LABELS = {"number": "Point number / ID", "x": "X (easting / longitude)", "y": "Y (northing / latitude)",
               "z": "Z (elevation)", "TC": "TC (total count / dose rate)", "U": "U (eU, ppm)",
               "Th": "Th (eTh, ppm)", "K": "K (%)", "line": "Line (prospect / flight line)"}
UNITS = {"TC": "cps / nGy·h⁻¹", "U": "ppm eU", "Th": "ppm eTh", "K": "%", "z": "m"}

# lower-case synonyms per role (exact match after normalising; then prefix match)
_SYNONYMS: Dict[str, Sequence[str]] = {
    "number": ("number", "no", "num", "id", "fid", "pointid", "point_id", "point", "station", "stn", "pt", "seq",
               "sample", "sampleid", "fiducial", "fid_no", "obs", "objectid"),
    "x": ("x", "easting", "east", "e", "xcoord", "x_coord", "utm_e", "utme", "x_utm", "xm", "longitude", "lon",
          "long", "lng", "x_mga", "mga_e", "x_gda", "x_itm", "itm_e"),
    "y": ("y", "northing", "north", "n", "ycoord", "y_coord", "utm_n", "utmn", "y_utm", "ym", "latitude", "lat",
          "y_mga", "mga_n", "y_gda", "y_itm", "itm_n"),
    "z": ("z", "elev", "elevation", "alt", "altitude", "height", "dem", "h", "topo", "gps_z", "gpsz", "zm",
          "elev_m", "radalt", "terrain"),
    "TC": ("tc", "total", "totalcount", "total_count", "tc_cps", "tc_ndose", "dose", "doserate", "dose_rate",
           "adr", "ngy", "ngyh", "tc_nr", "tc_corr", "totcount", "tot", "tc_ngyh", "exposure", "air_dose"),
    "U": ("u", "eu", "u_ppm", "eu_ppm", "uran", "uranium", "u_ppm_corr", "eu_corr", "ucorr", "u_nasvd", "eu_ppm_f",
          "u_conc", "ueq"),
    "Th": ("th", "eth", "th_ppm", "eth_ppm", "thor", "thorium", "th_ppm_corr", "eth_corr", "thcorr", "th_conc",
           "theq"),
    "K": ("k", "k_pct", "k_perc", "k_percent", "k_pc", "pota", "potassium", "k_corr", "kcorr", "k_conc", "k40",
          "k_%", "k%"),
    "line": ("line", "line_no", "lineno", "line_id", "lineid", "line_num", "linenumber", "profile", "profile_no",
             "prof", "flight", "flightline", "flight_line", "fl", "traverse", "route", "ln", "survey_line"),
}


def _norm(name: str) -> str:
    s = str(name).strip().lower()
    s = re.sub(r"[\s\-\.\(\)\[\]/]+", "_", s)
    return s.strip("_")


def guess_roles(columns: Sequence[str]) -> Dict[str, Optional[str]]:
    """Best guess of which column plays which role (``None`` = not found). Each column is used once."""
    cols = list(columns)
    norm = {c: _norm(c) for c in cols}
    used, out = set(), {}
    # pass 1: exact synonyms (order of ROLES: number before x so that "id" is not taken by another role)
    for role in ROLES:
        hit = next((c for c in cols if c not in used and norm[c] in _SYNONYMS[role]), None)
        out[role] = hit
        if hit:
            used.add(hit)
    # pass 2: prefix / contains for still-missing radiometric roles (e.g. "eU_ppm_corr", "K_perc_NASVD")
    patterns = {"U": r"^(e)?u(_|$|ppm|ran)", "Th": r"^(e)?th(_|$|ppm|or)", "K": r"^k(_|$|pc|perc|%)",
                "TC": r"^(tc|tot|dose)", "line": r"^(line|prof|flight)", "z": r"^(elev|alt|dem|z_|height)"}
    for role, pat in patterns.items():
        if out.get(role):
            continue
        hit = next((c for c in cols if c not in used and re.search(pat, norm[c])), None)
        out[role] = hit
        if hit:
            used.add(hit)
    return out


# ------------------------------------------------------------------------------------------------ reading
def sniff_delimiter(sample: str) -> str:
    try:
        return csv.Sniffer().sniff(sample, delimiters=",;\t| ").delimiter
    except csv.Error:
        if "\t" in sample:
            return "\t"
        if ";" in sample and "," not in sample:
            return ";"
        return ","


def read_table(path: str, delimiter: Optional[str] = None, skiprows: int = 0,
               nodata: Sequence[float] = (), encoding: Optional[str] = None) -> pd.DataFrame:
    """Read a delimited text file (CSV, TXT, XYZ with a header line). ``delimiter`` None = sniffed; whitespace
    delimited files (``" "``) are read with ``sep=r"\\s+"``. Values in ``nodata`` become NaN."""
    enc = encoding
    if enc is None:
        for e in ("utf-8-sig", "cp1252", "latin-1"):
            try:
                with open(path, encoding=e) as fh:
                    head = fh.read(65536)
                enc = e
                break
            except UnicodeDecodeError:
                continue
    else:
        with open(path, encoding=enc) as fh:
            head = fh.read(65536)
    lines = head.splitlines()[skiprows:skiprows + 20]
    sample = "\n".join(l for l in lines if not l.lstrip().startswith(("/", "#")))
    sep = delimiter or sniff_delimiter(sample)
    kw = dict(sep=r"\s+", engine="python") if sep == " " else dict(sep=sep)
    df = pd.read_csv(path, skiprows=skiprows, encoding=enc, comment=None, **kw)
    df.columns = [str(c).strip().lstrip("/").strip() for c in df.columns]
    if nodata:
        num = df.select_dtypes(include=[np.number]).columns
        for v in nodata:
            df[num] = df[num].mask(np.isclose(df[num].astype(float), float(v)))
    for c in ("*",):                                       # Geosoft dummies in text exports
        df = df.replace(c, np.nan)
    return df


def read_survey_file(path: str, **kw) -> Tuple[pd.DataFrame, Optional[object]]:
    """(table, crs) of a survey file: delimited text -> (DataFrame, None); vector file -> (GeoDataFrame
    without geometry column plus x / y columns from the geometry, its CRS)."""
    ext = os.path.splitext(path)[1].lower()
    if ext in (".shp", ".gpkg", ".geojson", ".json", ".kml", ".gml"):
        from utils.vector_io import read_vector
        gdf = read_vector(path)
        geom = gdf.geometry
        pts = geom.representative_point() if not (geom.geom_type == "Point").all() else geom
        df = pd.DataFrame(gdf.drop(columns=gdf.geometry.name))
        cols_l = {c.lower() for c in df.columns}
        if "x" not in cols_l:
            df.insert(0, "x", pts.x.to_numpy())
        if "y" not in cols_l:
            df.insert(1, "y", pts.y.to_numpy())
        return df, gdf.crs
    return read_table(path, **kw), None


def standardize(df: pd.DataFrame, roles: Dict[str, Optional[str]], negative: str = "keep",
                drop_invalid_xy: bool = True) -> pd.DataFrame:
    """Copy of ``df`` with the role columns renamed to the canonical names (number, x, y, z, TC, U, Th, K, line).

    Other columns are kept (renamed with a suffix if they clash). Missing ``number`` -> 1..n; missing ``line`` ->
    "1" (one line). Radiometric columns become float; ``negative`` = "keep" | "nan" | "zero" (negative
    concentrations are a normal result of spectral stripping of low-count data; IAEA-TECDOC-1363 recommends keeping
    them for statistics and gridding, setting them to NaN/0 only for ratios — see gamma.formula)."""
    out = pd.DataFrame(index=df.index)
    taken = {v for v in roles.values() if v}
    for role in ROLES:
        src = roles.get(role)
        if src and src in df.columns:
            out[role] = df[src]
    if "x" not in out or "y" not in out:
        raise ValueError("X and Y columns are required.")
    for c in df.columns:
        if c in taken:
            continue
        name = c
        while name in out.columns:
            name = f"{name}_src"
        out[name] = df[c]
    for c in ("x", "y", "z") + CHANNELS:
        if c in out:
            out[c] = pd.to_numeric(out[c], errors="coerce").astype(float)
    if "number" not in out:
        out.insert(0, "number", np.arange(1, len(out) + 1))
    if "line" not in out:
        out["line"] = "1"
    out["line"] = out["line"].map(_line_text)
    if drop_invalid_xy:
        ok = np.isfinite(out["x"].to_numpy()) & np.isfinite(out["y"].to_numpy())
        out = out[ok]
    for c in CHANNELS:
        if c in out and negative != "keep":
            neg = out[c] < 0
            out.loc[neg, c] = np.nan if negative == "nan" else 0.0
    order = [c for c in ROLES if c in out] + [c for c in out.columns if c not in ROLES]
    return out[order].reset_index(drop=True)


def _line_text(v) -> str:
    """Line identifiers as clean strings: 1001.0 -> "1001", NaN -> ""."""
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return ""
    if isinstance(v, (float, np.floating)) and float(v).is_integer():
        return str(int(v))
    return str(v).strip()


def to_geodataframe(df: pd.DataFrame, crs=None):
    import geopandas as gpd
    return gpd.GeoDataFrame(df.copy(), geometry=gpd.points_from_xy(df["x"], df["y"]), crs=crs)


def channel_columns(df: pd.DataFrame) -> List[str]:
    return [c for c in CHANNELS if c in df.columns]


def numeric_columns(df: pd.DataFrame, exclude: Sequence[str] = ("number", "x", "y", "geometry")) -> List[str]:
    return [c for c in df.columns if c not in exclude and pd.api.types.is_numeric_dtype(df[c])
            and not pd.api.types.is_bool_dtype(df[c])]


# ------------------------------------------------------------------------------------------------ lines
def natural_key(s: str):
    """Sort key: "L2" < "L10" (numbers inside strings compared as numbers)."""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", str(s))]


def line_ids(df: pd.DataFrame) -> List[str]:
    return sorted(df["line"].astype(str).unique().tolist(), key=natural_key)


def order_along_line(df: pd.DataFrame) -> np.ndarray:
    """Index order of points within each line: by ``number`` (acquisition order) when it increases along the line,
    else by projection on the principal direction of the line."""
    order = []
    for _lid, g in df.groupby("line", sort=False):
        if len(g) < 3:
            order.extend(g.index)
            continue
        xy = g[["x", "y"]].to_numpy(float)
        c = xy - xy.mean(axis=0)
        _u, _s, vt = np.linalg.svd(c, full_matrices=False)
        t = c @ vt[0]
        num = pd.to_numeric(g["number"], errors="coerce").to_numpy(float)
        if np.isfinite(num).all() and abs(np.corrcoef(num, t)[0, 1]) > 0.9:
            order.extend(g.index[np.argsort(num, kind="stable")])
        else:
            order.extend(g.index[np.argsort(t, kind="stable")])
    return np.asarray(order)


def distance_along(xy: np.ndarray) -> np.ndarray:
    """Cumulative distance along an ordered point sequence (first point = 0)."""
    if len(xy) == 0:
        return np.zeros(0)
    d = np.hypot(np.diff(xy[:, 0]), np.diff(xy[:, 1]))
    return np.concatenate([[0.0], np.cumsum(d)])


def line_table(df: pd.DataFrame) -> pd.DataFrame:
    """One row per line: number of points, length, azimuth, mean station spacing."""
    rows = []
    for lid in line_ids(df):
        g = df[df["line"] == lid]
        g = g.loc[order_along_line(g)]
        xy = g[["x", "y"]].to_numpy(float)
        d = distance_along(xy)
        az = np.nan
        if len(xy) > 1:
            dx, dy = xy[-1] - xy[0]
            az = (np.degrees(np.arctan2(dx, dy)) + 360) % 180
        rows.append(dict(line=lid, points=len(g), length_m=float(d[-1]) if len(d) else 0.0,
                         azimuth_deg=float(az), spacing_m=float(np.median(np.diff(d))) if len(d) > 1 else np.nan))
    return pd.DataFrame(rows)


def estimate_spacing(df: pd.DataFrame) -> Tuple[float, float]:
    """(line spacing, along-line station spacing) in map units, robust medians.

    Line spacing: perpendicular distance between the centre lines of neighbouring survey lines, measured on the
    dominant line direction. Falls back to nearest-neighbour statistics when there is only one line."""
    from scipy.spatial import cKDTree
    xy = df[["x", "y"]].to_numpy(float)
    xy = xy[np.isfinite(xy).all(axis=1)]
    if len(xy) < 3:
        return np.nan, np.nan
    tbl = line_table(df)
    station = float(np.nanmedian(tbl["spacing_m"])) if len(tbl) else np.nan
    lines = line_ids(df)
    if len(lines) >= 2:
        t = tbl[tbl["points"] >= 3]
        if len(t):
            # dominant direction weighted by line length (tie lines are fewer / shorter) — axial mean of azimuths
            a2 = np.radians(2 * t["azimuth_deg"].to_numpy(float))
            wts = t["length_m"].to_numpy(float)
            az_deg = (np.degrees(np.arctan2((wts * np.sin(a2)).sum(), (wts * np.cos(a2)).sum())) / 2) % 180
            dev = np.abs(((t["azimuth_deg"] - az_deg) + 90) % 180 - 90)
            lines = [l for l, dv in zip(t["line"], dev) if dv <= 20]       # main lines only (no tie lines)
        else:
            az_deg = 0.0
        az = np.radians(az_deg)
        normal = np.array([np.cos(az), -np.sin(az)])          # perpendicular to direction (sin az, cos az)
        offs = sorted(float(np.median(df.loc[df["line"] == l, ["x", "y"]].to_numpy(float) @ normal))
                      for l in lines)
        gaps = np.diff(offs)
        gaps = gaps[gaps > 1e-6]
        if gaps.size:
            return float(np.median(gaps)), station
    d, _ = cKDTree(xy).query(xy, k=2)
    nn = float(np.median(d[:, 1]))
    return nn, (station if np.isfinite(station) else nn)


def suggest_cell_size(df: pd.DataFrame) -> float:
    """Grid cell size: 1/4 of the line spacing (Minty 1997; IAEA-TECDOC-1363 recommends 1/4–1/5), but not smaller
    than half the station spacing; rounded to a 'nice' number."""
    line_sp, st = estimate_spacing(df)
    if not np.isfinite(line_sp):
        return 100.0
    c = line_sp / 4.0
    if np.isfinite(st):
        c = max(c, st / 2.0)
    return nice_number(c)


def nice_number(v: float) -> float:
    if not np.isfinite(v) or v <= 0:
        return 1.0
    e = 10 ** np.floor(np.log10(v))
    for m in (1, 2, 2.5, 5, 10):
        if v <= m * e * 1.15:
            return float(m * e)
    return float(10 * e)


def read_text_preview(path: str, n: int = 12) -> str:
    try:
        with open(path, encoding="utf-8-sig", errors="replace") as fh:
            return "".join(fh.readline() for _ in range(n))
    except OSError:
        return ""


def make_demo_survey(n_lines: int = 20, n_per_line: int = 200, spacing: float = 100.0, step: float = 20.0,
                     seed: int = 0) -> pd.DataFrame:
    """Synthetic survey (tests / quick start): three 'units' with different K, Th, U and a valley U anomaly."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_lines):
        y = i * spacing
        x = np.arange(n_per_line) * step
        unit = np.where(x < 1300, 0, np.where(x + 0.5 * y < 3200, 1, 2))
        k = np.array([0.8, 2.6, 1.6])[unit] + rng.normal(0, 0.15, x.size)
        th = np.array([5.0, 16.0, 9.0])[unit] + rng.normal(0, 1.2, x.size)
        u = np.array([1.2, 3.8, 2.0])[unit] + rng.normal(0, 0.5, x.size)
        z = 300 + 40 * np.sin(x / 600.0) + 0.02 * y
        valley = np.exp(-((x - 2600) / 120.0) ** 2)
        u += 1.5 * valley                                    # U accumulation in a valley (mobile U)
        z -= 25 * valley
        tc = 13.078 * k + 5.675 * u + 2.494 * th + rng.normal(0, 2, x.size)   # dose rate (IAEA 2003)
        for j in range(x.size):
            rows.append((len(rows) + 1, x[j], y, z[j], tc[j], u[j], th[j], k[j], f"L{100 + i * 10}"))
    return pd.DataFrame(rows, columns=list(ROLES))


def thin_survey(df: pd.DataFrame, target: int = 5000, drop_tie_lines: bool = True) -> Tuple[pd.DataFrame, Dict]:
    """Reduce a survey to about ``target`` points while keeping its line structure: every L-th survey line (in
    across-line order) and every P-th station along each kept line, with L and P chosen so that the across-line
    spacing (L × line spacing) and the along-line spacing (P × station spacing) stay comparable. Tie lines (lines
    oblique to the dominant direction, flown for levelling) are dropped by default. Returns (thinned table, info)."""
    tbl = line_table(df)
    t = tbl[tbl["points"] >= 3]
    a2 = np.radians(2 * t["azimuth_deg"].to_numpy(float))
    w = t["length_m"].to_numpy(float)
    az = (np.degrees(np.arctan2((w * np.sin(a2)).sum(), (w * np.cos(a2)).sum())) / 2) % 180
    dev = np.abs(((tbl["azimuth_deg"] - az) + 90) % 180 - 90)
    main = tbl.loc[(dev <= 20) | (not drop_tie_lines), "line"].astype(str).tolist()
    sub = df[df["line"].astype(str).isin(main)]
    line_sp, st = estimate_spacing(sub)
    normal = np.array([np.cos(np.radians(az)), -np.sin(np.radians(az))])
    offs = {l: float(np.median(g[["x", "y"]].to_numpy(float) @ normal)) for l, g in sub.groupby("line")}
    ordered = sorted(offs, key=offs.get)
    n_main = len(sub)
    best = None
    for L in range(1, 16):
        for P in range(1, 80):
            kept = n_main / (L * P)
            ratio = (L * line_sp) / max(P * st, 1e-9)
            cost = abs(np.log(kept / target)) + 0.5 * abs(np.log(ratio))
            if best is None or cost < best[0]:
                best = (cost, L, P)
    _c, L, P = best
    keep_lines = set(ordered[::L])
    parts = []
    for l in ordered:
        if l not in keep_lines:
            continue
        g = sub[sub["line"] == l]
        g = g.loc[order_along_line(g)]
        parts.append(g.iloc[::P])
    out = pd.concat(parts, ignore_index=True)
    out["number"] = np.arange(1, len(out) + 1)
    info = dict(points_before=len(df), points_after=len(out), lines_before=df["line"].nunique(),
                lines_after=len(keep_lines), tie_lines_dropped=df["line"].nunique() - len(main), line_step=L,
                station_step=P, line_spacing_after=float(L * line_sp), station_spacing_after=float(P * st))
    return out, info
