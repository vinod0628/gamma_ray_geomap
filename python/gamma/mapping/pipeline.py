"""Machine-learning refinement of a geological map from gamma-ray, DEM and other gridded data.

Workflow (docs/basis/06_ml_geological_mapping.md)::

    feature rasters ──┐
                      ├─ 1 stack on a common grid (+ optional texture: local mean / std)
    legacy geology ───┤
                      ├─ 2 labels: rasterised legacy units, shrunk by an inner buffer (contacts are uncertain)
                      ├─ 3 balanced, spatially thinned training sample per unit
                      ├─ 4 model (Random Forest default) + spatial-block cross-validation
                      ├─ 5 prediction of every cell: probabilities, entropy, margin, area of applicability (AOA)
                      ├─ 6 fusion with the legacy map (constrained relabelling or soft spatial prior)
                      ├─ 7 cartographic clean-up: majority filter, minimum mapping unit (sieve)
                      └─ 8 polygons (topology-preserving simplification) with attributes -> Shapefile

Everything is GUI-free; :func:`run` takes plain arrays / GeoDataFrames and a :class:`Params` object.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import ndimage

from gamma import validation as val
from utils.raster_tools import Grid

MODELS = {"rf": "Random Forest", "et": "Extra Trees", "hgb": "Histogram gradient boosting",
          "ens": "Ensemble (RF + Extra Trees + gradient boosting, soft vote)",
          "svm": "Support vector machine (RBF)", "mlp": "Neural network (MLP)", "knn": "k-nearest neighbours"}
FUSION = {"constrained": "Constrained relabelling (keep legacy unless confident)",
          "prior": "Soft spatial prior from the legacy map", "none": "Model only (ignore legacy map)"}


@dataclass
class Params:
    unit_field: str = "unit"
    model: str = "rf"
    n_estimators: int = 500
    buffer_m: float = 0.0                 # inner buffer; 0 = auto: max(2 cells, 0.5 mm × map scale)
    map_scale: float = 50_000.0           # legacy map scale denominator; 0 = unknown (defaults from the data)
    data_resolution_m: float = 0.0        # survey line spacing: defaults when the scale is unknown
    max_per_class: int = 3000
    min_per_class: int = 30               # units with fewer samples are not modelled (kept from the legacy map)
    thin_cells: int = 1                   # take at most one training sample per thin_cells × thin_cells block
    texture_window: int = 0               # 0 = none; else odd window (cells) for local mean / std features
    context_scales: Tuple[int, ...] = ()  # multi-scale context: moving-window means at these window sizes (cells)
    proba_smooth_m: float = 0.0           # spatial regularisation: Gaussian smoothing (sigma, m) of probabilities
    label_cleaning: bool = False          # drop training samples that out-of-fold predictions confidently reject
    contact_zone_m: float = 0.0           # >0: free relabelling only within this distance of legacy contacts
    p_interior: float = 0.85              # probability needed to relabel cells farther from a contact
    auto_threshold: bool = False          # choose p_min from out-of-fold precision (target_precision)
    target_precision: float = 0.9
    candidate_radius_m: float = 0.0       # >0: a cell may only take units present in the legacy map within this radius
    scale_space: Tuple[float, ...] = ()   # Gaussian scale-space features at these sigmas (cells): smooth, DoG, std, grad
    mrf_beta: float = 0.0                 # >0: Potts-MRF regularisation of the labels (ICM), replaces the modal filter
    pair_lr_min: float = 0.0              # >0: a change legacy A -> B needs C[B,B] / C[A,B] >= this (out-of-fold confusion)
    # legacy map as EVIDENCE inside the model: smooth unit-membership layers of the legacy map are features; for
    # training they come from randomly displaced copies of the legacy map, so the model learns how far to trust the
    # mapped contacts and where the survey data place them
    # cover units (e.g. Q3-Q4 sediments) of the original map: not trained on; the bedrock below them is predicted
    # (restricted to units mapped around the cover patch) and assigned where confident, otherwise the cover stays
    cover_units: Tuple[str, ...] = ()
    cover_radius_m: float = 0.0           # 0 = auto = max(3 km, 3 × candidate radius)
    legacy_evidence: bool = False
    # mapped faults (LineString GeoDataFrame) as evidence: a CAPPED distance-to-fault feature (a graded, soft buffer —
    # the model chooses the threshold) and, optionally, faults as barriers of the spatial regularisation (MRF votes do
    # not cross a fault: contacts may be sharp and offset there). See docs/basis/07 §faults.
    # polygon audit (case 2, lithology recorded incorrectly): each polygon is judged by a model that never saw it;
    # polygons whose survey signature clearly fits another nearby unit are relabelled before the contact refinement
    polygon_audit: bool = False
    audit_min_score: float = 0.3          # p̄(new) − p̄(recorded) needed
    audit_min_share: float = 0.6          # share of the polygon's cells most likely the new unit
    audit_radius_m: float = 3000.0        # the new unit must be mapped within this distance
    audit_apply: bool = False             # False = report suspects only; True = relabel the strong tier
    faults: object = None
    # ground (field) survey points: type lithology / contact / fault, unit, unit_b, azimuth (ground.py)
    ground: object = None
    ground_open_m: float = 0.0            # 0 = auto = max(1500 m, 2.5 × line spacing): contradicted map opened
    ground_hard_m: float = 0.0            # 0 = auto = max(1.5 cells, 100 m): observed unit fixed (hard data)
    ground_weight: int = 10               # training copies of the cells around a lithology point
    ground_fault_len_m: float = 1000.0    # fault segment drawn through a fault point not on a mapped fault
    fault_feature: bool = True
    fault_buffer_m: float = 0.0           # positional tolerance of the traces; 0 = auto (= inner buffer, ≥ 1 cell)
    fault_cap_m: float = 0.0              # distance feature capped here; 0 = auto (4 × fault buffer, ≥ 1 km)
    fault_barrier: bool = True
    evidence_augment: int = 3             # displaced copies used for training
    evidence_shift_m: float = 0.0         # displacement amplitude of the copies; 0 = auto (2 × buffer, ≥ line spacing)
    evidence_sigma_m: float = 0.0         # smoothing of the membership layers; 0 = auto (= buffer)
    # changes narrower than this are reverted (thin slivers along contacts = gridding smear, below the survey
    # resolution; 90 % of the false changes on a perfect map lie within 1.5 cells of a contact). 0 = auto
    # (MIN_CHANGE_WIDTH_FACTOR × line spacing, ≥ 4 cells; 5 cells when the spacing is unknown); < 0 = off.
    # Resolved cover is exempt.
    min_change_width_m: float = 0.0
    fusion: str = "constrained"
    p_min: float = 0.5
    margin_min: float = 0.15
    prior_sigma_m: float = 0.0            # soft prior: 0 = auto = positional accuracy ≈ 0.5 mm × scale
    prior_weight: float = 1.0
    use_aoa: bool = True
    cv_block_m: float = 0.0               # 0 = auto: 10 × buffer or 1/10 of the extent
    cv_folds: int = 5
    majority_window: int = 3              # 0/1 = off
    target_scale: float = 0.0             # scale of the refined map; 0 = auto = legacy scale / 2
    mmu_m2: float = 0.0                   # minimum mapping unit; 0 = auto (4 mm × target scale)²
    simplify_m: float = 0.0               # 0 = auto (one cell; ¾ output cell with smooth contacts)
    smooth_contacts: bool = True          # curved contacts; original contacts kept where unchanged (smooth.py)
    output_refine: int = 4                # output polygons built on a grid of cell / output_refine
    contact_smooth_m: float = 0.0         # smoothing length along the contacts (m); 0 = auto = 2 cells, <0 = off
    snap_contacts_to_faults: bool = True  # where a fault separates two units the contact follows the fault trace
    seed: int = 42
    # evidence-layer test (evidence.py): keep only layers related to the mapped units that improve the spatial CV
    feature_selection: bool = False
    evidence_min_eps2: float = 0.05       # Kruskal–Wallis effect size below this = low relevance
    evidence_min_gain: float = 0.003      # forward selection: minimum gain of the spatial-CV balanced accuracy
    n_jobs: int = max(1, min(8, (os.cpu_count() or 2) - 1))     # leave one core free


# Recommended settings = the best variant of the benchmark on the four test cases and the displacement sensitivity
# runs (docs/basis/11_recommended_parameters.md). Used by the ML-map dialog ("Recommended settings"), the automation
# wizard and gamma.automation. Data-dependent values are 'auto' (0 / −1) and derived from the map scale or the line
# spacing inside run().
MIN_CHANGE_WIDTH_FACTOR = 1.25            # auto minimum change width = factor × line spacing (≥ 4 cells)
RECOMMENDED = dict(
    model="rf", n_estimators=300,
    legacy_evidence=True, evidence_augment=3,              # original map as evidence (displaced training copies)
    fusion="constrained", auto_threshold=True, target_precision=0.9,
    candidate_radius_m=-1.0,                               # auto = max(4 × inner buffer, 2 × line spacing)
    pair_lr_min=5.0, use_aoa=True,
    mrf_beta=2.0, min_change_width_m=0.0,                  # β 2: +0.3 to +0.4 points, no harm (docs/basis/10 §4)
    context_scales=(), scale_space=(), texture_window=0, proba_smooth_m=0.0,
    label_cleaning=False, contact_zone_m=0.0,
    fault_feature=True, fault_barrier=True,                # when fault traces are given
    polygon_audit=True, audit_apply=False,                 # suspects reported, not applied
    buffer_m=0.0, mmu_m2=0.0, simplify_m=0.0, majority_window=3,
    smooth_contacts=True, output_refine=4,                 # curved contacts, original kept where unchanged
    contact_smooth_m=0.0,                                  # auto = 2 cells along the contacts
)


def recommended(**overrides) -> "Params":
    """Params with the recommended settings (``overrides`` win)."""
    return Params(**{**RECOMMENDED, **overrides})


@dataclass
class Result:
    labels: List[str]
    classes: np.ndarray                    # final class codes (−1 = NoData)
    model_classes: np.ndarray              # model argmax before fusion / clean-up
    legacy: np.ndarray                     # rasterised legacy map codes
    pmax: np.ndarray
    entropy: np.ndarray
    margin: np.ndarray
    aoa: Optional[np.ndarray]
    di: Optional[np.ndarray]
    changed: np.ndarray                    # 1 where final != legacy
    polygons: object                       # GeoDataFrame
    training: object                       # GeoDataFrame of training points
    tables: Dict[str, pd.DataFrame] = field(default_factory=dict)
    summary: Dict[str, float] = field(default_factory=dict)
    messages: List[str] = field(default_factory=list)
    audit: object = None                   # GeoDataFrame of relabelled (suspect) polygons of the original map
    faults: object = None                  # refined fault map (mapped faults kept / relocated / added; field status)


def _free_ram_gb():
    """Available physical memory in GB (Windows / psutil when present), None if unknown."""
    try:
        import ctypes

        class MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        m = MS()
        m.dwLength = ctypes.sizeof(MS)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
            return m.ullAvailPhys / 1e9
    except Exception:  # noqa: BLE001
        pass
    return None


def make_model(kind: str, n_estimators: int = 500, seed: int = 42, n_jobs: int = -1):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if kind == "rf":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(n_estimators=n_estimators, class_weight="balanced_subsample",
                                      min_samples_leaf=2, n_jobs=n_jobs, random_state=seed)
    if kind == "et":
        from sklearn.ensemble import ExtraTreesClassifier
        return ExtraTreesClassifier(n_estimators=n_estimators, class_weight="balanced", min_samples_leaf=2,
                                    n_jobs=n_jobs, random_state=seed)
    if kind == "hgb":
        from sklearn.ensemble import HistGradientBoostingClassifier
        return HistGradientBoostingClassifier(max_iter=min(n_estimators, 400), learning_rate=0.08,
                                              class_weight="balanced", random_state=seed)
    if kind == "ens":
        from sklearn.ensemble import (ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier,
                                      VotingClassifier)
        return VotingClassifier([
            ("rf", RandomForestClassifier(n_estimators=n_estimators, class_weight="balanced_subsample",
                                          min_samples_leaf=2, n_jobs=n_jobs, random_state=seed)),
            ("et", ExtraTreesClassifier(n_estimators=n_estimators, class_weight="balanced", min_samples_leaf=2,
                                        n_jobs=n_jobs, random_state=seed)),
            ("hgb", HistGradientBoostingClassifier(max_iter=min(n_estimators, 300), learning_rate=0.08,
                                                   class_weight="balanced", random_state=seed))], voting="soft")
    if kind == "svm":
        from sklearn.svm import SVC
        return make_pipeline(StandardScaler(), SVC(C=10, gamma="scale", probability=True, class_weight="balanced",
                                                   random_state=seed))
    if kind == "mlp":
        from sklearn.neural_network import MLPClassifier
        return make_pipeline(StandardScaler(), MLPClassifier((64, 32), max_iter=600, early_stopping=True,
                                                             random_state=seed))
    if kind == "knn":
        from sklearn.neighbors import KNeighborsClassifier
        return make_pipeline(StandardScaler(), KNeighborsClassifier(15, weights="distance"))
    raise ValueError(f"unknown model {kind}")


# ------------------------------------------------------------------------------------------- features
def _gauss_nan(a: np.ndarray, sigma: float) -> np.ndarray:
    ok = np.isfinite(a)
    num = ndimage.gaussian_filter(np.where(ok, a, 0.0), sigma, mode="nearest")
    den = ndimage.gaussian_filter(ok.astype(float), sigma, mode="nearest")
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(ok & (den > 1e-6), num / den, np.nan)


COVER_PATTERN = (r"quaternar|holocene|pleistocene|alluvi|colluvi|q[1-4]\b|q3|q4|drift|till\b|glacial|peat|dune|"
                 r"cover|regolith|superficial|unconsolidated|recent sediment|cenozoic")


def detect_cover_units(labels) -> List[str]:
    """Units of a geological map that look like superficial cover (Quaternary sediments, regolith …) by name."""
    import re
    return [l for l in labels if re.search(COVER_PATTERN, str(l), flags=re.IGNORECASE)]


def legacy_evidence_layers(legacy: np.ndarray, n_cls: int, sigma_cells: float) -> np.ndarray:
    """H × W × n_cls smooth membership of the legacy units (Gaussian-blurred one-hot, rows sum to 1 where mapped)."""
    out = np.zeros(legacy.shape + (n_cls,), np.float32)
    for c in range(n_cls):
        out[:, :, c] = ndimage.gaussian_filter((legacy == c).astype(np.float32), max(sigma_cells, 0.5),
                                               mode="nearest")
    tot = out.sum(axis=-1, keepdims=True)
    return np.where(tot > 1e-6, out / np.maximum(tot, 1e-6), 0.0).astype(np.float32)


def scale_space_features(name: str, arr: np.ndarray, sigmas) -> Tuple[List[np.ndarray], List[str]]:
    """Gaussian scale space of one band (Cracknell & Reading 2015 style focal features): smoothed value, difference
    of Gaussians between consecutive scales, local standard deviation and gradient magnitude at every sigma."""
    bands, names = [], []
    prev = arr
    for s in sigmas:
        g = _gauss_nan(arr, s)
        sq = _gauss_nan(arr * arr, s)
        gy, gx = np.gradient(g)
        bands += [g, g - prev, np.sqrt(np.maximum(sq - g * g, 0)), np.hypot(gx, gy)]
        names += [f"{name}_g{s:g}", f"{name}_dog{s:g}", f"{name}_sd{s:g}", f"{name}_grad{s:g}"]
        prev = g
    return bands, names


def fault_rasters(faults, grid: Grid, cap_m: float) -> Tuple[np.ndarray, np.ndarray]:
    """(distance to the nearest fault trace in m, capped at ``cap_m``; boolean raster of the trace cells)."""
    from rasterio.features import rasterize
    f = faults
    if f.crs is not None and grid.crs is not None and f.crs != grid.crs:
        f = f.to_crs(grid.crs)
    geoms = [g for g in f.geometry if g is not None and not g.is_empty]
    shape = (grid.height, grid.width)
    if not geoms:
        return np.full(shape, cap_m, np.float32), np.zeros(shape, bool)
    line = rasterize([(g, 1) for g in geoms], out_shape=shape, transform=grid.transform, fill=0,
                     all_touched=True, dtype="uint8").astype(bool)
    d = ndimage.distance_transform_edt(~line) * float(grid.res[0])
    return np.minimum(d, cap_m).astype(np.float32), line


def mrf_icm(proba: np.ndarray, valid: np.ndarray, beta: float = 1.0, iters: int = 5,
            init: Optional[np.ndarray] = None, barrier: Optional[np.ndarray] = None) -> np.ndarray:
    """Potts Markov random field by iterated conditional modes: label = argmax_c [log p_c + β · (number of the 8
    neighbours with label c)] — removes isolated, noisy labels while respecting the class probabilities
    (spatial regularisation; Huang et al. 2014; Schindler 2012). ``proba``: H × W × C. ``barrier``: cells (e.g.
    fault traces) that cast no votes, so the smoothing does not propagate a unit across a fault."""
    H, W, C = proba.shape
    logp = np.log(np.clip(proba, 1e-6, 1.0))
    lab = np.argmax(proba, axis=2) if init is None else init.copy()
    k = np.ones((3, 3))
    k[1, 1] = 0
    voters = valid if barrier is None else (valid & ~barrier)
    for _ in range(iters):
        votes = np.zeros((H, W, C))
        for c in range(C):
            votes[:, :, c] = ndimage.convolve(((lab == c) & voters).astype(float), k, mode="constant")
        new = np.argmax(logp + beta * votes, axis=2)
        new = np.where(valid, new, lab)
        if np.array_equal(new, lab):
            break
        lab = new
    return lab


def stack_features(features: Dict[str, np.ndarray], texture_window: int = 0, context_scales=(), scale_space=()
                   ) -> Tuple[np.ndarray, List[str]]:
    """(H × W × F float array with NaN, feature names); optional local mean / std texture of each feature and
    multi-scale context (moving-window means at several window sizes - the spatial context a geologist uses when
    interpreting a map)."""
    from gamma.enhance import _nan_filter
    names, bands = [], []
    for n, a in features.items():
        arr = np.ma.filled(np.ma.asarray(a, float), np.nan)
        names.append(n)
        bands.append(arr)
        for w in context_scales or ():
            if w >= 3:
                names.append(f"{n}_ctx{w}")
                bands.append(np.where(np.isfinite(arr), _nan_filter(arr, (w - 1) / 2, "mean"), np.nan))
        if scale_space:
            b, nm = scale_space_features(n, arr, scale_space)
            ok = np.isfinite(arr)
            bands += [np.where(ok, x, np.nan) for x in b]
            names += nm
        if texture_window and texture_window >= 3:
            r = (texture_window - 1) / 2
            m = _nan_filter(arr, r, "mean")
            sq = _nan_filter(arr * arr, r, "mean")
            names += [f"{n}_mean{texture_window}", f"{n}_std{texture_window}"]
            bands += [m, np.sqrt(np.maximum(sq - m * m, 0))]
    return np.stack([b.astype(np.float32) for b in bands], axis=-1), names


def inner_labels(legacy: np.ndarray, buffer_cells: float) -> np.ndarray:
    """Legacy codes with cells closer than ``buffer_cells`` to a contact (or the map edge) removed (−1)."""
    if buffer_cells <= 0:
        return legacy.copy()
    b = np.zeros(legacy.shape, bool)
    b[:, 1:] |= legacy[:, 1:] != legacy[:, :-1]
    b[:, :-1] |= legacy[:, 1:] != legacy[:, :-1]
    b[1:, :] |= legacy[1:, :] != legacy[:-1, :]
    b[:-1, :] |= legacy[1:, :] != legacy[:-1, :]
    d = ndimage.distance_transform_edt(~b)
    out = legacy.copy()
    out[d < buffer_cells] = -1
    return out


def sample_training(labels: np.ndarray, valid: np.ndarray, n_classes: int, max_per_class: int,
                    min_per_class: int, thin: int, seed: int) -> Tuple[np.ndarray, np.ndarray, List[int]]:
    """(rows, cols) of a class-balanced random sample, at most one per thin×thin block; dropped classes."""
    rng = np.random.default_rng(seed)
    rows_all, cols_all, dropped = [], [], []
    ok = (labels >= 0) & valid
    if thin > 1:
        rr, cc = np.nonzero(ok)
        key = (rr // thin) * (labels.shape[1] // thin + 1) + (cc // thin)
        perm = rng.permutation(rr.size)
        _, first = np.unique(key[perm], return_index=True)
        keep = perm[first]
        ok = np.zeros_like(ok)
        ok[rr[keep], cc[keep]] = True
    for c in range(n_classes):
        r, cl = np.nonzero(ok & (labels == c))
        if r.size < min_per_class:
            dropped.append(c)
            continue
        if r.size > max_per_class:
            sel = rng.choice(r.size, max_per_class, replace=False)
            r, cl = r[sel], cl[sel]
        rows_all.append(r)
        cols_all.append(cl)
    if not rows_all:
        return np.array([], int), np.array([], int), dropped
    return np.concatenate(rows_all), np.concatenate(cols_all), dropped


def dissimilarity_index(Xtrain: np.ndarray, Xall: np.ndarray, weights: np.ndarray, folds: np.ndarray
                        ) -> Tuple[np.ndarray, float]:
    """Meyer & Pebesma (2021) dissimilarity index DI of every cell and the AOA threshold.

    Features are standardised and weighted by their importance; DI = distance to the nearest training sample /
    mean distance between training samples. Threshold = upper whisker (Q3 + 1.5·IQR) of the cross-validated DI
    of the training samples (nearest training sample in another fold)."""
    from scipy.spatial import cKDTree
    mu = np.nanmean(Xtrain, axis=0)
    sd = np.nanstd(Xtrain, axis=0)
    sd[sd == 0] = 1
    w = np.asarray(weights, float)
    w = w / (w.max() if w.max() > 0 else 1)
    T = (Xtrain - mu) / sd * w
    tree = cKDTree(T)
    sub = T if len(T) <= 2000 else T[np.random.default_rng(0).choice(len(T), 2000, replace=False)]
    from scipy.spatial.distance import pdist
    dbar = float(pdist(sub).mean()) or 1.0          # mean pairwise distance (condensed: O(n²/2) memory, not n²·F)
    di_train = np.full(len(T), np.nan)
    for f in np.unique(folds):
        a, b = folds == f, folds != f
        if b.sum() == 0:
            continue
        d, _ = cKDTree(T[b]).query(T[a], k=1)
        di_train[a] = d / dbar
    q1, q3 = np.nanpercentile(di_train, [25, 75])
    thr = q3 + 1.5 * (q3 - q1)
    Z = (Xall - mu) / sd * w
    d, _ = tree.query(Z, k=1)
    return d / dbar, float(thr)


# ------------------------------------------------------------------------------------------- clean-up
def majority_filter(cls: np.ndarray, n_classes: int, window: int, weights: Optional[np.ndarray] = None
                    ) -> np.ndarray:
    """Modal filter (counts of each class in a window); NoData (−1) cells stay NoData."""
    if window < 3:
        return cls
    best = np.full(cls.shape, -1.0)
    out = cls.copy()
    for c in range(n_classes):
        cnt = ndimage.uniform_filter((cls == c).astype(float), window, mode="nearest")
        better = cnt > best + 1e-12
        best = np.where(better, cnt, best)
        out = np.where(better, c, out)
    return np.where(cls >= 0, out, -1)


def sieve(cls: np.ndarray, min_cells: int) -> np.ndarray:
    """Merge patches smaller than ``min_cells`` into their largest neighbour (GDAL sieve, 8-connectivity)."""
    if min_cells <= 1:
        return cls
    from rasterio.features import sieve as rsieve
    a = cls.astype(np.int32)
    valid = a >= 0
    shifted = np.where(valid, a + 1, 0).astype(np.int32)         # 0 = NoData for GDAL
    out = rsieve(shifted, size=int(min_cells), connectivity=8, mask=valid)
    return np.where(valid, out.astype(np.int32) - 1, -1)


def to_polygons(cls: np.ndarray, grid: Grid, labels: Sequence[str], simplify: float) -> object:
    """Polygons of a class raster; shared boundaries simplified together (shapely.coverage_simplify) so that the
    result has no gaps or overlaps."""
    import geopandas as gpd
    import shapely
    from gamma.maps import polygonize
    g = polygonize(cls, grid, field="code")
    if simplify and simplify > 0 and len(g):
        geoms = g.geometry.to_numpy()
        try:
            simp = shapely.coverage_simplify(geoms, tolerance=float(simplify), simplify_boundary=True)
        except Exception:  # noqa: BLE001 — GEOS < 3.12
            simp = shapely.simplify(geoms, float(simplify), preserve_topology=True)
        simp = shapely.make_valid(simp)
        g = gpd.GeoDataFrame(g.drop(columns=g.geometry.name), geometry=simp, crs=grid.crs)
        g = g[~g.geometry.is_empty]
        g = g[g.geometry.geom_type.isin(["Polygon", "MultiPolygon", "GeometryCollection"])]
        g["geometry"] = [shapely.unary_union([p for p in getattr(x, "geoms", [x]) if p.geom_type in
                                               ("Polygon", "MultiPolygon")]) if x.geom_type == "GeometryCollection"
                         else x for x in g.geometry]
    g["unit"] = [labels[c] if 0 <= c < len(labels) else "" for c in g["code"]]
    return g


def _zonal(polys, grid: Grid, arrays: Dict[str, np.ndarray], mode: Dict[str, str]):
    """Per-polygon mean / majority of rasters (polygon order = index)."""
    from rasterio.features import rasterize
    ids = rasterize(((geom, i + 1) for i, geom in enumerate(polys.geometry)), out_shape=grid.shape,
                    transform=grid.transform, fill=0, dtype="int32")
    n = len(polys)
    flat = ids.ravel()
    out = {}
    for name, a in arrays.items():
        v = np.asarray(a).ravel()
        if mode.get(name) == "majority":
            res = np.full(n, -1)
            ok = (flat > 0) & (v >= 0)
            if ok.any():
                df = pd.DataFrame(dict(p=flat[ok], v=v[ok]))
                m = df.groupby("p")["v"].agg(lambda s: s.value_counts().index[0])
                res[m.index.to_numpy() - 1] = m.to_numpy()
            out[name] = res
        else:
            ok = (flat > 0) & np.isfinite(v.astype(float))
            s = np.bincount(flat[ok], weights=v[ok].astype(float), minlength=n + 1)[1:]
            c = np.bincount(flat[ok], minlength=n + 1)[1:]
            with np.errstate(invalid="ignore", divide="ignore"):
                out[name] = s / c
    return out


# ------------------------------------------------------------------------------------------- run
def run(features: Dict[str, np.ndarray], grid: Grid, geology, params: Params,
        progress: Optional[Callable[[int, str], None]] = None) -> Result:
    p = params
    prog = progress or (lambda *_: None)
    t0 = time.time()
    msgs: List[str] = []
    cell = float(grid.res[0])

    # 1 features ---------------------------------------------------------------------------------------
    prog(2, "stacking features")
    n_feat = len(features) * (1 + len(p.context_scales) + 4 * len(p.scale_space) + (2 if p.texture_window else 0))
    need_gb = grid.width * grid.height * n_feat * 4 * 2.5 / 1e9     # stack + prediction copy + temporaries
    free_gb = _free_ram_gb()
    if free_gb is not None and need_gb > 0.7 * free_gb:
        raise MemoryError(f"This run needs about {need_gb:.1f} GB of RAM ({grid.width} × {grid.height} cells × {n_feat} "
                          f"features) but only {free_gb:.1f} GB is free — use a larger cell size, fewer feature "
                          f"rasters or fewer context scales.")
    cover = {k: float(np.isfinite(np.ma.filled(np.ma.asarray(v, float), np.nan)).mean()) for k, v in features.items()}
    # a feature covering much less than the others would remove those cells everywhere; the reference is the MEDIAN
    # coverage (not the best: a DEM larger than the survey must not make the survey grids look 'weak')
    ref_cov = float(np.median(list(cover.values()))) if cover else 0.0
    weak = [k for k, c in cover.items() if c < 0.5 * ref_cov]
    if weak:
        msgs.append("features ignored (cover less than half of the other features): " + ", ".join(weak))
        features = {k: v for k, v in features.items() if k not in weak}
    cell_ = float(grid.res[0])
    if p.buffer_m > 0:
        buf0 = p.buffer_m
    elif p.map_scale > 0:
        buf0 = max(2 * cell_, 0.0005 * p.map_scale)
    else:
        buf0 = max(2 * cell_, 0.5 * p.data_resolution_m)
    evidence_table = None
    if p.feature_selection and len(features) > 1:
        from gamma.mapping import evidence as ev
        prog(3, "testing the evidence layers")
        leg0, lab0 = val.rasterize_classes(geology, p.unit_field, grid)
        inner0 = inner_labels(leg0, buf0 / cell_)
        cov0 = np.isin(leg0, [lab0.index(u) for u in p.cover_units if u in lab0])
        sel, evidence_table = ev.select(features, inner0, (inner0 >= 0) & ~cov0, min_eps2=p.evidence_min_eps2,
                                        min_gain=p.evidence_min_gain, seed=p.seed)
        if sel:
            dropped_ev = [k for k in features if k not in sel]
            features = {k: features[k] for k in sel}
            msgs.append(f"evidence test: {len(sel)} layers selected ({', '.join(sel)}); rejected: "
                        + (", ".join(dropped_ev) if dropped_ev else "none"))
    fault_line = None
    faults_eff = p.faults
    fault_counts = None
    if p.ground is not None and len(p.ground):
        from gamma.mapping import ground as gs
        faults_eff, fault_counts = gs.refine_faults(p.ground, p.faults, grid.crs, p.ground_fault_len_m,
                                                    max(300.0, 2 * cell_))
        if fault_counts and (fault_counts["added"] or fault_counts["relocated"] or fault_counts["confirmed"]):
            msgs.append(f"ground survey faults: {fault_counts['confirmed']} points confirm mapped faults, "
                        f"{fault_counts['relocated']} faults relocated to the observed position, "
                        f"{fault_counts['added']} faults added ({p.ground_fault_len_m:.0f} m segments)")
    elif p.faults is not None and len(p.faults):
        import geopandas as _gpd
        _f = p.faults[[p.faults.geometry.name]].explode(index_parts=False).reset_index(drop=True)
        faults_eff = _gpd.GeoDataFrame(dict(source=["original map"] * len(_f), status=["original"] * len(_f),
                                            confirmed=[0] * len(_f)), geometry=list(_f.geometry), crs=_f.crs)
    if faults_eff is not None and len(faults_eff):
        fbuf = p.fault_buffer_m if p.fault_buffer_m > 0 else max(cell_, buf0)
        fcap = p.fault_cap_m if p.fault_cap_m > 0 else max(1000.0, 4 * fbuf)
        fdist, fault_line = fault_rasters(faults_eff, grid, fcap)
        if p.fault_feature:
            any_valid = np.zeros((grid.height, grid.width), bool)
            for v in features.values():
                any_valid |= np.isfinite(np.ma.filled(np.ma.asarray(v, float), np.nan))
            features = dict(features)
            features["fault_dist"] = np.where(any_valid, fdist, np.nan)
        msgs.append(f"faults: {len(faults_eff)} traces; distance feature {'on' if p.fault_feature else 'off'} "
                    f"(capped at {fcap:.0f} m, positional tolerance {fbuf:.0f} m); "
                    f"barrier for smoothing {'on' if p.fault_barrier else 'off'}")
    X3, fnames = stack_features(features, p.texture_window, p.context_scales, p.scale_space)
    H, W, F = X3.shape
    valid = np.isfinite(X3).all(axis=-1)
    if not valid.any():
        raise ValueError("No cell has values in all feature rasters (check their extents / NoData).")

    # 2 labels ------------------------------------------------------------------------------------------
    prog(6, "rasterising the legacy map")
    legacy, labels = val.rasterize_classes(geology, p.unit_field, grid)
    n_cls = len(labels)
    if p.buffer_m > 0:
        buffer_m = p.buffer_m
    elif p.map_scale > 0:
        buffer_m = max(2 * cell, 0.0005 * p.map_scale)              # positional accuracy ≈ 0.5 mm at map scale
    else:
        buffer_m = max(2 * cell, 0.5 * p.data_resolution_m)         # unknown scale: half the line spacing
    lab_in = inner_labels(legacy, (cell if p.legacy_evidence else buffer_m) / cell)
    cover_codes = [labels.index(u) for u in p.cover_units if u in labels]
    is_cover = np.isin(legacy, cover_codes)
    lab_in[is_cover] = -1                         # cover is not a rock unit: never a training class
    legacy_orig = legacy
    n_lab0 = n_cls
    is_cover_real = is_cover
    gr = None
    if p.ground is not None and len(p.ground):
        from gamma.mapping import ground as gs
        open_m = p.ground_open_m if p.ground_open_m > 0 else max(1500.0, 2.5 * p.data_resolution_m)
        hard_m = p.ground_hard_m if p.ground_hard_m > 0 else max(1.5 * cell, 100.0)
        gr = gs.apply(legacy, labels, grid, p.ground, cover_codes, open_m, hard_m)
        legacy = gr["legacy"]
        labels = gr["labels"]
        n_cls = len(labels)
        cover_codes = list(cover_codes) + [gr["open_code"]]   # opened cells behave like cover: the model decides
        is_cover = np.isin(legacy, cover_codes)
        lab_in = inner_labels(legacy, (cell if p.legacy_evidence else buffer_m) / cell)
        lab_in[is_cover] = -1
        lab_in[lab_in == gr["open_code"]] = -1
        msgs.append(f"ground survey: {gr['n_used']} points used ({gr['n_ignored']} ignored: cover / unknown unit); "
                    f"{gr['n_contradicting']} lithology points contradict the original map — "
                    f"{gr['opened_cells'] * cell * cell / 1e6:.1f} km² opened within {open_m:.0f} m; observed units "
                    f"fixed within {hard_m:.0f} m")
    audit_out = None
    if p.polygon_audit:
        from gamma.mapping.audit import polygon_audit
        prog(8, "polygon audit")
        audit_out = polygon_audit(X3, valid, legacy, labels, lab_in, cover_codes,
                                  model=p.model if p.model in ("rf", "et") else "rf",
                                  n_estimators=min(p.n_estimators, 200), seed=p.seed, n_jobs=p.n_jobs, cell=cell,
                                  min_cells=max(20, int((2 * buffer_m) ** 2 / cell ** 2)),
                                  min_score=p.audit_min_score, min_share=p.audit_min_share,
                                  radius_m=p.audit_radius_m, apply=p.audit_apply)
        if audit_out["flagged"]:
            legacy = audit_out["corrected"]
            lab_in = inner_labels(legacy, (cell if p.legacy_evidence else buffer_m) / cell)
            lab_in[is_cover] = -1
        n_f, n_s = len(audit_out["flagged"]), len(audit_out["suspects"])
        km2 = float(np.isin(audit_out["pid"], audit_out["suspects"]).sum() * cell * cell / 1e6)
        msgs.append(f"polygon audit: {n_s} of {len(audit_out['table'])} judged polygons are suspect ({km2:.1f} km², "
                    f"check them in the field); {n_f} relabelled" + ("" if p.audit_apply else " (report only)"))

    # 3 sample ------------------------------------------------------------------------------------------
    rows, cols, dropped = sample_training(lab_in, valid, n_cls, p.max_per_class, p.min_per_class,
                                          max(1, p.thin_cells), p.seed)
    if gr is not None and gr["sample_rows"].size:
        ok_s = valid[gr["sample_rows"], gr["sample_cols"]]
        sr, sc_ = gr["sample_rows"][ok_s], gr["sample_cols"][ok_s]
        lab_in[sr, sc_] = gr["sample_codes"][ok_s]
        w_ = max(1, int(p.ground_weight))
        rows = np.concatenate([rows, np.repeat(sr, w_)])
        cols = np.concatenate([cols, np.repeat(sc_, w_)])
        seen = set(gr["sample_codes"][ok_s].tolist())
        dropped = [c for c in dropped if c not in seen]      # units observed in the field are always modelled
    if rows.size == 0:
        raise ValueError("No training samples: reduce the inner buffer or the minimum samples per unit.")
    if cover_codes:
        msgs.append("cover units (bedrock predicted below them): " + ", ".join(labels[c] for c in cover_codes))
    if [c for c in dropped if c not in cover_codes]:
        msgs.append("Units with fewer than {} samples are not modelled (kept from the legacy map): {}".format(
            p.min_per_class, ", ".join(labels[c] for c in dropped if c not in cover_codes)))
    model_codes = [c for c in range(n_cls) if c not in dropped]
    Xtr = X3[rows, cols]
    ytr = lab_in[rows, cols]
    gx, gy = grid.cell_centers()
    xs, ys = gx[rows, cols], gy[rows, cols]
    msgs.append(f"{len(ytr)} training samples from {len(model_codes)} units (inner buffer {buffer_m:.0f} m)")

    # legacy map as evidence: membership layers of the real map for prediction, of displaced copies for training
    if p.legacy_evidence:
        ev_sigma = (p.evidence_sigma_m if p.evidence_sigma_m > 0 else buffer_m) / cell
        ev_shift = p.evidence_shift_m if p.evidence_shift_m > 0 else max(2 * buffer_m, p.data_resolution_m, 3 * cell)
        E_real = legacy_evidence_layers(legacy, n_cls, ev_sigma)
        Xs, ys_, xs_l, ys_l = [], [], [], []
        base = X3[rows, cols]
        for a in range(max(1, p.evidence_augment)):
            La = val.displace_classes(legacy, cell, ev_shift, corr_m=max(5000.0, 8 * ev_shift), seed=p.seed + 101 + a)
            Ea = legacy_evidence_layers(La, n_cls, ev_sigma)
            Xs.append(np.concatenate([base, Ea[rows, cols]], axis=1))
            ys_.append(ytr)
            xs_l.append(xs)
            ys_l.append(ys)
        Xtr = np.concatenate(Xs).astype(np.float32)
        ytr = np.concatenate(ys_)
        xs, ys = np.concatenate(xs_l), np.concatenate(ys_l)
        X3 = np.concatenate([X3, E_real], axis=-1)
        fnames = list(fnames) + [f"legacy:{l}" for l in labels]
        F = X3.shape[-1]
        summary_ev = dict(evidence_shift_m=ev_shift, evidence_sigma_m=ev_sigma * cell,
                          evidence_copies=max(1, p.evidence_augment))
        msgs.append(f"legacy map used as evidence: {n_cls} membership layers; training on "
                    f"{max(1, p.evidence_augment)} copies displaced up to {ev_shift:.0f} m")
    else:
        summary_ev = {}

    # 4 cross-validation ------------------------------------------------------------------------------
    extent = max(W, H) * cell
    block = p.cv_block_m if p.cv_block_m > 0 else max(10 * buffer_m, extent / 10)
    folds_sp = val.spatial_folds(xs, ys, block, p.cv_folds, p.seed)
    folds_rd = val.random_folds(len(ytr), p.cv_folds, p.seed)
    tables: Dict[str, pd.DataFrame] = {}
    summary: Dict[str, float] = {}
    if evidence_table is not None:
        tables["evidence_layers"] = evidence_table
        summary["evidence_cv_selected"] = evidence_table.attrs.get("cv_selected", np.nan)
    if audit_out is not None:
        tables["polygon_audit"] = audit_out["table"]
        summary["audit_relabelled_polygons"] = len(audit_out["flagged"])
        summary["audit_suspect_polygons"] = len(audit_out["suspects"])
    lab_arr = np.asarray(labels, dtype=object)
    for name, folds in (("spatial", folds_sp), ("random", folds_rd)):
        prog(10 if name == "spatial" else 25, f"{name} cross-validation")
        pred = np.full(len(ytr), -1)
        oof = np.zeros((len(ytr), n_cls), np.float32)
        for f in range(p.cv_folds):
            te, tr = folds == f, folds != f
            if te.sum() == 0 or len(np.unique(ytr[tr])) < 2:
                continue
            m = make_model(p.model, max(100, p.n_estimators // 3), p.seed, p.n_jobs)
            m.fit(Xtr[tr], ytr[tr])
            pr = m.predict_proba(Xtr[te])
            oof[np.ix_(np.flatnonzero(te), list(m.classes_))] = pr
            pred[te] = np.asarray(m.classes_)[np.argmax(pr, axis=1)]
        if name == "spatial":
            oof_spatial = oof
            conf_rows = np.zeros((n_cls, n_cls))
            okp = pred >= 0
            np.add.at(conf_rows, (ytr[okp], pred[okp]), 1.0)
            pair_conf = conf_rows / np.maximum(conf_rows.sum(axis=1, keepdims=True), 1.0)
        ok = pred >= 0
        s, per, cm = val.metrics(lab_arr[ytr[ok]], lab_arr[pred[ok]], [labels[c] for c in model_codes])
        for k, v in s.items():
            summary[f"cv_{name}_{k}"] = v
        tables[f"cv_{name}_per_unit"] = per
        tables[f"cv_{name}_confusion"] = cm.reset_index()
    summary["cv_block_m"] = block
    summary.update(summary_ev)

    # calibrated confidence threshold: smallest p such that out-of-fold predictions with p_max >= p reach the target
    # precision (agreement with the legacy labels of the interior training cells)
    p_min = p.p_min
    if p.auto_threshold:
        pm = oof_spatial.max(axis=1)
        hit = np.argmax(oof_spatial, axis=1) == ytr
        chosen = None
        for t in np.arange(0.30, 0.96, 0.025):
            sel = pm >= t
            if sel.sum() >= max(30, 0.02 * len(ytr)) and hit[sel].mean() >= p.target_precision:
                chosen = float(t)
                break
        p_min = chosen if chosen is not None else 0.95
        summary["p_min_calibrated"] = p_min
        msgs.append(f"calibrated probability threshold {p_min:.2f} (out-of-fold precision ≥ {p.target_precision:.0%})")

    # label cleaning (one pass): drop samples whose own label gets p < 0.15 out of fold while another unit gets
    # p >= 0.6 - typical of mislabelled legacy-map cells (Frenay & Verleysen 2014; Pelletier et al. 2017)
    if p.label_cleaning:
        p_own = oof_spatial[np.arange(len(ytr)), ytr]
        reject = (p_own < 0.15) & (oof_spatial.max(axis=1) >= 0.6)
        keep_cls = all((ytr[~reject] == c).sum() >= p.min_per_class for c in np.unique(ytr))
        if reject.any() and keep_cls:
            Xtr, ytr, xs, ys, folds_sp = Xtr[~reject], ytr[~reject], xs[~reject], ys[~reject], folds_sp[~reject]
            msgs.append(f"label cleaning: {int(reject.sum())} training samples removed")
            summary["label_cleaning_removed"] = int(reject.sum())

    # 5 final model + prediction ----------------------------------------------------------------------
    prog(40, "training the final model")
    model = make_model(p.model, p.n_estimators, p.seed, p.n_jobs)
    model.fit(Xtr, ytr)
    importance = getattr(model, "feature_importances_", None)
    if importance is None and hasattr(model, "estimators_"):
        imps = [getattr(e, "feature_importances_", None) for e in model.estimators_]
        imps = [i for i in imps if i is not None]
        importance = np.mean(imps, axis=0) if imps else None
    if importance is None:
        importance = np.ones(F) / F
    tables["feature_importance"] = pd.DataFrame(dict(feature=fnames, importance=importance)) \
        .sort_values("importance", ascending=False)
    classes_ = list(getattr(model, "classes_", model_codes))
    idx = np.flatnonzero(valid.ravel())
    Xall = X3.reshape(-1, F)[idx]
    proba = np.zeros((idx.size, n_cls), np.float32)
    step = 200_000
    for s0 in range(0, idx.size, step):
        prog(45 + int(35 * s0 / max(1, idx.size)), "predicting")
        pr = model.predict_proba(Xall[s0:s0 + step])
        proba[s0:s0 + step][:, classes_] = pr

    # spatial regularisation: smooth each class-probability map (a cheap substitute for an MRF / CRF)
    if p.proba_smooth_m > 0:
        from gamma.enhance import _nan_filter
        sig = p.proba_smooth_m / cell
        img = np.full(H * W, np.nan, np.float32)
        for c in range(n_cls):
            img[:] = np.nan
            img[idx] = proba[:, c]
            sm = _nan_filter(img.reshape(H, W).astype(float), 2 * sig, "gauss").ravel()
            proba[:, c] = sm[idx]
        proba /= np.maximum(proba.sum(axis=1, keepdims=True), 1e-9)

    # soft prior / constrained fusion ------------------------------------------------------------------
    legacy_flat = legacy.ravel()[idx]
    cover_flat = is_cover.ravel()[idx]
    post = proba.copy()
    if p.fusion == "prior":
        sigma_m = p.prior_sigma_m if p.prior_sigma_m > 0 else max(cell, 0.0005 * p.map_scale, buffer_m / 2)
        prior = np.zeros_like(proba)
        for c in range(n_cls):
            blur = ndimage.gaussian_filter((legacy == c).astype(np.float32), sigma_m / cell, mode="nearest")
            prior[:, c] = blur.ravel()[idx]
        prior = 0.02 / n_cls + 0.98 * prior / np.maximum(prior.sum(axis=1, keepdims=True), 1e-9)
        post = proba * prior ** p.prior_weight
        post /= np.maximum(post.sum(axis=1, keepdims=True), 1e-12)
        post[cover_flat] = proba[cover_flat]      # under cover the legacy map carries no bedrock information
    cand_r = p.candidate_radius_m if p.candidate_radius_m >= 0 else max(4 * buffer_m, 2 * p.data_resolution_m)
    summary["candidate_radius_m"] = cand_r
    cov_r = p.cover_radius_m if p.cover_radius_m > 0 else max(3000.0, 3 * cand_r)
    if cand_r > 0 or cover_codes:                 # local candidate units (contacts move, units do not jump)
        allowed = np.zeros_like(post, dtype=bool)
        for c in range(n_cls):
            if c in cover_codes:
                continue                          # cover is never predicted
            present = legacy == c
            if present.any():
                d = ndimage.distance_transform_edt(~present).ravel()[idx] * cell
                allowed[:, c] = (d <= cand_r) if cand_r > 0 else True
                allowed[cover_flat, c] = d[cover_flat] <= cov_r   # bedrock units mapped around the cover patch
        no_legacy = ~allowed.any(axis=1)
        allowed[no_legacy] = True
        for c in cover_codes:
            allowed[:, c] = False
        post = np.where(allowed, post, 0.0)
        post /= np.maximum(post.sum(axis=1, keepdims=True), 1e-12)
    srt = np.sort(post, axis=1)
    pmax_f = srt[:, -1]
    margin_f = srt[:, -1] - srt[:, -2] if n_cls > 1 else srt[:, -1]
    with np.errstate(divide="ignore", invalid="ignore"):
        ent_f = -np.nansum(np.where(post > 0, post * np.log(post), 0), axis=1) / np.log(max(n_cls, 2))
    model_cls_f = np.argmax(proba, axis=1)
    final_f = np.argmax(post, axis=1)

    # AOA
    di_img = aoa_img = None
    in_aoa = np.ones(idx.size, bool)
    if p.use_aoa:
        prog(82, "area of applicability")
        imp_w = importance[:F] if len(importance) == F else np.ones(F)
        di_f, thr = dissimilarity_index(Xtr, Xall, imp_w, folds_sp)
        in_aoa = di_f <= thr
        summary["aoa_threshold"] = thr
        summary["aoa_fraction"] = float(in_aoa.mean())
        di_img = np.full(H * W, np.nan)
        di_img[idx] = di_f
        di_img = di_img.reshape(H, W)
        aoa_img = np.full(H * W, -1, np.int16)
        aoa_img[idx] = in_aoa.astype(np.int16)
        aoa_img = aoa_img.reshape(H, W)

    if p.pair_lr_min > 0:                         # pairwise evidence gate from the out-of-fold confusion
        n_tr = np.bincount(ytr, minlength=n_cls).astype(float)
        diag = np.diag(pair_conf)
        a = np.where(legacy_flat >= 0, legacy_flat, 0)
        b = final_f
        lr = diag[b] / np.maximum(pair_conf[a, b], 1.0 / np.maximum(n_tr[a], 1.0))
        gate = (legacy_flat < 0) | (b == a) | (lr >= p.pair_lr_min) | cover_flat
        final_f = np.where(gate, final_f, legacy_flat)
        summary["pair_gate_blocked"] = int((~gate).sum())
        tables["pair_likelihood_ratio"] = pd.DataFrame(
            [(labels[i], labels[j], diag[j] / max(pair_conf[i, j], 1.0 / max(n_tr[i], 1.0)))
             for i in range(n_cls) for j in range(n_cls) if i != j and n_tr[i] > 0 and n_tr[j] > 0],
            columns=["legacy_unit", "candidate_unit", "likelihood_ratio"])
    if p.fusion == "constrained":
        confident = (pmax_f >= p_min) & (margin_f >= p.margin_min) & in_aoa
        if p.contact_zone_m > 0:                  # refine contacts; interiors only at very high confidence
            bnd = np.zeros(legacy.shape, bool)
            bnd[:, 1:] |= legacy[:, 1:] != legacy[:, :-1]
            bnd[:, :-1] |= legacy[:, 1:] != legacy[:, :-1]
            bnd[1:, :] |= legacy[1:, :] != legacy[:-1, :]
            bnd[:-1, :] |= legacy[1:, :] != legacy[:-1, :]
            dist = ndimage.distance_transform_edt(~bnd).ravel()[idx] * cell
            confident &= (dist <= p.contact_zone_m) | (pmax_f >= max(p.p_interior, p_min)) | cover_flat
        has_legacy = legacy_flat >= 0
        final_f = np.where(has_legacy & ~confident, legacy_flat, final_f)
    elif p.use_aoa:
        has_legacy = legacy_flat >= 0
        final_f = np.where(has_legacy & ~in_aoa, legacy_flat, final_f)
    # units that could not be modelled stay as in the legacy map
    keep_codes = [c for c in dropped if c not in cover_codes]
    if keep_codes:
        keep = np.isin(legacy_flat, keep_codes)
        final_f = np.where(keep, legacy_flat, final_f)
    if gr is not None:                            # unresolved opened cells keep the original unit
        oc = gr["open_code"]
        lo = legacy_orig.ravel()[idx]
        opened_f = legacy_flat == oc
        summary["ground_opened_cells"] = int(opened_f.sum())
        summary["ground_opened_resolved"] = int((opened_f & (final_f != oc)).sum())
        final_f = np.where(final_f == oc, lo, final_f)
        legacy_flat = np.where(opened_f, lo, legacy_flat)
        opened_img = legacy == oc
        legacy = np.where(opened_img, legacy_orig, legacy).astype(np.int32)
        cover_codes = [c for c in cover_codes if c != oc]
        cover_flat = np.isin(legacy_flat, cover_codes)
        is_cover = is_cover_real | opened_img       # field-supported changes are exempt from the sliver rule
    if cover_codes:
        summary["cover_cells"] = int(cover_flat.sum())
        summary["cover_resolved_fraction"] = float(np.mean(~np.isin(final_f[cover_flat], cover_codes))) \
            if cover_flat.any() else np.nan

    def img(v, fill=np.nan, dtype=float):
        a = np.full(H * W, fill, dtype=dtype)
        a[idx] = v
        return a.reshape(H, W)
    final = img(final_f, -1, np.int32)
    # cells with legacy units but no features keep the legacy label (e.g. data gaps)
    final = np.where((final < 0) & (legacy >= 0), legacy, final).astype(np.int32)

    # 7 clean-up --------------------------------------------------------------------------------------
    prog(86, "spatial regularisation / minimum mapping unit")
    if p.mrf_beta > 0:
        P = np.zeros((H * W, n_cls), np.float32)
        P[idx] = post
        kept = (final_f == legacy_flat) & (legacy_flat >= 0)       # legacy label kept: strong legacy data term
        if kept.any():
            oh = np.full((kept.sum(), n_cls), 0.15 / n_cls, np.float32)
            oh[np.arange(kept.sum()), legacy_flat[kept]] += 0.85
            P[idx[kept]] = oh
        leg_all = legacy.ravel()
        nofeat = np.flatnonzero(~valid.ravel() & (leg_all >= 0))    # no features: the legacy unit, firmly
        if nofeat.size:
            oh = np.full((nofeat.size, n_cls), 0.15 / n_cls, np.float32)
            oh[np.arange(nofeat.size), leg_all[nofeat]] += 0.85
            P[nofeat] = oh
        lab = mrf_icm(P.reshape(H, W, n_cls), final >= 0, p.mrf_beta, init=np.maximum(final, 0),
                      barrier=fault_line if p.fault_barrier else None)
        final = np.where(final >= 0, lab, -1).astype(np.int32)
    else:
        final = majority_filter(final, n_cls, p.majority_window)
    if p.min_change_width_m >= 0:
        w = p.min_change_width_m if p.min_change_width_m > 0 else (
            max(4 * cell, MIN_CHANGE_WIDTH_FACTOR * p.data_resolution_m) if p.data_resolution_m > 0 else 5 * cell)
        r = int(round(w / (2 * cell)))                 # opening with a (2r+1)-cell cross removes narrower patches
        if r >= 1:
            chg = (final >= 0) & (legacy >= 0) & (final != legacy) & ~is_cover
            kept = ndimage.binary_opening(chg, structure=ndimage.generate_binary_structure(2, 1), iterations=r)
            revert = chg & ~kept
            final = np.where(revert, legacy, final).astype(np.int32)
            summary["min_change_width_m"] = float((2 * r + 1) * cell)
            summary["reverted_sliver_cells"] = int(revert.sum())
    if p.mmu_m2 > 0:
        mmu = p.mmu_m2
    elif p.target_scale > 0:
        mmu = (0.004 * p.target_scale) ** 2
    elif p.data_resolution_m > 0:
        mmu = (2.0 * p.data_resolution_m) ** 2                      # nothing smaller is resolved by the survey
    else:
        mmu = (0.004 * p.map_scale / 2.0) ** 2
    target = p.target_scale
    summary["target_scale"] = target
    min_cells = max(1, int(round(mmu / (cell * cell))))
    sv = sieve(final, min_cells)
    # small patches go back to the ORIGINAL unit, not into a neighbour: the sieve removes small changes but never
    # deletes small polygons of the original map (they are kept where the survey says nothing else)
    touched = (sv != final) & (legacy >= 0)
    final = np.where(touched, legacy, sv).astype(np.int32)
    if gr is not None:                            # the observed unit at every lithology point (hard data)
        hm = gr["hard_mask"] & (final >= 0)
        final[hm] = gr["hard_code"][hm]
        summary["ground_hard_cells"] = int(hm.sum())
    summary["mmu_m2"] = mmu
    summary["mmu_cells"] = min_cells

    # 8 polygons ------------------------------------------------------------------------------------------
    prog(92, "polygons")
    audit_gdf = None
    if audit_out is not None and audit_out["suspects"]:
        import geopandas as gpd
        from rasterio.features import shapes
        from shapely.geometry import shape as _shape
        tab = audit_out["table"].set_index("polygon")
        sel = np.isin(audit_out["pid"], audit_out["suspects"])
        geoms, ids = [], []
        for gj, v in shapes(np.where(sel, audit_out["pid"], -1).astype(np.int32), mask=sel,
                            transform=grid.transform):
            geoms.append(_shape(gj).simplify(cell * 0.5))
            ids.append(int(v))
        audit_gdf = gpd.GeoDataFrame(dict(polygon=ids), geometry=geoms, crs=grid.crs).dissolve(
            by="polygon", as_index=False)
        t = tab.loc[audit_gdf["polygon"]]
        for c in ("recorded", "suggested", "score", "p_recorded", "p_suggested", "share_suggested", "tier"):
            audit_gdf[c] = t[c].to_numpy()
        audit_gdf["relabeled"] = t["relabelled"].astype(int).to_numpy()
        # neighbouring suspect tiles with the same recorded / suggested unit and tier form one suspect area
        audit_gdf["_w"] = audit_gdf.geometry.area
        audit_gdf["_ws"] = audit_gdf["score"] * audit_gdf["_w"]
        audit_gdf = audit_gdf.dissolve(by=["recorded", "suggested", "tier"], as_index=False,
                                       aggfunc=dict(_w="sum", _ws="sum", relabeled="max", p_recorded="mean",
                                                    p_suggested="mean", share_suggested="mean"))
        audit_gdf = audit_gdf.explode(index_parts=False).reset_index(drop=True)
        audit_gdf["score"] = np.round(audit_gdf["_ws"] / audit_gdf["_w"], 3)
        audit_gdf = audit_gdf.drop(columns=["_w", "_ws"])
        for c in ("p_recorded", "p_suggested", "share_suggested"):
            audit_gdf[c] = audit_gdf[c].round(3)
        audit_gdf["area_ha"] = np.round(audit_gdf.geometry.area / 1e4, 1)
        audit_gdf = audit_gdf.sort_values(["tier", "score"], ascending=[True, False]).reset_index(drop=True)
        audit_gdf.insert(0, "rank", np.arange(1, len(audit_gdf) + 1))
    legacy = legacy_orig                          # outputs are compared with the map as given
    if gr is not None:
        labels = labels[:n_lab0]
        n_cls = n_lab0
        is_cover = is_cover_real
    if p.smooth_contacts:
        from gamma.mapping import smooth
        prog(94, "smooth contacts")
        fine, fgrid, zone = smooth.fine_classes(final, legacy, geology, p.unit_field, labels, grid,
                                                factor=p.output_refine, return_zone=True)
        fcell = float(fgrid.res[0])
        csm = p.contact_smooth_m if p.contact_smooth_m > 0 else (0.0 if p.contact_smooth_m < 0 else 2.0 * cell)
        # rebuilt contacts: full smoothing length; contacts kept from the original map: ≈ 1 output cell
        polys = smooth.smooth_polygons(fine, fgrid, labels,
                                       simplify=p.simplify_m if p.simplify_m > 0 else 0.75 * fcell, smooth_m=csm,
                                       zone=zone, smooth_outside_m=min(csm, fcell))
        summary["contact_smooth_m"] = csm
        summary["output_cell_m"] = fcell
        del fine
        if p.snap_contacts_to_faults and faults_eff is not None and len(faults_eff):
            tol = max(1.5 * cell, csm / 2.0)
            zr = ndimage.binary_dilation(zone, iterations=2)
            finv = ~fgrid.transform

            def piece_filter(pc, status):
                # snap where the contact was rebuilt (it follows no drawn line) or where the fault itself was
                # relocated / added from the ground survey; contacts kept from the original map keep their geometry
                if status != "original":
                    return True
                n_ = max(3, int(pc.length / fcell))
                d_ = np.linspace(0, pc.length, n_)
                xy_ = np.array([(pc.interpolate(t).x, pc.interpolate(t).y) for t in d_])
                frac = 0.0
                for off in (-0.5 * tol, 0.5 * tol):
                    dxy = np.gradient(xy_, axis=0)
                    nrm = np.column_stack([-dxy[:, 1], dxy[:, 0]])
                    nrm /= np.maximum(np.hypot(nrm[:, 0], nrm[:, 1]), 1e-9)[:, None]
                    q = xy_ + off * nrm
                    cc_, rr_ = finv * (q[:, 0], q[:, 1])
                    rr_ = np.clip(np.asarray(rr_, int), 0, zr.shape[0] - 1)
                    cc_ = np.clip(np.asarray(cc_, int), 0, zr.shape[1] - 1)
                    frac += zr[rr_, cc_].mean() / 2
                return frac >= 0.3
            polys, snapped = smooth.snap_to_faults(polys, faults_eff, "unit", tol_m=tol, piece_filter=piece_filter)
            summary["contacts_on_faults_km"] = round(snapped / 1000.0, 2)
            if snapped:
                msgs.append(f"faults as contacts: {snapped / 1000:.1f} km of contacts snapped to fault traces "
                            f"(strip ±{tol:.0f} m)")
    else:
        simplify = p.simplify_m if p.simplify_m > 0 else cell
        polys = to_polygons(final, grid, labels, simplify)
    pmax_img = img(pmax_f)
    ent_img = img(ent_f)
    z = _zonal(polys, grid, dict(prob=pmax_img, entropy=ent_img, legacy=legacy, cover=is_cover.astype(float),
                                 aoa=(aoa_img.astype(float) if aoa_img is not None else np.ones((H, W)))),
               dict(legacy="majority"))
    polys["area_ha"] = polys.geometry.area / 1e4
    polys["prob"] = np.round(z["prob"], 3)
    polys["entropy"] = np.round(z["entropy"], 3)
    polys["in_aoa"] = np.round(z["aoa"], 3)
    polys["legacy"] = [labels[c] if c >= 0 else "" for c in z["legacy"]]
    polys["changed"] = (polys["legacy"] != polys["unit"]).astype(int)
    if cover_codes:                               # share of the polygon that was mapped as cover
        polys["under_cov"] = np.round(z["cover"], 3)
    polys = polys.reset_index(drop=True)
    polys.insert(0, "poly_id", np.arange(1, len(polys) + 1))

    changed = np.where((final >= 0) & (legacy >= 0), (final != legacy).astype(np.int16), -1)
    summary["changed_fraction"] = float(np.mean(changed[changed >= 0] == 1)) if (changed >= 0).any() else np.nan
    cmp = val.compare_rasters(final, legacy, labels, cell, tolerance=buffer_m)
    for k, v in cmp["summary"].items():
        summary[f"vs_legacy_{k}"] = v
    tables["vs_legacy_per_unit"] = cmp["per_class"]

    # per-unit area table
    ar = []
    for c, l in enumerate(labels):
        ar.append(dict(unit=l, legacy_km2=np.sum(legacy == c) * cell * cell / 1e6,
                       result_km2=np.sum(final == c) * cell * cell / 1e6, modelled=c not in dropped))
    tables["unit_areas"] = pd.DataFrame(ar)

    import geopandas as gpd
    train = gpd.GeoDataFrame(dict(unit=[labels[c] for c in ytr], fold=folds_sp),
                             geometry=gpd.points_from_xy(xs, ys), crs=grid.crs)
    summary["n_training"] = int(len(ytr))
    summary["n_features"] = int(F)
    summary["seconds"] = round(time.time() - t0, 1)
    prog(100, "done")
    return Result(labels=labels, classes=final, model_classes=img(model_cls_f, -1, np.int32), legacy=legacy,
                  pmax=pmax_img, entropy=ent_img, margin=img(margin_f), aoa=aoa_img, di=di_img,
                  changed=changed, polygons=polys, training=train, tables=tables, summary=summary, messages=msgs,
                  audit=audit_gdf, faults=faults_eff)
