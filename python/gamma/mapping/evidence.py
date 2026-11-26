"""Evidence layers for the ML refinement: generate the gamma-ray grids (elements, ratios, indices) and test which of
them are reliable evidence of the geological map.

Why a test is needed: a grid that is not related to the mapped units (noise, a channel dominated by moisture or
terrain effects, a ratio of two noisy low-count channels …) gives the classifier extra dimensions in which the
training samples are separated by chance. Random Forest copes with a few of them but not with many: they dilute the
informative splits and the spatially cross-validated accuracy drops (Guyon & Elisseeff 2003; Kuhn & Johnson 2013).
The test therefore keeps a layer only if it is related to the units AND improves the spatial cross-validation.

* ``generate``    K, eTh, eU (+ TC) → elements, ratios, log-ratios, F-parameter, Kd / Ud, U²/Th, ternary
                  proportions, principal components (log space).
* ``relevance``   per layer, against the units of the ORIGINAL map (inner cells — away from contacts — and without
                  cover units; the truth is never used):
                  - ``eps2``      Kruskal–Wallis effect size ε² = H / (n − 1): how much of the (rank) variance is
                                  between units (0 = unrelated, 1 = perfectly separated);
                  - ``nmi``       normalised mutual information with the unit;
                  - ``single_cv`` balanced accuracy of a one-layer classifier, spatial block CV, and its ``lift`` over
                                  chance (1 / number of units).
* ``select``      layers ranked by ε²; rejected when ε² < ``min_eps2`` or lift < ``min_lift`` (low relevance) or
                  |Spearman r| ≥ ``max_corr`` with a selected layer (redundant); the others are added one by one
                  (forward selection) and kept only if the spatially cross-validated balanced accuracy of a Random
                  Forest rises by ≥ ``min_gain``.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

# minimum denominators / numerators (K %, eTh ppm, eU ppm): ratios of near-zero counts are noise (IAEA 2003)
FLOOR = {"K": 0.1, "Th": 1.0, "U": 0.3}


def _a(x) -> np.ndarray:
    return np.ma.filled(np.ma.asarray(x, float), np.nan).astype(np.float64)


def _ratio(n, d, fn, fd):
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where((d > fd) & (n > fn * 0.5), n / d, np.nan)


def _log_ratio(n, d, fn, fd):
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where((d > fd) & (n > fn * 0.5), np.log10(np.maximum(n, fn * 0.5) / d), np.nan)


PRODUCTS = {
    "K": "potassium (%)", "Th": "equivalent thorium (ppm)", "U": "equivalent uranium (ppm)",
    "TC": "total count / dose rate",
    "Th_K": "eTh/K", "U_K": "eU/K", "U_Th": "eU/eTh", "K_Th": "K/eTh",
    "lTh_K": "log10 eTh/K", "lU_Th": "log10 eU/eTh", "lU_K": "log10 eU/K",
    "F": "F-parameter K·eU/eTh (Efimov 1978)", "Kd": "Th-normalised K deviation (Saunders et al. 1993)",
    "Ud": "Th-normalised U deviation", "U2_Th": "eU²/eTh", "dose": "air dose rate 13.078 K + 5.675 eU + 2.494 eTh",
    "pK": "ternary proportion of K", "pTh": "ternary proportion of eTh", "pU": "ternary proportion of eU",
    "PC1": "1st principal component of log K, eTh, eU", "PC2": "2nd principal component", "PC3": "3rd principal component",
}
# background-relative (local) contrast enhancement — NOT monotonic, so it changes what a tree model sees: the regional
# background (moisture, vegetation, regolith, attenuation) is removed and small differences between neighbouring units
# are amplified. Ceiling test (chapter 10): +2.6 to +4.9 accuracy points; a global transfer function: 0.
LOCAL_TRANSFORMS = {"lz": ("local_z", "local standardisation (Wallis)"),
                    "res": ("residual", "regional–residual (x − Gaussian background)"),
                    "ctr": ("contrast", "contrast coefficient (x / local median)")}
LOCAL_RADII_M = (3000.0, 6000.0)   # windows larger than the units (1.5 km removes the unit signal)
for _c in ("K", "Th", "U"):
    for _k, (_m, _d) in LOCAL_TRANSFORMS.items():
        for _r in LOCAL_RADII_M:
            PRODUCTS[f"{_c}_{_k}{int(_r / 1000 * 10):02d}"] = f"{_c}: {_d}, radius {_r / 1000:g} km"


def local_contrast(K, Th, U, cell: float, radii_m=LOCAL_RADII_M, kinds=tuple(LOCAL_TRANSFORMS)) -> Dict[str, np.ndarray]:
    """Background-relative contrast grids of K, eTh, eU (names e.g. ``K_lz15`` = local standardisation, 1.5 km)."""
    from gamma import enhance
    out = {}
    for c, a in (("K", K), ("Th", Th), ("U", U)):
        a = _a(a)
        for k in kinds:
            m = LOCAL_TRANSFORMS[k][0]
            for r in radii_m:
                out[f"{c}_{k}{int(r / 1000 * 10):02d}"] = _a(enhance.local(a, m, radius=float(r), cell=float(cell)))
    return out


def generate(K, Th, U, TC=None, which: Optional[Sequence[str]] = None,
             floor: Optional[Dict[str, float]] = None, cell: float = 0.0) -> Dict[str, np.ndarray]:
    """All gamma-ray evidence grids that can be derived from K, eTh, eU (+ TC). NaN where undefined. With ``cell``
    (grid cell size, m) also the local contrast grids (``local_contrast``)."""
    fl = dict(FLOOR, **(floor or {}))
    k, t, u = _a(K), _a(Th), _a(U)
    fk, ft, fu = fl["K"], fl["Th"], fl["U"]
    out: Dict[str, np.ndarray] = {"K": k, "Th": t, "U": u}
    if TC is not None:
        out["TC"] = _a(TC)
    out["Th_K"] = _ratio(t, k, ft, fk)
    out["U_K"] = _ratio(u, k, fu, fk)
    out["U_Th"] = _ratio(u, t, fu, ft)
    out["K_Th"] = _ratio(k, t, fk, ft)
    out["lTh_K"] = _log_ratio(t, k, ft, fk)
    out["lU_Th"] = _log_ratio(u, t, fu, ft)
    out["lU_K"] = _log_ratio(u, k, fu, fk)
    with np.errstate(invalid="ignore", divide="ignore"):
        out["F"] = np.where(t > ft, k * u / t, np.nan)
        ok = np.isfinite(k) & np.isfinite(t) & (t > ft)
        if ok.any():
            ks = (np.nanmean(k[ok]) / np.nanmean(t[ok])) * t
            us = (np.nanmean(u[ok & np.isfinite(u)]) / np.nanmean(t[ok])) * t
            out["Kd"] = np.where(ok, (k - ks) / ks, np.nan)
            out["Ud"] = np.where(ok & np.isfinite(u), (u - us) / us, np.nan)
        out["U2_Th"] = np.where((t > ft) & np.isfinite(u), np.maximum(u, 0) ** 2 / t, np.nan)
        out["dose"] = 13.078 * k + 5.675 * u + 2.494 * t
        # ternary proportions of the channels normalised by their medians (as in a ternary RGB image)
        nk, nt, nu = (np.maximum(x, 0) / max(np.nanmedian(x), 1e-9) for x in (k, t, u))
        s = nk + nt + nu
        out["pK"], out["pTh"], out["pU"] = (np.where(s > 0, x / s, np.nan) for x in (nk, nt, nu))
    # principal components of the log channels (standardised)
    L = np.stack([np.log10(np.maximum(k, fk * 0.5)), np.log10(np.maximum(t, ft * 0.5)),
                  np.log10(np.maximum(u, fu * 0.5))], axis=-1)
    good = np.isfinite(L).all(axis=-1)
    if good.sum() > 10:
        Z = L[good]
        mu, sd = Z.mean(0), Z.std(0) + 1e-12
        Z = (Z - mu) / sd
        w, V = np.linalg.eigh(np.cov(Z.T))
        V = V[:, np.argsort(w)[::-1]]
        V *= np.sign(V[0:1, :] + 1e-12)                      # sign convention: + K loading
        for i in range(3):
            pc = np.full(k.shape, np.nan)
            pc[good] = Z @ V[:, i]
            out[f"PC{i + 1}"] = pc
    if cell > 0:
        out.update(local_contrast(k, t, u, cell))
    if which is not None:
        out = {n: v for n, v in out.items() if n in which}
    return out


# ------------------------------------------------------------------------------------------------ relevance
def _blocks(rows: np.ndarray, cols: np.ndarray, shape: Tuple[int, int], n_side: int = 4) -> np.ndarray:
    # large blocks (≈ ¼ of the extent): smooth layers unrelated to the geology must not pass because of spatial
    # autocorrelation between neighbouring blocks (Roberts et al. 2017; Meyer et al. 2018)
    b = max(1, int(np.ceil(max(shape) / n_side)))
    return (rows // b) * (shape[1] // b + 1) + cols // b


def _sample(labels: np.ndarray, ok: np.ndarray, max_per_class: int, seed: int):
    rng = np.random.default_rng(seed)
    idx = []
    for c in np.unique(labels[ok]):
        w = np.flatnonzero(ok.ravel() & (labels.ravel() == c))
        if len(w) > max_per_class:
            w = rng.choice(w, max_per_class, replace=False)
        idx.append(w)
    return np.concatenate(idx) if idx else np.zeros(0, int)


def _cv_bal_acc(X: np.ndarray, y: np.ndarray, groups: np.ndarray, model: str = "rf", folds: int = 3,
                seed: int = 0, n_estimators: int = 80) -> float:
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import GroupKFold
    ng = len(np.unique(groups))
    if ng < 2:
        return np.nan
    gkf = GroupKFold(n_splits=min(folds, ng))
    yt, yp = [], []
    for tr, te in gkf.split(X, y, groups):
        if len(np.unique(y[tr])) < 2:
            continue
        if model == "tree":
            from sklearn.tree import DecisionTreeClassifier
            m = DecisionTreeClassifier(max_depth=4, min_samples_leaf=20, random_state=seed)
        else:
            from sklearn.ensemble import RandomForestClassifier
            m = RandomForestClassifier(n_estimators=n_estimators, min_samples_leaf=3, n_jobs=-1, random_state=seed)
        m.fit(X[tr], y[tr])
        yt.append(y[te])
        yp.append(m.predict(X[te]))
    if not yt:
        return np.nan
    return float(balanced_accuracy_score(np.concatenate(yt), np.concatenate(yp)))


def relevance(layers: Dict[str, np.ndarray], labels: np.ndarray, use: np.ndarray, max_per_class: int = 1500,
              seed: int = 0) -> Tuple[pd.DataFrame, Dict]:
    """Relevance of every layer to the units of ``labels`` (int raster, −1 = none) on the cells ``use``."""
    from scipy.stats import kruskal
    from sklearn.feature_selection import mutual_info_classif
    names = list(layers)
    stack = np.stack([_a(layers[n]) for n in names], axis=-1)
    ok = use & (labels >= 0)
    idx = _sample(labels, ok, max_per_class, seed)
    H, W = labels.shape
    rows, cols = np.divmod(idx, W)
    y_all = labels.ravel()[idx]
    g_all = _blocks(rows, cols, (H, W))
    k = len(np.unique(y_all))
    out = []
    for j, n in enumerate(names):
        x = stack.reshape(-1, len(names))[idx, j]
        f = np.isfinite(x)
        x, y, g = x[f], y_all[f], g_all[f]
        row = dict(layer=n, coverage=float(f.mean()) if len(f) else 0.0)
        if len(np.unique(y)) < 2 or len(x) < 20 or np.nanstd(x) == 0:
            row.update(eps2=0.0, nmi=0.0, single_cv=np.nan, lift=0.0)
            out.append(row)
            continue
        groups_ = [x[y == c] for c in np.unique(y)]
        try:
            Hs = kruskal(*groups_).statistic
            eps2 = float(Hs / (len(x) - 1))
        except ValueError:
            eps2 = 0.0
        hy = -np.sum([(np.mean(y == c)) * np.log(np.mean(y == c)) for c in np.unique(y)])
        mi = float(mutual_info_classif(x[:, None], y, random_state=seed)[0])
        sc = _cv_bal_acc(x[:, None], y, g, model="tree", seed=seed)
        row.update(eps2=round(eps2, 4), nmi=round(mi / hy, 4) if hy > 0 else 0.0, single_cv=round(sc, 4),
                   lift=round(sc - 1.0 / k, 4) if np.isfinite(sc) else 0.0)
        out.append(row)
    tab = pd.DataFrame(out).sort_values("eps2", ascending=False).reset_index(drop=True)
    data = dict(stack=stack, names=names, idx=idx, y=y_all, groups=g_all, n_classes=k)
    return tab, data


def select(layers: Dict[str, np.ndarray], labels: np.ndarray, use: np.ndarray, min_eps2: float = 0.05,
           min_lift: float = 0.02, max_corr: float = 0.95, min_gain: float = 0.003, max_per_class: int = 1500,
           keep: Sequence[str] = (), seed: int = 0, progress=None) -> Tuple[List[str], pd.DataFrame]:
    """Forward selection of reliable evidence layers. ``keep`` = layers always kept (e.g. the fault distance).
    Returns (selected names, table with eps2 / nmi / single_cv / lift / max_corr / gain / status)."""
    from scipy.stats import spearmanr
    tab, d = relevance(layers, labels, use, max_per_class, seed)
    stack, names, idx, y, g = d["stack"], d["names"], d["idx"], d["y"], d["groups"]
    Xall = stack.reshape(-1, len(names))[idx]
    col = {n: j for j, n in enumerate(names)}
    # median-impute for the CV (RF has no NaN support in older scikit-learn); coverage is reported separately
    med = np.nanmedian(Xall, axis=0)
    Xf = np.where(np.isfinite(Xall), Xall, med[None, :])
    tab["max_corr"] = np.nan
    tab["gain"] = np.nan
    tab["status"] = ""
    selected = [n for n in keep if n in col]
    score = _cv_bal_acc(Xf[:, [col[n] for n in selected]], y, g, seed=seed) if selected else 1.0 / d["n_classes"]
    base = score
    for i, r in tab.iterrows():
        n = r["layer"]
        if progress:
            progress(int(100 * i / max(len(tab), 1)), n)
        if n in selected:
            tab.at[i, "status"] = "kept (always)"
            continue
        if r["eps2"] < min_eps2 or r["lift"] < min_lift:
            tab.at[i, "status"] = "rejected: low relevance"
            continue
        if selected:
            cs = [abs(spearmanr(Xf[:, col[n]], Xf[:, col[s]])[0]) for s in selected]
            mc = float(np.nanmax(cs))
            tab.at[i, "max_corr"] = round(mc, 3)
            if mc >= max_corr:
                tab.at[i, "status"] = "rejected: redundant"
                continue
        s2 = _cv_bal_acc(Xf[:, [col[m] for m in selected + [n]]], y, g, seed=seed)
        tab.at[i, "gain"] = round(s2 - score, 4)
        if s2 >= score + min_gain:
            selected.append(n)
            score = s2
            tab.at[i, "status"] = "selected"
        else:
            tab.at[i, "status"] = "rejected: no gain in spatial CV"
    tab.attrs.update(cv_selected=score, cv_start=base)
    return selected, tab


def cv_accuracy(layers: Dict[str, np.ndarray], labels: np.ndarray, use: np.ndarray, names: Sequence[str],
                max_per_class: int = 1500, seed: int = 0) -> float:
    """Spatial-CV balanced accuracy of a Random Forest on the given layers (for comparisons / reports)."""
    sub = {n: layers[n] for n in names}
    _tab, d = relevance(sub, labels, use, max_per_class, seed)
    X = d["stack"].reshape(-1, len(d["names"]))[d["idx"]]
    med = np.nanmedian(X, axis=0)
    X = np.where(np.isfinite(X), X, med[None, :])
    return _cv_bal_acc(X, d["y"], d["groups"], seed=seed)
