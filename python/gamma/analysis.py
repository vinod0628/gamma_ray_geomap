"""Multivariate analysis of radiometric data (GUI-free): PCA, unsupervised classification, unit signatures.

* :func:`prepare_matrix`  — columns -> matrix with optional log10 or centred log-ratio (clr) transform and
  standardisation (z-scores). The clr transform (Aitchison 1986) treats K, eTh, eU as compositional parts.
* :func:`pca`             — principal components (SVD of the standardised matrix): scores, loadings, explained
  variance.
* :func:`cluster`         — k-means or Gaussian mixture (optionally choosing k by BIC) -> labels.
* :func:`unit_signatures` — per-unit statistics, Kruskal–Wallis tests, F-ratio ranking and pairwise
  Jeffries–Matusita separability between units (Gaussian assumption; 0 = identical, 2 = fully separable).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


def prepare_matrix(data: Dict[str, np.ndarray], transform: str = "none", standardize: bool = True
                   ) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """(X (n_valid × p), valid mask (n,), names). ``transform`` = "none" | "log" | "clr"."""
    names = list(data)
    X = np.column_stack([np.asarray(np.ma.filled(np.ma.asarray(data[n], float), np.nan), float).ravel()
                         for n in names])
    if transform in ("log", "clr"):
        with np.errstate(invalid="ignore", divide="ignore"):
            X = np.where(X > 0, np.log(X), np.nan)
            if transform == "log":
                X = X / np.log(10)
    valid = np.isfinite(X).all(axis=1)
    Xv = X[valid]
    if transform == "clr" and Xv.size:
        Xv = Xv - Xv.mean(axis=1, keepdims=True)
    if standardize and Xv.size:
        mu = Xv.mean(axis=0)
        sd = Xv.std(axis=0)
        sd[sd == 0] = 1.0
        Xv = (Xv - mu) / sd
    return Xv, valid, names


def pca(Xv: np.ndarray, names: Sequence[str], n_components: Optional[int] = None) -> Dict:
    """PCA by SVD. Returns scores (n × k), loadings DataFrame (variables × PCs, correlation-type loadings
    = eigenvector · sqrt(eigenvalue)), eigenvectors, explained variance table."""
    n, p = Xv.shape
    k = p if n_components is None else max(1, min(int(n_components), p))
    Xc = Xv - Xv.mean(axis=0)
    _u, s, vt = np.linalg.svd(Xc, full_matrices=False)
    eig = s ** 2 / max(n - 1, 1)
    # sign convention: largest absolute loading of each PC positive
    for i in range(vt.shape[0]):
        j = np.argmax(np.abs(vt[i]))
        if vt[i, j] < 0:
            vt[i] = -vt[i]
    scores = Xc @ vt[:k].T
    pcs = [f"PC{i + 1}" for i in range(k)]
    loadings = pd.DataFrame((vt[:k] * np.sqrt(eig[:k])[:, None]).T, index=list(names), columns=pcs)
    vectors = pd.DataFrame(vt[:k].T, index=list(names), columns=pcs)
    tot = eig.sum() or 1.0
    var = pd.DataFrame(dict(component=[f"PC{i + 1}" for i in range(len(eig))], eigenvalue=eig,
                            explained_pct=100 * eig / tot, cumulative_pct=100 * np.cumsum(eig) / tot))
    return dict(scores=scores, loadings=loadings, vectors=vectors, variance=var)


def cluster(Xv: np.ndarray, method: str = "kmeans", k: int = 5, k_range: Optional[Tuple[int, int]] = None,
            seed: int = 0, max_fit: int = 50000) -> Dict:
    """Unsupervised classification. ``k_range`` (GMM only): choose k by the lowest BIC. Models are fitted on at
    most ``max_fit`` random samples and applied to all rows. Returns labels (0…k−1), k, bic table, centres."""
    rng = np.random.default_rng(seed)
    fit = Xv if len(Xv) <= max_fit else Xv[rng.choice(len(Xv), max_fit, replace=False)]
    bic_rows = []
    if method == "gmm":
        from sklearn.mixture import GaussianMixture
        ks = range(k_range[0], k_range[1] + 1) if k_range else [k]
        best, best_bic = None, np.inf
        for kk in ks:
            m = GaussianMixture(kk, covariance_type="full", random_state=seed, n_init=2).fit(fit)
            b = m.bic(fit)
            bic_rows.append(dict(k=kk, bic=b))
            if b < best_bic:
                best, best_bic = m, b
        model = best
        labels = model.predict(Xv)
        centres = model.means_
        prob = model.predict_proba(Xv).max(axis=1)
    else:
        from sklearn.cluster import KMeans
        model = KMeans(k, n_init=10, random_state=seed).fit(fit)
        labels = model.predict(Xv)
        centres = model.cluster_centers_
        prob = None
    # order clusters by the first variable centre (stable, interpretable numbering)
    order = np.argsort(centres[:, 0])
    remap = np.empty_like(order)
    remap[order] = np.arange(order.size)
    return dict(labels=remap[labels], k=int(order.size), centres=centres[order], bic=pd.DataFrame(bic_rows),
                prob=prob)


def jeffries_matusita(a: np.ndarray, b: np.ndarray) -> float:
    """JM distance between two multivariate Gaussian samples (rows = observations): 2(1 − e^−B), B the
    Bhattacharyya distance."""
    if len(a) < 3 or len(b) < 3:
        return np.nan
    m1, m2 = a.mean(axis=0), b.mean(axis=0)
    c1 = np.atleast_2d(np.cov(a, rowvar=False))
    c2 = np.atleast_2d(np.cov(b, rowvar=False))
    p = c1.shape[0]
    reg = 1e-9 * np.eye(p)
    c = (c1 + c2) / 2 + reg
    d = (m1 - m2).reshape(-1, 1)
    try:
        term1 = 0.125 * float(d.T @ np.linalg.solve(c, d))
        _s, ld = np.linalg.slogdet(c)
        _s1, ld1 = np.linalg.slogdet(c1 + reg)
        _s2, ld2 = np.linalg.slogdet(c2 + reg)
        term2 = 0.5 * (ld - 0.5 * (ld1 + ld2))
    except np.linalg.LinAlgError:
        return np.nan
    B = term1 + term2
    return float(2 * (1 - np.exp(-B)))


def unit_signatures(df: pd.DataFrame, unit: str, channels: Sequence[str], min_n: int = 10,
                    transform: str = "none") -> Dict:
    """Radiometric signature of every geological unit and how well units can be separated."""
    from scipy import stats as st
    from gamma.enhance import separability
    d = df[[unit] + list(channels)].copy()
    d = d[d[unit].notna() & (d[unit].astype(str) != "")]
    d[unit] = d[unit].astype(str)
    counts = d[unit].value_counts()
    units = sorted(counts[counts >= min_n].index.tolist())
    d = d[d[unit].isin(units)]
    rows = []
    for u in units:
        g = d[d[unit] == u]
        for c in channels:
            v = g[c].to_numpy(float)
            v = v[np.isfinite(v)]
            if v.size == 0:
                continue
            rows.append(dict(unit=u, channel=c, n=v.size, mean=v.mean(), median=np.median(v), std=v.std(ddof=1)
                             if v.size > 1 else 0.0, p25=np.percentile(v, 25), p75=np.percentile(v, 75)))
    stats_tbl = pd.DataFrame(rows)
    tests = []
    for c in channels:
        groups = [d.loc[d[unit] == u, c].to_numpy(float) for u in units]
        groups = [g[np.isfinite(g)] for g in groups]
        groups = [g for g in groups if g.size >= 2]
        if len(groups) >= 2:
            h, pv = st.kruskal(*groups)
        else:
            h, pv = np.nan, np.nan
        tests.append(dict(channel=c, f_ratio=separability(d[c].to_numpy(float), d[unit].to_numpy(dtype=object)),
                          kruskal_h=h, p_value=pv))
    tests_tbl = pd.DataFrame(tests).sort_values("f_ratio", ascending=False).reset_index(drop=True)
    # JM separability on standardised (optionally log) multichannel data
    data = {c: d[c].to_numpy(float) for c in channels}
    Xv, valid, _ = prepare_matrix(data, transform, standardize=True)
    lab = d[unit].to_numpy()[valid]
    jm = pd.DataFrame(np.nan, index=units, columns=units)
    for i, a in enumerate(units):
        jm.loc[a, a] = 0.0
        for b in units[i + 1:]:
            v = jeffries_matusita(Xv[lab == a], Xv[lab == b])
            jm.loc[a, b] = jm.loc[b, a] = v
    pairs = []
    for i, a in enumerate(units):
        for b in units[i + 1:]:
            pairs.append(dict(unit_a=a, unit_b=b, jm=jm.loc[a, b]))
    pairs_tbl = pd.DataFrame(pairs).sort_values("jm").reset_index(drop=True) if pairs else pd.DataFrame()
    return dict(stats=stats_tbl, tests=tests_tbl, jm=jm, pairs=pairs_tbl, units=units, counts=counts)


def crosstab(a, b, name_a: str = "cluster", name_b: str = "unit") -> pd.DataFrame:
    t = pd.crosstab(pd.Series(a, name=name_a), pd.Series(b, name=name_b))
    return t
