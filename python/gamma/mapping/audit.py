"""Polygon audit — case 2 'lithology recorded incorrectly'.

A whole polygon (or a part of one) of the original map may carry the wrong unit. Cell-by-cell relabelling cannot fix
this: the model learns the wrong label from the area itself, and the safeguards (rightly) protect the mapped unit.
The audit judges areas instead of cells:

1. regions = connected areas of one unit in the rasterised original map (cover units are skipped); every region is
   split into tiles of about ``tile_m`` (a wrongly recorded area is often merged with a correctly mapped polygon of
   the same recorded unit — the mapper extended the unit — so the region as a whole looks half right);
2. the regions are split into ``n_groups`` groups, the regions of every unit spread over the groups; for each group a
   classifier is trained on the inner cells (contacts buffered off) of all OTHER regions and predicts every cell of
   the held-out regions (leave-region-group-out: an area is never judged by a model that has seen its own label);
3. per tile (its inner cells, away from contacts): mean class probability p̄ and the share of cells whose most likely
   unit is c. A tile recorded as A is a
   'suspect' when p̄(B) − p̄(A) ≥ ``min_score`` and share(B) ≥ ``min_share`` for a unit B mapped within ``radius_m``;
   'strong' when the score ≥ 0.6, share ≥ 0.8 and p̄(A) ≤ 0.1. A unit that is (almost) only the held-out area
   cannot be judged;
4. with ``apply`` the strong tiles are relabelled and the audit is repeated (``iterations``) so that they no longer
   contaminate the training of the others.

Benchmark (docs/basis/10, case 2): the scores separate mislabelled from correct areas well where the units differ
radiometrically; where mapped units are defined by age / stratigraphy rather than lithology many correct areas also
look like another unit. The audit is therefore a SCREENING tool by default (ranked suspects for field checking);
relabelling is opt-in and limited to the strong tier.
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import ndimage


def polygon_ids(legacy: np.ndarray, skip_codes: Sequence[int] = ()) -> Tuple[np.ndarray, np.ndarray]:
    """(region id raster (−1 none), unit code of every region) — 8-connected regions of each unit."""
    pid = np.full(legacy.shape, -1, np.int32)
    units: List[int] = []
    n = 0
    s8 = np.ones((3, 3), bool)
    for c in np.unique(legacy[legacy >= 0]):
        if c in skip_codes:
            continue
        lab, k = ndimage.label(legacy == c, structure=s8)
        m = lab > 0
        pid[m] = lab[m] - 1 + n
        units += [int(c)] * k
        n += k
    return pid, np.asarray(units, int)


def tile_ids(pid: np.ndarray, tile_cells: int, min_cells: int) -> Tuple[np.ndarray, np.ndarray]:
    """(tile id raster, region of every tile): regions cut by a square lattice of ``tile_cells``; tiles smaller than
    ``min_cells`` are merged into the region's largest tile."""
    H, W = pid.shape
    r, c = np.mgrid[0:H, 0:W]
    key = np.where(pid >= 0, pid.astype(np.int64) * 10_000_000 + (r // tile_cells) * 10_000 + (c // tile_cells), -1)
    ok = key >= 0
    uk, inv = np.unique(key[ok], return_inverse=True)
    tid = np.full(pid.shape, -1, np.int64)
    tid[ok] = inv
    treg = (uk // 10_000_000).astype(int)
    size = np.bincount(inv, minlength=uk.size)
    small = size < min_cells
    if small.any():                                   # merge fragments into the largest tile of the same region
        big = {}
        for t in np.argsort(-size):
            big.setdefault(treg[t], t)
        lut = np.arange(uk.size)
        lut[small] = [big[treg[t]] for t in np.flatnonzero(small)]
        tid[ok] = lut[tid[ok]]
        keep, inv2 = np.unique(tid[ok], return_inverse=True)
        tid[ok] = inv2
        treg = treg[keep]
    return tid.astype(np.int32), treg


def polygon_audit(X3: np.ndarray, valid: np.ndarray, legacy: np.ndarray, labels: Sequence[str],
                  inner: np.ndarray, skip_codes: Sequence[int] = (), model: str = "rf", n_estimators: int = 200,
                  seed: int = 42, n_jobs: int = 1, cell: float = 100.0, min_cells: int = 20, n_groups: int = 5,
                  min_score: float = 0.3, min_share: float = 0.6, radius_m: float = 3000.0, max_per_poly: int = 300,
                  iterations: int = 2, min_train: int = 50, apply: bool = False, tile_m: float = 0.0,
                  strong: Tuple[float, float, float] = (0.6, 0.8, 0.1), progress=None) -> Dict:
    """Returns dict(corrected=legacy raster (strong tiles relabelled when ``apply``), table=DataFrame per judged
    tile ranked by score (tier 'strong' / 'suspect' / 'ok'), pid=tile id raster, flagged=relabelled tile ids,
    suspects=ids of strong + suspect tiles)."""
    from gamma.mapping.pipeline import make_model
    prog = progress or (lambda *_: None)
    rng = np.random.default_rng(seed)
    n_cls = len(labels)
    reg, runit = polygon_ids(legacy, skip_codes)
    n_reg = len(runit)
    empty = dict(corrected=legacy.copy(), table=pd.DataFrame(), pid=np.full(legacy.shape, -1, np.int32), flagged=[],
                 suspects=[])
    if n_reg < 2:
        return empty
    tile_cells = max(4, int(round((tile_m if tile_m > 0 else max(1000.0, 8 * cell)) / cell)))
    tid, treg = tile_ids(reg, tile_cells, min_cells)
    n_t = len(treg)
    tunit = runit[treg]
    flat_reg, flat_t = reg.ravel(), tid.ravel()
    ok = valid.ravel() & (flat_t >= 0)
    rsize = np.bincount(flat_reg[ok], minlength=n_reg)
    tsize = np.bincount(flat_t[ok], minlength=n_t)
    # training cells: inner cells, at most max_per_poly per tile
    tr_idx = np.flatnonzero((inner.ravel() >= 0) & ok)
    rng.shuffle(tr_idx)
    tr_idx = tr_idx[np.argsort(flat_t[tr_idx], kind="stable")]
    first = np.searchsorted(flat_t[tr_idx], np.arange(n_t))
    tr_idx = tr_idx[(np.arange(tr_idx.size) - first[flat_t[tr_idx]]) < max_per_poly]
    Xf = X3.reshape(-1, X3.shape[-1])
    # cells to judge: INNER cells (away from contacts, like the training cells — cells near a contact carry the
    # gridding smear of the neighbour unit) of tiles with ≥ min_cells of them, at most 1000 per tile
    inner_ok = (inner.ravel() >= 0) & ok
    isize = np.bincount(flat_t[inner_ok], minlength=n_t)
    jd_idx = np.flatnonzero(inner_ok & (isize[np.maximum(flat_t, 0)] >= min_cells))
    rng.shuffle(jd_idx)
    jd_idx = jd_idx[np.argsort(flat_t[jd_idx], kind="stable")]
    first_j = np.searchsorted(flat_t[jd_idx], np.arange(n_t))
    jd_idx = jd_idx[(np.arange(jd_idx.size) - first_j[flat_t[jd_idx]]) < 1000]
    # groups of REGIONS: the regions of every unit spread over the groups (largest first, round robin)
    group = np.zeros(n_reg, int)
    for c in np.unique(runit):
        ii = np.flatnonzero(runit == c)
        ii = ii[np.argsort(-rsize[ii] + rng.random(ii.size))]
        group[ii] = (np.arange(ii.size) + int(rng.integers(n_groups))) % n_groups
    tgroup = group[treg]
    tr_unit0 = tunit[flat_t[tr_idx]]
    n_tot = np.bincount(tr_unit0, minlength=n_cls).astype(float)
    n_out = np.zeros((n_groups, n_cls))
    for g in range(n_groups):
        n_out[g] = np.bincount(tr_unit0[tgroup[flat_t[tr_idx]] != g], minlength=n_cls)
    learnable = n_out >= np.maximum(min_train, 0.25 * n_tot)[None, :]
    # units mapped near each tile (candidate replacements)
    near = np.zeros((n_t, n_cls), bool)
    for c in range(n_cls):
        present = legacy == c
        if not present.any() or c in skip_codes:
            continue
        d = ndimage.distance_transform_edt(~present) * cell
        close = (d <= radius_m).ravel() & (flat_t >= 0)
        near[np.unique(flat_t[close]), c] = True
    cur = tunit.copy()
    P = np.zeros((n_t, n_cls))
    share = np.zeros((n_t, n_cls))
    best = np.full(n_t, -1)
    judged = np.zeros(n_t, bool)
    for it in range(max(1, iterations)):
        P[:] = 0
        share[:] = 0
        for g in range(n_groups):
            prog(int(100 * (it * n_groups + g) / (iterations * n_groups)), f"polygon audit {it + 1}.{g + 1}")
            tr = tr_idx[tgroup[flat_t[tr_idx]] != g]
            jd = jd_idx[tgroup[flat_t[jd_idx]] == g]
            if tr.size == 0 or jd.size == 0:
                continue
            m = make_model(model, n_estimators, seed + it * 10 + g, n_jobs)
            m.fit(Xf[tr], cur[flat_t[tr]])
            pr = np.zeros((jd.size, n_cls))
            pr[:, m.classes_] = m.predict_proba(Xf[jd])
            pj = flat_t[jd]
            np.add.at(P, pj, pr)
            np.add.at(share, (pj, np.argmax(pr, axis=1)), 1.0)
        cnt = np.bincount(flat_t[jd_idx], minlength=n_t).astype(float)
        judged = (cnt > 0) & learnable[tgroup, tunit]
        P[cnt > 0] /= cnt[cnt > 0, None]
        share[cnt > 0] /= cnt[cnt > 0, None]
        new = tunit.copy()
        best[:] = -1
        for i in np.flatnonzero(judged):
            a = tunit[i]
            cand = near[i] & learnable[tgroup[i]]
            cand[a] = False
            for c in skip_codes:
                cand[c] = False
            if not cand.any():
                continue
            b = int(np.flatnonzero(cand)[np.argmax(P[i, cand])])
            best[i] = b
            if apply and P[i, b] - P[i, a] >= strong[0] and share[i, b] >= strong[1] and P[i, a] <= strong[2]:
                new[i] = b
        if np.array_equal(new, cur):
            break
        cur = new
    flagged = np.flatnonzero(cur != tunit)
    corrected = legacy.copy()
    if flagged.size:
        sel = np.isin(tid, flagged)
        corrected[sel] = cur[tid[sel]]
    rows = []
    for i in np.flatnonzero(judged & (best >= 0)):
        a, b = tunit[i], best[i]
        sc = P[i, b] - P[i, a]
        if sc >= strong[0] and share[i, b] >= strong[1] and P[i, a] <= strong[2]:
            tier = "strong"
        elif sc >= min_score and share[i, b] >= min_share:
            tier = "suspect"
        else:
            tier = "ok"
        rows.append(dict(polygon=int(i), region=int(treg[i]), recorded=labels[a], suggested=labels[b],
                         score=round(sc, 3), p_recorded=round(P[i, a], 3), p_suggested=round(P[i, b], 3),
                         share_suggested=round(share[i, b], 3), area_km2=round(tsize[i] * cell * cell / 1e6, 3),
                         tier=tier, relabelled=bool(cur[i] != a)))
    tab = pd.DataFrame(rows)
    if len(tab):
        tab = tab.sort_values("score", ascending=False).reset_index(drop=True)
        tab.insert(0, "rank", np.arange(1, len(tab) + 1))
    suspects = tab.loc[tab["tier"] != "ok", "polygon"].astype(int).tolist() if len(tab) else []
    return dict(corrected=corrected, table=tab, pid=tid, flagged=[int(i) for i in flagged], suspects=suspects)
