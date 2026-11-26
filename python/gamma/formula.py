"""Safe formula evaluation for ratio / derived channels (survey columns or raster layers).

Examples::

    U/Th            U/K            Th/K          (Th+U)/K        U**2/Th        K*U/Th   (F-parameter)
    log10(U/Th)     (K - mean(K)) / std(K)       where(K > 0.1, U/K, nan)     Kd(K, Th)

Variables are column / layer names (case-sensitive; names that are not valid identifiers can be written in
backticks: ```K_%``` ). Only arithmetic, comparisons, the functions in :data:`FUNCTIONS` and numeric constants are
allowed — the expression is parsed with :mod:`ast` and evaluated node by node (never with ``eval``).

Ratios of low-count channels are unstable: :func:`evaluate` replaces divisions by values whose absolute value is
below ``min_denominator`` with NaN (IAEA-TECDOC-1363 recommends computing ratios only where the denominator
channel is significantly above its noise level, e.g. K > 0.1–0.25 %, eTh > 1–2 ppm).
"""
from __future__ import annotations

import ast
import operator
import re
from typing import Callable, Dict, List, Mapping, Optional

import numpy as np
import pandas as pd

# ------------------------------------------------------------------------------------------------ functions


def _nan_stat(fn):
    def f(a):
        a = np.asarray(a, float)
        return fn(a[np.isfinite(a)]) if np.isfinite(a).any() else np.nan
    return f


def _zscore(a):
    a = np.asarray(a, float)
    v = a[np.isfinite(a)]
    sd = v.std()
    return (a - v.mean()) / sd if sd > 0 else a * np.nan


def _robust_z(a):
    a = np.asarray(a, float)
    v = a[np.isfinite(a)]
    med = np.median(v)
    mad = 1.4826 * np.median(np.abs(v - med))
    return (a - med) / mad if mad > 0 else a * np.nan


def _thnorm_dev(x, th):
    """Saunders et al. (1993) thorium-normalised deviation: (X - Xs) / Xs with Xs = (mean X / mean Th) · Th."""
    x, th = np.asarray(x, float), np.asarray(th, float)
    ok = np.isfinite(x) & np.isfinite(th) & (th > 0)
    ratio = np.mean(x[ok]) / np.mean(th[ok]) if ok.any() else np.nan
    xs = ratio * th
    with np.errstate(divide="ignore", invalid="ignore"):
        out = (x - xs) / xs
    return np.where(ok, out, np.nan)


def _clip(a, lo, hi):
    return np.clip(np.asarray(a, float), lo, hi)


def _where(c, a, b):
    return np.where(np.asarray(c, bool), a, b)


def _pct(a, q):
    return _nan_stat(lambda v: np.percentile(v, q))(a)


FUNCTIONS: Dict[str, Callable] = {
    "log": np.log, "ln": np.log, "log10": np.log10, "log2": np.log2, "exp": np.exp, "sqrt": np.sqrt,
    "abs": np.abs, "sin": np.sin, "cos": np.cos, "tan": np.tan, "arctan": np.arctan, "degrees": np.degrees,
    "floor": np.floor,
    "ceil": np.ceil, "round": np.round, "sign": np.sign,
    "minimum": np.minimum, "maximum": np.maximum, "clip": _clip, "where": _where, "isnan": np.isnan,
    # column statistics (scalars): normalisation inside a formula
    "mean": _nan_stat(np.mean), "median": _nan_stat(np.median), "std": _nan_stat(np.std),
    "min": _nan_stat(np.min), "max": _nan_stat(np.max), "percentile": _pct,
    "zscore": _zscore, "robust_z": _robust_z,
    # gamma-ray specific
    "Kd": _thnorm_dev, "Ud": _thnorm_dev, "thnorm": _thnorm_dev,
}
CONSTANTS = {"nan": np.nan, "pi": np.pi, "e": np.e, "inf": np.inf}

_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Pow: np.power,
        ast.Mod: np.mod, ast.FloorDiv: np.floor_divide}
_CMP = {ast.Gt: np.greater, ast.GtE: np.greater_equal, ast.Lt: np.less, ast.LtE: np.less_equal,
        ast.Eq: np.equal, ast.NotEq: np.not_equal}
_UN = {ast.USub: np.negative, ast.UAdd: np.positive, ast.Not: np.logical_not}

# common presets: (label, expression, description)
PRESETS = [
    ("eU/eTh", "U/Th", "Uranium–thorium ratio: U enrichment relative to the immobile Th (alteration, U mobility)"),
    ("eU/K", "U/K", "Uranium–potassium ratio"),
    ("eTh/K", "Th/K", "Thorium–potassium ratio: low values = K alteration (potassic/sericitic), high = "
                      "weathered / leached regolith"),
    ("K/eTh", "K/Th", "Potassium–thorium ratio (inverse of eTh/K): K enrichment"),
    ("(eTh+eU)/K", "(Th+U)/K", "Combined ratio (e.g. Galbraith & Saunders 1983 style indicators)"),
    ("eU²/eTh", "U**2/Th", "Uranium favourability index (U anomaly with U/Th weighting)"),
    ("F-parameter", "K*U/Th", "Efimov (1978) F = K·eU/eTh — K and U enrichment relative to Th (hydrothermal alteration)"),
    ("Kd (Th-normalised K)", "Kd(K, Th)", "Saunders et al. (1993): (K − Ks)/Ks, Ks = (mean K / mean Th)·Th"),
    ("Ud (Th-normalised U)", "Ud(U, Th)", "Saunders et al. (1993): (U − Us)/Us, Us = (mean U / mean Th)·Th"),
    ("Dose rate (nGy/h)", "13.078*K + 5.675*U + 2.494*Th", "Air-absorbed dose rate from the IAEA (2003) coefficients"),
    ("log10(eU/eTh)", "log10(U/Th)", "Log ratio (symmetric, better for statistics and classification)"),
    ("arctan K/eTh (0–255)", "2.83*degrees(arctan(K/Th))",
     "IAEA-TECDOC-1363 eq. 7.2: C·tan⁻¹(K/Th) maps 0…∞ onto 0–90° (symmetric about K% = Th ppm); C = 2.83 "
     "scales it to 0–255 — a uniformly scaled ratio for images"),
    ("arctan eU/eTh (0–255)", "2.83*degrees(arctan(U/Th))", "Arctan-scaled U/Th ratio (eq. 7.2 form)"),
]


class FormulaError(ValueError):
    pass


_TICKS = re.compile(r"`([^`]+)`")


def _prepare(expr: str, names: List[str]):
    """Replace `quoted names` by safe identifiers; returns (expression, mapping safe -> original)."""
    mapping = {}

    def rep(m):
        key = f"__v{len(mapping)}"
        mapping[key] = m.group(1)
        return key
    return _TICKS.sub(rep, expr.strip()), mapping


def variables(expr: str) -> List[str]:
    """Names of the variables used in ``expr`` (in order of first use)."""
    e, mapping = _prepare(expr, [])
    try:
        tree = ast.parse(e, mode="eval")
    except SyntaxError as exc:
        raise FormulaError(f"Syntax error: {exc.msg}") from exc
    calls = {id(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
    names = sorted(((n.col_offset, n.id) for n in ast.walk(tree)
                    if isinstance(n, ast.Name) and id(n) not in calls and n.id not in CONSTANTS))
    out = []
    for _pos, nid in names:                                     # in order of appearance
        v = mapping.get(nid, nid)
        if v not in out:
            out.append(v)
    return out


def evaluate(expr: str, data: Mapping[str, np.ndarray], min_denominator: float = 0.0) -> np.ndarray:
    """Evaluate ``expr`` with the arrays in ``data`` (all of one shape). Masked arrays are filled with NaN.

    Divisions by |denominator| <= ``min_denominator`` (and by 0) give NaN."""
    if hasattr(data, "columns"):                              # DataFrame: its numeric columns
        data = {str(c): pd.to_numeric(data[c], errors="coerce").to_numpy(float) for c in data.columns
                if c != "geometry" and (pd.api.types.is_numeric_dtype(data[c]) or str(c) in expr)}
    e, mapping = _prepare(expr, list(data))
    try:
        tree = ast.parse(e, mode="eval")
    except SyntaxError as exc:
        raise FormulaError(f"Syntax error: {exc.msg}") from exc

    def var(name):
        name = mapping.get(name, name)
        if name in data:
            v = data[name]
            if isinstance(v, np.ma.MaskedArray):
                return np.ma.filled(v.astype(float), np.nan)
            return np.asarray(v, dtype=float)
        if name in CONSTANTS:
            return CONSTANTS[name]
        raise FormulaError(f"Unknown name '{name}'. Available: {', '.join(sorted(data))}")

    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
                return float(node.value)
            raise FormulaError(f"Only numbers are allowed as constants, not {node.value!r}")
        if isinstance(node, ast.Name):
            return var(node.id)
        if isinstance(node, ast.BinOp):
            a, b = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Div):
                b = np.asarray(b, float)
                bad = ~np.isfinite(b) | (np.abs(b) <= max(min_denominator, 0.0))
                with np.errstate(divide="ignore", invalid="ignore"):
                    r = np.true_divide(a, np.where(bad, np.nan, b))
                return r
            op = _BIN.get(type(node.op))
            if op is None:
                raise FormulaError(f"Operator {type(node.op).__name__} is not allowed")
            with np.errstate(all="ignore"):
                return op(a, b)
        if isinstance(node, ast.UnaryOp):
            op = _UN.get(type(node.op))
            if op is None:
                raise FormulaError("Operator not allowed")
            return op(ev(node.operand))
        if isinstance(node, ast.Compare):
            left = ev(node.left)
            res = None
            for op, comp in zip(node.ops, node.comparators):
                f = _CMP.get(type(op))
                if f is None:
                    raise FormulaError("Comparison not allowed")
                right = ev(comp)
                with np.errstate(invalid="ignore"):
                    r = f(left, right)
                res = r if res is None else np.logical_and(res, r)
                left = right
            return res.astype(float)
        if isinstance(node, ast.BoolOp):
            vals = [np.asarray(ev(v), bool) for v in node.values]
            f = np.logical_and if isinstance(node.op, ast.And) else np.logical_or
            out = vals[0]
            for v in vals[1:]:
                out = f(out, v)
            return out.astype(float)
        if isinstance(node, ast.IfExp):
            return np.where(np.asarray(ev(node.test), bool), ev(node.body), ev(node.orelse))
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in FUNCTIONS:
                name = getattr(node.func, "id", "?")
                raise FormulaError(f"Unknown function '{name}'. Allowed: {', '.join(sorted(FUNCTIONS))}")
            if node.keywords:
                raise FormulaError("Keyword arguments are not supported")
            args = [ev(a) for a in node.args]
            with np.errstate(all="ignore"):
                return FUNCTIONS[node.func.id](*args)
        raise FormulaError(f"Expression element {type(node).__name__} is not allowed")

    shape = None
    for v in data.values():
        shape = np.shape(v)
        break
    out = ev(tree)
    out = np.asarray(out, dtype=float)
    if shape is not None and out.shape != shape:
        out = np.broadcast_to(out, shape).copy()
    out[~np.isfinite(out)] = np.nan
    return out


def safe_column_name(expr: str, existing=()) -> str:
    """Column / layer name from an expression: 'U/Th' -> 'U_Th', '(Th+U)/K' -> 'Th_plus_U_K'."""
    s = expr.strip()
    for a, b in (("**2", "2"), ("**", "pow"), ("+", "_plus_"), ("-", "_minus_"), ("*", "x"), ("/", "_"),
                 ("(", ""), (")", ""), (" ", ""), (",", "_"), ("`", "")):
        s = s.replace(a, b)
    s = re.sub(r"[^A-Za-z0-9_]+", "", s)
    s = re.sub(r"_+", "_", s).strip("_") or "calc"
    if s[0].isdigit():
        s = "c_" + s
    s = s[:30]
    name, i = s, 2
    while name in existing:
        name = f"{s}_{i}"
        i += 1
    return name
