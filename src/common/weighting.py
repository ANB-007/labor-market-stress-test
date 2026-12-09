"""
weighting.py

Canonical employment-weighted statistics: quantile, winsorize, z-score,
percentile rank, correlation. Weights are employment counts. Inputs are
array-likes; outputs are numpy arrays or floats, with no index attached.

One percentile-rank convention project-wide: the midpoint rank in
percentile_rank. Nothing else ranks.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Stable sort: pins the summation order of the weight cumsum in weighted_quantile
# so tied inputs stay bit-reproducible. The drift it prevents is ~1 ULP.
_SORT_KIND = "mergesort"

# Winsorization bounds as employment-weighted quantiles (1st / 99th percentile).
WINSORIZE_P_LOW = 0.01
WINSORIZE_P_HIGH = 0.99


def weighted_quantile(values, weights, q: float) -> float:
    """The q-th employment-weighted quantile (linear interp on the weight CDF)."""
    values = np.asarray(values, float)
    weights = np.asarray(weights, float)
    order = np.argsort(values, kind=_SORT_KIND)
    cumulative = np.cumsum(weights[order])
    return float(np.interp(q, cumulative / cumulative[-1], values[order]))


def winsorize(
    values,
    weights,
    p_low: float = WINSORIZE_P_LOW,
    p_high: float = WINSORIZE_P_HIGH,
) -> np.ndarray:
    """Clip values to the employment-weighted [p_low, p_high] quantiles (1/99 by default)."""
    values = np.asarray(values, float)
    lower = weighted_quantile(values, weights, p_low)
    upper = weighted_quantile(values, weights, p_high)
    return np.clip(values, lower, upper)


def zscore(values, weights) -> np.ndarray:
    """Employment-weighted z-score."""
    values = np.asarray(values, float)
    weights = np.asarray(weights, float)
    mean = np.average(values, weights=weights)
    std = np.sqrt(np.average((values - mean) ** 2, weights=weights))
    return (values - mean) / std


def percentile_rank(values, weights) -> np.ndarray:
    """Weighted percentile rank: (weight below the tie group + half that group's
    own weight) / total. The single ranking convention for the whole project.

    Ships as adaptive_capacity in the vulnerability index, and as cell_pressure_rank and
    incidence_pctile in the stress tables and their delivery rollups.
    Row-order invariant.

    Midpoint is the textbook percentile rank - (cf_below + half the tie group) / N -
    and the one scipy.stats.percentileofscore reaches for by default. It is also
    unbiased: its weighted mean is exactly 0.5. The alternative once used by the
    vulnerability index credited a value none of its own weight, which biases every
    rank low by half that row's weight share; the bias grows as 1/(2n), so it hurt
    most at the coarse margins where n is smallest. Retired 2026-07-22.
    """
    # Coerce first: a pandas caller whose values and weights carry different
    # indexes would otherwise align to all-NaN inside the groupby.
    values = np.asarray(values, float)
    weights = np.asarray(weights, float)
    wbv = pd.Series(weights).groupby(pd.Series(values)).sum()
    mid = (wbv.cumsum() - wbv / 2.0) / wbv.sum()
    return pd.Series(values).map(mid).to_numpy(dtype=float)


def weighted_corr(x, y, weights) -> float:
    """Employment-weighted Pearson correlation between two aligned array-likes.

    Raises on NaN/infinite inputs, non-positive weights, or zero weighted
    variance - degenerate cases a validation run should surface loudly rather
    than quietly average over or drop.
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    w = np.asarray(weights, float)
    if not (np.isfinite(x).all() and np.isfinite(y).all() and np.isfinite(w).all()):
        raise ValueError("NaN or infinite value in correlation input.")
    if not (w > 0).all():
        raise ValueError(f"Non-positive employment weights:\n{w[w <= 0]}")
    mean_x, mean_y = np.average(x, weights=w), np.average(y, weights=w)
    dev_x, dev_y = x - mean_x, y - mean_y
    cov = np.average(dev_x * dev_y, weights=w)
    var_x = np.average(dev_x**2, weights=w)
    var_y = np.average(dev_y**2, weights=w)
    if var_x <= 0 or var_y <= 0:
        raise ValueError("Zero weighted variance in correlation input.")
    return float(cov / np.sqrt(var_x * var_y))
