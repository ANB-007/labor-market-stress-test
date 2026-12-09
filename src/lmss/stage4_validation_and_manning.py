"""Stage 4: Out-of-sample held-out 2025 Lightcast CZ-level recovery validation,
full external benchmark vs Manning-Aguirre, and Appendix B.4 single-dimension
misallocation and MSIPP-collapse diagnostics.

Key methodological discipline:
  - Out-of-sample recovery validation uses ONLY pre-shock baseline DMP difficulty
    q0_6m_assess built on strictly 2010-2022 Lightcast transitions and ONE scalar
    national matching efficiency mu (zero occupation-specific fitted clocks, zero
    2023-2025 transition leakage, zero Lightcast gap-inflow scaling).
  - Proportional local-employment allocation for multi-target Lightcast SOC codes
    (25-1099 -> 37 25-1xxx postsecondary teaching SOCs) with exact v2 numerators
    and zero rate clipping.
  - Cameron-Gelbach-Miller (2011) two-way (CZ, SOC) and (CZ, MSIPP) cluster-robust
    WLS inference with Student-t p-values and exact absorbed-FE DOF adjustment.
  - 500-draw two-way (CZ, MSIPP) pigeonhole cluster bootstrap for Lightcast
    fixed-budget hardship capture against Manning-Aguirre (and (CZ, SOC) against
    the national-average LMSS comparator).
  - Exact employment-weighted mid-ranks for Spearman correlations against
    Manning-Aguirre across the dynamic CZ x SOC grid.

Inputs:
  - outputs/lmss/stage1/stage1_arrays.npz
  - outputs/lmss/stage3/stage3_cell_outputs.npz
  - outputs/lmss/stage3/stage3_receipt.json
  - outputs/foundation/crosswalks/county_geo_crosswalk.csv
  - outputs/foundation/crosswalks/cz_definitions.csv
  - outputs/foundation/crosswalks/occupation_bridge.csv
  - outputs/foundation/crosswalks/lightcast_city_to_cz_crosswalk.csv
  - outputs/foundation/crosswalks/licensed_soc_bridge.csv
  - raw_data/manning_aguirre/adaptive_capacity_results.csv
  - raw_data/lightcast/releases/economy_wide_city_flows_20261202_v2/city_monthly_endings.parquet

Outputs:
  - outputs/lmss/stage4/lightcast_2025_cz_validation_regressions.csv
  - outputs/lmss/stage4/lightcast_2025_cz_budget_capture.csv
  - outputs/lmss/stage4/manning_full_instrument_comparison.csv
  - outputs/lmss/stage4/manning_top_divergent_czs.csv
  - outputs/lmss/stage4/manning_reallocation_grid.csv
  - outputs/lmss/stage4/appendix_b4_diagnostics.csv
  - outputs/lmss/stage4/stage4_receipt.json
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any
import numpy as np
import pandas as pd
from scipy import stats
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common.lightcast_geo import (
    CITY_TO_CZ_CROSSWALK_PATH,
    FIPS_TO_ABBR,
    STATE_NAME_TO_ABBR,
    VALID_US_STATE_ABBRS,
    load_city_to_cz_lookup,
    load_single_cz_states,
    map_state_city_to_cz,
)

from src.lmss.paths import (
    OUT_ROOT,
    resolve_crosswalk,
    resolve_lightcast_parquet,
    resolve_raw,
)

S1_DIR = OUT_ROOT / "stage1"
S3_DIR = OUT_ROOT / "stage3"
OUT_DIR = OUT_ROOT / "stage4"


def _default_lightcast_endings_path() -> Path:
    return resolve_lightcast_parquet("economy_wide_city_flows_20261202_v2/city_monthly_endings.parquet")


def _default_bridge_path() -> Path:
    return resolve_crosswalk("licensed_soc_bridge.csv")


LIGHTCAST_ENDINGS_V2_PATH = (
    ROOT
    / "raw_data"
    / "lightcast"
    / "releases"
    / "economy_wide_city_flows_20261202_v2"
    / "city_monthly_endings.parquet"
)
LICENSED_SOC_BRIDGE_PATH = resolve_crosswalk("licensed_soc_bridge.csv")
MATURE_OBSERVATION_BANDS: frozenset[str] = frozenset(
    {
        "job_updated_6_to_11_months_after_end",
        "job_updated_12plus_months_after_end",
    }
)


def proportional_tie_top_weights(scores: np.ndarray, weights: np.ndarray, budget_frac: float) -> np.ndarray:
    """Return exact fractional selection weight in [0, 1] per row for top budget_frac
    of total weight, breaking score ties strictly proportionally."""
    n = len(scores)
    sel = np.zeros(n, dtype=np.float64)
    tot_w = float(weights.sum())
    target = budget_frac * tot_w
    if target <= 0.0 or tot_w <= 0.0:
        return sel
    order = np.argsort(-scores, kind="mergesort")
    s_ord = scores[order]
    w_ord = weights[order]
    cum = 0.0
    i = 0
    while i < n and cum < target - 1e-12:
        j = i + 1
        while j < n and s_ord[j] == s_ord[i]:
            j += 1
        grp_w = float(w_ord[i:j].sum())
        rem = target - cum
        if grp_w <= rem + 1e-12:
            sel[order[i:j]] = 1.0
            cum += grp_w
        else:
            frac = rem / grp_w
            sel[order[i:j]] = frac
            cum += rem
            break
        i = j
    return sel


def budget_capture_rate(scores: np.ndarray, weights: np.ndarray, y: np.ndarray, budget_frac: float) -> float:
    """Outcome rate (hardship per selected worker) captured under top budget_frac of weights."""
    sel = proportional_tie_top_weights(scores, weights, budget_frac)
    sw = sel * weights
    return float(np.sum(sw * y) / max(float(sw.sum()), 1e-12))


def fast_budget_capture_from_cum(
    s_ord: np.ndarray, cw: np.ndarray, cwy: np.ndarray, budget_frac: float
) -> float:
    """Exact proportional-tie budget capture rate from pre-sorted descending scores
    and cumulative weight / weighted-outcome prefix sums."""
    tot_w = float(cw[-1]) if len(cw) > 0 else 0.0
    target = budget_frac * tot_w
    if target <= 0.0 or tot_w <= 0.0:
        return 0.0
    cut = int(np.searchsorted(cw, target, side="left"))
    if cut >= len(s_ord):
        return float(cwy[-1] / tot_w)
    s_cut = s_ord[cut]
    lo = int(np.searchsorted(-s_ord, -s_cut, side="left"))
    hi = int(np.searchsorted(-s_ord, -s_cut, side="right"))
    above_w = float(cw[lo - 1]) if lo > 0 else 0.0
    above_wy = float(cwy[lo - 1]) if lo > 0 else 0.0
    tie_w = float(cw[hi - 1] - above_w)
    tie_wy = float(cwy[hi - 1] - above_wy)
    rem = max(target - above_w, 0.0)
    frac = min(rem / max(tie_w, 1e-12), 1.0)
    return float((above_wy + frac * tie_wy) / target)


def fast_budget_capture_presorted(
    s_ord: np.ndarray, w_ord: np.ndarray, y_ord: np.ndarray, budget_frac: float
) -> float:
    """Exact proportional-tie budget capture rate on pre-sorted descending arrays."""
    if len(s_ord) == 0:
        return 0.0
    cw = np.cumsum(w_ord)
    cwy = np.cumsum(w_ord * y_ord)
    return fast_budget_capture_from_cum(s_ord, cw, cwy, budget_frac)


def budget_overlap(s1: np.ndarray, s2: np.ndarray, weights: np.ndarray, budget_frac: float) -> float:
    """Portfolio mass overlap in [0, 1] between two rankings at fixed budget_frac."""
    sel1 = proportional_tie_top_weights(s1, weights, budget_frac)
    sel2 = proportional_tie_top_weights(s2, weights, budget_frac)
    target = budget_frac * float(weights.sum())
    return float(np.sum(np.minimum(sel1, sel2) * weights) / max(target, 1e-12))


def twoway_cluster_bootstrap_capture(
    score_a: np.ndarray,
    score_b: np.ndarray,
    w: np.ndarray,
    y: np.ndarray,
    cl_cz: np.ndarray,
    cl_soc: np.ndarray,
    budgets: list[float] | tuple[float, ...],
    n_boot: int = 500,
    seed: int = 20261124,
) -> dict[float, dict[str, float]]:
    """Fast pigeonhole two-way (CZ, SOC) cluster bootstrap plus paired CZ-only
    bootstrap for fixed-budget capture difference (score_a - score_b)."""
    uniq_cz, inv_cz = np.unique(cl_cz, return_inverse=True)
    uniq_soc, inv_soc = np.unique(cl_soc, return_inverse=True)
    n_cz_u = len(uniq_cz)
    n_soc_u = len(uniq_soc)
    df_tw = max(min(n_cz_u, n_soc_u) - 1, 1)

    ord_a = np.argsort(-score_a, kind="mergesort")
    ord_b = np.argsort(-score_b, kind="mergesort")

    sa, wa, ya = score_a[ord_a], w[ord_a], y[ord_a]
    cza, soca = inv_cz[ord_a], inv_soc[ord_a]
    sb, wb, yb = score_b[ord_b], w[ord_b], y[ord_b]
    czb, socb = inv_cz[ord_b], inv_soc[ord_b]

    cw_a0 = np.cumsum(wa)
    cwy_a0 = np.cumsum(wa * ya)
    cw_b0 = np.cumsum(wb)
    cwy_b0 = np.cumsum(wb * yb)

    budgets_list = [float(bf) for bf in budgets]
    n_b = len(budgets_list)
    pt_a = np.array([fast_budget_capture_from_cum(sa, cw_a0, cwy_a0, bf) for bf in budgets_list], dtype=np.float64)
    pt_b = np.array([fast_budget_capture_from_cum(sb, cw_b0, cwy_b0, bf) for bf in budgets_list], dtype=np.float64)
    pt_diff = pt_a - pt_b

    boot_tw = np.empty((n_boot, n_b), dtype=np.float64)
    boot_cz = np.empty((n_boot, n_b), dtype=np.float64)
    rng = np.random.default_rng(seed)

    for b_i in range(n_boot):
        cz_mult = np.bincount(rng.integers(0, n_cz_u, size=n_cz_u), minlength=n_cz_u).astype(np.float64)
        soc_mult = np.bincount(rng.integers(0, n_soc_u, size=n_soc_u), minlength=n_soc_u).astype(np.float64)

        w_cz_a = wa * cz_mult[cza]
        w_cz_b = wb * cz_mult[czb]
        w_tw_a = w_cz_a * soc_mult[soca]
        w_tw_b = w_cz_b * soc_mult[socb]

        cw_tw_a = np.cumsum(w_tw_a)
        cwy_tw_a = np.cumsum(w_tw_a * ya)
        cw_tw_b = np.cumsum(w_tw_b)
        cwy_tw_b = np.cumsum(w_tw_b * yb)

        cw_cz_a = np.cumsum(w_cz_a)
        cwy_cz_a = np.cumsum(w_cz_a * ya)
        cw_cz_b = np.cumsum(w_cz_b)
        cwy_cz_b = np.cumsum(w_cz_b * yb)

        for j, bf in enumerate(budgets_list):
            boot_tw[b_i, j] = fast_budget_capture_from_cum(sa, cw_tw_a, cwy_tw_a, bf) - fast_budget_capture_from_cum(
                sb, cw_tw_b, cwy_tw_b, bf
            )
            boot_cz[b_i, j] = fast_budget_capture_from_cum(sa, cw_cz_a, cwy_cz_a, bf) - fast_budget_capture_from_cum(
                sb, cw_cz_b, cwy_cz_b, bf
            )

    out: dict[float, dict[str, float]] = {}
    for j, bf in enumerate(budgets_list):
        se_tw = float(np.std(boot_tw[:, j], ddof=1))
        se_cz = float(np.std(boot_cz[:, j], ddof=1))
        p_tw = float(2.0 * stats.t.sf(abs(pt_diff[j]) / max(se_tw, 1e-18), df=df_tw))
        out[bf] = {
            "rate_a": float(pt_a[j]),
            "rate_b": float(pt_b[j]),
            "diff": float(pt_diff[j]),
            "se_twoway_boot": se_tw,
            "ci_lo_twoway": float(np.quantile(boot_tw[:, j], 0.025)),
            "ci_hi_twoway": float(np.quantile(boot_tw[:, j], 0.975)),
            "p_twoway_boot": p_tw,
            "se_cz_boot": se_cz,
            "ci_lo_cz_boot": float(np.quantile(boot_cz[:, j], 0.025)),
            "ci_hi_cz_boot": float(np.quantile(boot_cz[:, j], 0.975)),
            "n_cz": float(n_cz_u),
            "n_soc": float(n_soc_u),
            "df_twoway": float(df_tw),
        }
    return out


def _cluster_meat(wx_e: np.ndarray, clusters: np.ndarray) -> tuple[np.ndarray, int]:
    """Compute clustered score outer-product meat matrix sum_g s_g s_g' and cluster count G."""
    uniq_c, inv_c = np.unique(clusters, return_inverse=True)
    G = len(uniq_c)
    k = wx_e.shape[1]
    if G == len(inv_c):
        return wx_e.T @ wx_e, G
    scores = np.zeros((G, k), dtype=np.float64)
    np.add.at(scores, inv_c, wx_e)
    return scores.T @ scores, G


def wls_cluster_se(
    y: np.ndarray,
    X: np.ndarray,
    w: np.ndarray,
    clusters: np.ndarray,
    absorbed_fe: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """WLS beta, one-way CR1 cluster-robust SE with absorbed-FE DOF adjustment,
    and two-sided Student-t (df = G - 1) p-values."""
    sw = np.sqrt(w)
    Xw = X * sw[:, None]
    yw = y * sw
    XtX = Xw.T @ Xw
    XtX_inv = np.linalg.pinv(XtX)
    beta = XtX_inv @ (Xw.T @ yw)
    resid = y - X @ beta

    wx_e = (w * resid)[:, None] * X
    meat, G = _cluster_meat(wx_e, clusters)
    n = len(y)
    k = X.shape[1]
    dof_scale = (G / max(G - 1, 1)) * ((n - 1) / max(n - k - absorbed_fe, 1))
    V = dof_scale * (XtX_inv @ meat @ XtX_inv)
    se = np.sqrt(np.maximum(np.diag(V), 1e-18))
    df = max(G - 1, 1)
    pval = 2.0 * stats.t.sf(np.abs(beta / se), df=df)
    return beta, se, pval


def wls_twoway_cluster_se(
    X: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    g1: np.ndarray,
    g2: np.ndarray,
    absorbed_fe: int = 0,
) -> dict[str, Any]:
    """Cameron-Gelbach-Miller (2011) two-way cluster-robust WLS variance:
      V_tw = V_g1 + V_g2 - V_g12
    with CR1 finite-sample DOF scaling (G/(G-1))*((n-1)/(n-k-absorbed_fe)),
    per-parameter conservative PSD safeguard max(V_tw, V_g1, V_g2), and
    two-sided Student-t p-values with df = min(G1, G2) - 1."""
    assert X.ndim == 2 and y.ndim == 1 and X.shape[0] == y.shape[0], (
        f"Expected 2D X and 1D y of equal length; got X={X.shape}, y={y.shape}"
    )
    sw = np.sqrt(w)
    Xw = X * sw[:, None]
    yw = y * sw
    XtX = Xw.T @ Xw
    XtX_inv = np.linalg.pinv(XtX)
    beta = XtX_inv @ (Xw.T @ yw)
    resid = y - X @ beta

    wx_e = (w * resid)[:, None] * X
    n, k = X.shape
    denom_dof = max(n - k - absorbed_fe, 1)

    uniq1, inv1 = np.unique(g1, return_inverse=True)
    uniq2, inv2 = np.unique(g2, return_inverse=True)
    G1 = len(uniq1)
    G2 = len(uniq2)

    s1 = np.zeros((G1, k), dtype=np.float64)
    np.add.at(s1, inv1, wx_e)
    meat1 = s1.T @ s1

    s2 = np.zeros((G2, k), dtype=np.float64)
    np.add.at(s2, inv2, wx_e)
    meat2 = s2.T @ s2

    g12 = inv1.astype(np.int64) * np.int64(G2) + inv2.astype(np.int64)
    meat12, G12 = _cluster_meat(wx_e, g12)

    dof1 = (G1 / max(G1 - 1, 1)) * ((n - 1) / denom_dof)
    dof2 = (G2 / max(G2 - 1, 1)) * ((n - 1) / denom_dof)
    dof12 = (G12 / max(G12 - 1, 1)) * ((n - 1) / denom_dof)

    V1 = dof1 * (XtX_inv @ meat1 @ XtX_inv)
    V2 = dof2 * (XtX_inv @ meat2 @ XtX_inv)
    V12 = dof12 * (XtX_inv @ meat12 @ XtX_inv)
    V_tw = V1 + V2 - V12

    d1 = np.diag(V1)
    d2 = np.diag(V2)
    dtw = np.diag(V_tw)

    se_g1 = np.sqrt(np.maximum(d1, 1e-18))
    se_g2 = np.sqrt(np.maximum(d2, 1e-18))
    se_twoway = np.sqrt(np.maximum(np.maximum(dtw, d1), np.maximum(d2, 1e-18)))

    df_twoway = max(min(G1, G2) - 1, 1)
    p_twoway = 2.0 * stats.t.sf(np.abs(beta / se_twoway), df=df_twoway)
    p_g1 = 2.0 * stats.t.sf(np.abs(beta / se_g1), df=max(G1 - 1, 1))
    p_g2 = 2.0 * stats.t.sf(np.abs(beta / se_g2), df=max(G2 - 1, 1))

    return {
        "beta": beta,
        "se_twoway": se_twoway,
        "p_twoway": p_twoway,
        "se_g1": se_g1,
        "p_g1": p_g1,
        "se_g2": se_g2,
        "p_g2": p_g2,
        "n_g1": int(G1),
        "n_g2": int(G2),
        "n_g12": int(G12),
        "df_twoway": int(df_twoway),
    }


def weighted_zscore(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    m = float(np.average(x, weights=w))
    v = float(np.average((x - m) ** 2, weights=w))
    return (x - m) / max(np.sqrt(v), 1e-12)


def weighted_midranks(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Compute exact weight-adjusted mid-ranks: for each tie group sorted ascending
    by x, assign cum_w_before + 0.5 * tie_w."""
    n = len(x)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    ws = w[order].astype(np.float64)

    is_new = np.empty(n, dtype=bool)
    is_new[0] = True
    is_new[1:] = xs[1:] != xs[:-1]

    starts = np.flatnonzero(is_new)
    ends = np.append(starts[1:], n)
    cw = np.cumsum(ws)
    cum_before = np.where(starts > 0, cw[starts - 1], 0.0)
    tie_w = cw[ends - 1] - cum_before
    group_mid = cum_before + 0.5 * tie_w

    group_id = np.cumsum(is_new) - 1
    ranks_sorted = group_mid[group_id]
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = ranks_sorted
    return ranks


def weighted_spearman(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    """Exact weighted Spearman correlation using weighted mid-ranks."""
    r1 = weighted_midranks(x, w)
    r2 = weighted_midranks(y, w)
    r1z = weighted_zscore(r1, w)
    r2z = weighted_zscore(r2, w)
    return float(np.average(r1z * r2z, weights=w))


def build_cz_to_state_weights(cz_ids: list[str]) -> tuple[np.ndarray, list[str]]:
    """Build exact fractional CZ-to-state allocation matrix W of shape (n_cz, 51)
    using county_emp shares from county_geo_crosswalk.csv across all 50 states + DC.

    Returns (W, state_list) where W[c, s] = sum_{k in c intersect s} emp_k / sum_{k in c} emp_k.
    Asserts all 51 US jurisdictions receive positive weight and every CZ row sums to 1.0."""
    cg = pd.read_csv(
        ROOT / "outputs/foundation/crosswalks/county_geo_crosswalk.csv",
        dtype={"county_fips": str, "cz_id": str, "state_abbr": str},
    )
    cz_set = set(cz_ids)
    cg = cg[cg["cz_id"].isin(cz_set) & cg["state_abbr"].isin(VALID_US_STATE_ABBRS)].copy()
    cg["county_emp"] = pd.to_numeric(cg["county_emp"], errors="coerce").fillna(0.0)

    state_list = sorted(VALID_US_STATE_ABBRS)
    cz_to_idx = {c: i for i, c in enumerate(cz_ids)}
    st_to_idx = {s: j for j, s in enumerate(state_list)}

    grp = cg.groupby(["cz_id", "state_abbr"], as_index=False)["county_emp"].sum()
    W = np.zeros((len(cz_ids), len(state_list)), dtype=np.float64)
    for r in grp.itertuples(index=False):
        W[cz_to_idx[str(r.cz_id)], st_to_idx[str(r.state_abbr)]] += float(r.county_emp)

    row_sums = W.sum(axis=1, keepdims=True)
    assert np.all(row_sums > 0.0), f"Zero county_emp for {(row_sums <= 0.0).sum()} CZs"
    W = W / row_sums

    assert len(state_list) == 51, f"Expected 51 US jurisdictions, got {len(state_list)}"
    assert np.all(W.sum(axis=0) > 0.0), (
        f"Missing states in CZ-to-state matrix: {[state_list[j] for j in np.where(W.sum(axis=0) <= 0.0)[0]]}"
    )
    assert np.allclose(W.sum(axis=1), 1.0, atol=1e-12), "CZ-to-state shares must sum to 1.0"
    return W, state_list


def load_laus_state_u_rate_2025(s3_dir: Path = S3_DIR) -> dict[str, float]:
    """Load exact 2025 51-state (50 states + DC) LAUS unemployment rate U_laus / LF_laus
    from stage3_receipt.json, falling back directly to laus_county_monthly_2013_2026.csv."""
    rates: dict[str, float] = {}
    rec_path = s3_dir / "stage3_receipt.json"
    if rec_path.exists():
        rec = json.loads(rec_path.read_text())
        raw_map = rec.get("laus_meta", {}).get("laus_state_u_rate_2025", {})
        for k, v in raw_map.items():
            k_str = str(k).strip()
            if k_str.isdigit():
                abbr = FIPS_TO_ABBR.get(int(k_str))
            else:
                abbr = k_str.upper()
            if abbr in VALID_US_STATE_ABBRS and np.isfinite(float(v)) and float(v) > 0.0:
                rates[abbr] = float(v)

    if len(rates) < 51:
        laus = pd.read_csv(
            resolve_raw("laus/laus_county_monthly_2013_2026.csv"),
            usecols=["year", "period", "value", "area_code", "measure_code"],
        )
        l25 = laus[(laus["year"] == 2025) & (laus["measure_code"].isin([4, 6])) & (laus["period"] != "M13")].copy()
        l25["val"] = pd.to_numeric(l25["value"], errors="coerce")
        l25 = l25.dropna(subset=["val"])
        l25["state_fips"] = pd.to_numeric(l25["area_code"].astype(str).str.slice(2, 4), errors="coerce")
        l25["state_abbr"] = l25["state_fips"].map(FIPS_TO_ABBR)
        l25 = l25[l25["state_abbr"].isin(VALID_US_STATE_ABBRS)]
        st_m = l25.groupby(["state_abbr", "measure_code", "period"], as_index=False)["val"].sum()
        st_avg = st_m.groupby(["state_abbr", "measure_code"])["val"].mean().unstack()
        for st in sorted(st_avg.index.tolist()):
            if pd.notna(st_avg.loc[st, 4]) and pd.notna(st_avg.loc[st, 6]) and st_avg.loc[st, 6] > 0:
                rates[str(st)] = float(st_avg.loc[st, 4] / st_avg.loc[st, 6])

    missing = sorted(VALID_US_STATE_ABBRS - set(rates.keys()))
    assert not missing, f"Missing 2025 LAUS state unemployment rates for: {missing}"
    return rates


def _load_city_lookup_filtered(strict_unique_only: bool = False) -> dict[str, str]:
    """Load canonical city-to-CZ lookup; when strict_unique_only=True, restrict strictly
    to 100%-unique Census CZs (candidate_cz_count == 1), excluding >=95% pop-dominant ties."""
    if not strict_unique_only:
        return load_city_to_cz_lookup()
    lu = pd.read_csv(CITY_TO_CZ_CROSSWALK_PATH, dtype=str, keep_default_na=False)
    resolved = lu[(lu["cz_id"] != "") & (lu["candidate_cz_count"] == "1")].copy()
    keys = resolved["state"].str.upper().str.strip() + "|" + resolved["city_key"].str.strip()
    return dict(zip(keys, resolved["cz_id"].str.strip()))


def _build_soc_bridge_allocators(
    soc_codes: list[str], E: np.ndarray, bridge_path: Path = LICENSED_SOC_BRIDGE_PATH
) -> tuple[dict[str, int], dict[str, tuple[np.ndarray, np.ndarray]]]:
    """Prepare 1:1 source_soc -> soc_idx lookup and CZ-specific local-E proportional
    allocators for multi-target source_soc codes (e.g., 25-1099 -> 37 25-1xxx SOCs)."""
    soc_to_idx = {s: i for i, s in enumerate(soc_codes)}
    br = pd.read_csv(bridge_path)
    br = br[br["soc_code"].isin(soc_to_idx)][["source_soc", "soc_code", "weight"]].copy()
    br["source_soc"] = br["source_soc"].astype(str)
    br["soc_code"] = br["soc_code"].astype(str)
    br["weight"] = pd.to_numeric(br["weight"], errors="coerce").fillna(0.0)

    n_cz = E.shape[0]
    counts = br.groupby("source_soc").size()
    single_srcs = set(counts[counts == 1].index.tolist())
    multi_srcs = sorted(counts[counts > 1].index.tolist())

    br_single = br[br["source_soc"].isin(single_srcs)]
    single_map = {str(r.source_soc): soc_to_idx[str(r.soc_code)] for r in br_single.itertuples(index=False)}

    multi_alloc: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for src in multi_srcs:
        sub = br[br["source_soc"] == src]
        t_idx = np.array([soc_to_idx[str(s)] for s in sub["soc_code"].tolist()], dtype=np.int32)
        nat_w = sub["weight"].values.astype(np.float64)
        nat_sum = float(nat_w.sum())
        nat_w = nat_w / nat_sum if nat_sum > 0.0 else np.full(len(t_idx), 1.0 / len(t_idx), dtype=np.float64)

        E_sub = np.maximum(E[:, t_idx], 0.0)
        e_row_sum = E_sub.sum(axis=1, keepdims=True)
        W_cz = np.where(
            e_row_sum > 0.0,
            np.divide(E_sub, e_row_sum, out=np.zeros_like(E_sub), where=e_row_sum > 0.0),
            nat_w[None, :],
        )
        assert np.allclose(W_cz.sum(axis=1), 1.0, atol=1e-12), f"Multi-target weights for {src} do not sum to 1"
        multi_alloc[src] = (t_idx, W_cz)

    return single_map, multi_alloc


def aggregate_lightcast_endings_multi(
    cz_ids: list[str],
    soc_codes: list[str],
    E: np.ndarray,
    slice_specs: dict[str, tuple[Any, ...]],
    value_cols: list[str] | tuple[str, ...],
    strict_unique_only: bool = False,
    parquet_path: Path | None = None,
    first_end_in_year_only: bool = True,
) -> dict[str, dict[str, np.ndarray]]:
    """Single-pass aggregation of Lightcast city_monthly_endings.parquet onto the
    (n_cz, n_soc) grid for one or more (ym_min, ym_max, observation_bands[, strict_unique]) slices.

    Maps (origin_state_raw, origin_city_raw) via src.common.lightcast_geo.map_state_city_to_cz
    and allocates multi-target source_soc codes (25-1099 -> 37 25-1xxx SOCs) proportionally
    to local CZ employment E[c, s] (falling back to national bridge weights only when
    sum_{s in targets} E[c, s] == 0)."""
    if parquet_path is None:
        parquet_path = _default_lightcast_endings_path()

    norm_specs: dict[str, tuple[str, str, set[str] | frozenset[str] | None, bool]] = {}
    for sname, spec in slice_specs.items():
        if len(spec) == 3:
            norm_specs[sname] = (spec[0], spec[1], spec[2], bool(strict_unique_only))
        elif len(spec) == 4:
            norm_specs[sname] = (spec[0], spec[1], spec[2], bool(spec[3]))
        else:
            raise ValueError(f"Invalid slice_spec for {sname}: {spec}")

    need_std = any(not sp[3] for sp in norm_specs.values())
    need_strict = any(sp[3] for sp in norm_specs.values())
    city_to_cz_std = _load_city_lookup_filtered(strict_unique_only=False) if need_std else None
    city_to_cz_strict = _load_city_lookup_filtered(strict_unique_only=True) if need_strict else None
    single_cz_states = load_single_cz_states()
    single_map, multi_alloc = _build_soc_bridge_allocators(soc_codes, E, bridge_path=_default_bridge_path())
    cz_to_idx = {c: i for i, c in enumerate(cz_ids)}

    n_cz, n_soc = len(cz_ids), len(soc_codes)
    val_cols = list(value_cols)
    out: dict[str, dict[str, np.ndarray]] = {
        sname: {col: np.zeros((n_cz, n_soc), dtype=np.float64) for col in val_cols}
        for sname in norm_specs
    }

    global_ym_min = min(spec[0] for spec in norm_specs.values())
    global_ym_max = max(spec[1] for spec in norm_specs.values())
    need_obs_band = any(spec[2] is not None for spec in norm_specs.values())

    read_cols = [
        "event_month",
        "origin_soc",
        "origin_state_raw",
        "origin_city_raw",
        "eligibility",
    ]
    if first_end_in_year_only:
        read_cols.append("first_end_in_year")
    if need_obs_band:
        read_cols.append("observation_band")
    read_cols.extend(val_cols)

    pf = pq.ParquetFile(parquet_path)
    for batch in pf.iter_batches(batch_size=1_000_000, columns=read_cols):
        df = batch.to_pandas()
        ym = df["event_month"].astype(str).str[:7]
        keep = (ym >= global_ym_min) & (ym <= global_ym_max) & (df["eligibility"] == "eligible")
        if first_end_in_year_only:
            keep = keep & (df["first_end_in_year"] == True)
        if not np.any(keep):
            continue
        df = df[keep]
        ym_v = ym[keep].values

        c_idx_std = None
        valid_std = None
        if need_std and city_to_cz_std is not None:
            cz_ser = map_state_city_to_cz(
                df["origin_state_raw"],
                df["origin_city_raw"],
                city_to_cz=city_to_cz_std,
                single_cz_states=single_cz_states,
            )
            c_idx_std = cz_ser.map(cz_to_idx).fillna(-1).astype(np.int32).values
            valid_std = c_idx_std >= 0

        c_idx_strict = None
        valid_strict = None
        if need_strict and city_to_cz_strict is not None:
            cz_ser_s = map_state_city_to_cz(
                df["origin_state_raw"],
                df["origin_city_raw"],
                city_to_cz=city_to_cz_strict,
                single_cz_states=single_cz_states,
            )
            c_idx_strict = cz_ser_s.map(cz_to_idx).fillna(-1).astype(np.int32).values
            valid_strict = c_idx_strict >= 0

        orig_soc = df["origin_soc"].astype(str)
        s_idx = orig_soc.map(single_map).fillna(-1).astype(np.int32).values
        orig_soc_v = orig_soc.values
        obs_v = df["observation_band"].astype(str).values if need_obs_band else None
        col_arrays = {col: df[col].values.astype(np.float64) for col in val_cols}

        for sname, (ym_lo, ym_hi, bands, use_strict) in norm_specs.items():
            c_idx = c_idx_strict if use_strict else c_idx_std
            valid_cz = valid_strict if use_strict else valid_std
            if c_idx is None or valid_cz is None or not np.any(valid_cz):
                continue
            smask = valid_cz & (ym_v >= ym_lo) & (ym_v <= ym_hi)
            if bands is not None and obs_v is not None:
                smask = smask & np.isin(obs_v, list(bands))
            if not np.any(smask):
                continue

            m_single = smask & (s_idx >= 0)
            if np.any(m_single):
                ci = c_idx[m_single]
                si = s_idx[m_single]
                for col in val_cols:
                    np.add.at(out[sname][col], (ci, si), col_arrays[col][m_single])

            for src, (t_idx, W_cz) in multi_alloc.items():
                m_multi = smask & (orig_soc_v == src)
                if not np.any(m_multi):
                    continue
                ci_m = c_idx[m_multi]
                for col in val_cols:
                    cz_tot = np.bincount(ci_m, weights=col_arrays[col][m_multi], minlength=n_cz)
                    out[sname][col][:, t_idx] += cz_tot[:, None] * W_cz

    return out


def aggregate_lightcast_endings_to_grid(
    cz_ids: list[str],
    soc_codes: list[str],
    E: np.ndarray,
    ym_min: str,
    ym_max: str,
    value_cols: list[str] | tuple[str, ...],
    observation_bands: set[str] | frozenset[str] | None = None,
    strict_unique_only: bool = False,
    parquet_path: Path | None = None,
    first_end_in_year_only: bool = True,
) -> dict[str, np.ndarray]:
    """Aggregate Lightcast city_monthly_endings.parquet to the (n_cz, n_soc) grid for
    a single date range and observation-band filter using proportional local-E 25-1099
    allocation."""
    res = aggregate_lightcast_endings_multi(
        cz_ids=cz_ids,
        soc_codes=soc_codes,
        E=E,
        slice_specs={"main": (ym_min, ym_max, observation_bands, strict_unique_only)},
        value_cols=value_cols,
        strict_unique_only=strict_unique_only,
        parquet_path=parquet_path,
        first_end_in_year_only=first_end_in_year_only,
    )
    return res["main"]


def load_manning_on_782_socs(soc_codes: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Map official Manning-Aguirre continuous vulnerability score
    sqrt((1 - AC) * exposure) from their published adaptive_capacity_results.csv
    onto the 782-SOC axis via exact occupation_bridge Modified SIPP mapping."""
    man = pd.read_csv(resolve_raw("manning_aguirre/adaptive_capacity_results.csv"))
    man["msc"] = (
        man["msipp_code"].astype(str).str.replace("MSIPP-", "", regex=False).str.strip().str.zfill(4)
    )
    ac = pd.to_numeric(man["ac_gw-sw-imp-ewp_log-md-nlw_dens_age55_98w_z"], errors="coerce")
    exp = pd.to_numeric(man["share_e1_half_e2_human"], errors="coerce")
    man["vulnerability_score"] = np.sqrt(np.maximum(1.0 - ac, 0.0) * np.maximum(exp, 0.0))
    msc_to_man = man.set_index("msc")["vulnerability_score"].to_dict()

    bridge = pd.read_csv(resolve_crosswalk("occupation_bridge.csv"))
    bridge["msc"] = bridge["modified_sipp_code"].astype(str).str.zfill(4)
    soc_to_msc = bridge.drop_duplicates("oews_soc").set_index("oews_soc")["msc"].to_dict()

    scores = np.full(len(soc_codes), np.nan, dtype=np.float64)
    msc_arr = []
    for i, s in enumerate(soc_codes):
        m = soc_to_msc.get(s)
        msc_arr.append(m if m is not None else "")
        if m in msc_to_man:
            scores[i] = float(msc_to_man[m])
    return scores, np.array(msc_arr, dtype="<U4")


def load_manning_1_minus_ac_on_782_socs(soc_codes: list[str]) -> np.ndarray:
    """Map official Manning-Aguirre non-exposure adaptive-capacity shortfall (1 - AC)
    from their published adaptive_capacity_results.csv onto the 782-SOC axis."""
    man = pd.read_csv(resolve_raw("manning_aguirre/adaptive_capacity_results.csv"))
    man["msc"] = (
        man["msipp_code"].astype(str).str.replace("MSIPP-", "", regex=False).str.strip().str.zfill(4)
    )
    ac = pd.to_numeric(man["ac_gw-sw-imp-ewp_log-md-nlw_dens_age55_98w_z"], errors="coerce")
    man["inv_ac"] = np.maximum(1.0 - ac, 0.0)
    msc_to_inv_ac = man.set_index("msc")["inv_ac"].to_dict()

    bridge = pd.read_csv(resolve_crosswalk("occupation_bridge.csv"))
    bridge["msc"] = bridge["modified_sipp_code"].astype(str).str.zfill(4)
    soc_to_msc = bridge.drop_duplicates("oews_soc").set_index("oews_soc")["msc"].to_dict()

    vals = np.full(len(soc_codes), np.nan, dtype=np.float64)
    for i, s in enumerate(soc_codes):
        m = soc_to_msc.get(s)
        if m in msc_to_inv_ac:
            vals[i] = float(msc_to_inv_ac[m])
    return vals


def load_manning_binary_on_782_socs(soc_codes: list[str]) -> np.ndarray:
    """Map official Manning-Aguirre binary high-vulnerability indicator
    (exposure >= 0.458333 & AC <= 0.255028; 10 MSIPP occupations) onto 782 SOCs."""
    man = pd.read_csv(resolve_raw("manning_aguirre/adaptive_capacity_results.csv"))
    man["msc"] = (
        man["msipp_code"].astype(str).str.replace("MSIPP-", "", regex=False).str.strip().str.zfill(4)
    )
    ac = pd.to_numeric(man["ac_gw-sw-imp-ewp_log-md-nlw_dens_age55_98w_z"], errors="coerce")
    exp = pd.to_numeric(man["share_e1_half_e2_human"], errors="coerce")
    man["hv_flag"] = ((exp >= 0.458333) & (ac <= 0.255028)).astype(np.float64)
    msc_to_hv = man.set_index("msc")["hv_flag"].to_dict()

    bridge = pd.read_csv(resolve_crosswalk("occupation_bridge.csv"))
    bridge["msc"] = bridge["modified_sipp_code"].astype(str).str.zfill(4)
    soc_to_msc = bridge.drop_duplicates("oews_soc").set_index("oews_soc")["msc"].to_dict()

    flags = np.full(len(soc_codes), np.nan, dtype=np.float64)
    for i, s in enumerate(soc_codes):
        m = soc_to_msc.get(s)
        if m in msc_to_hv:
            flags[i] = float(msc_to_hv[m])
    return flags


def compute_appendix_b4_diagnostics(
    E: np.ndarray,
    N_1500k: np.ndarray,
    q_joint_1500k: np.ndarray,
    manning_soc: np.ndarray,
    msc_soc: np.ndarray,
) -> tuple[pd.DataFrame, dict]:
    """Deterministically compute Appendix B.4 checks:
    (1) Single-dimension budget misallocation (occupation-only vs CZ-only averages vs cell q_1)
        under consistent workforce (E) weights on E > 0 and displaced (N) weights on N > 0.
    (2) 352-MSIPP collapse check vs Manning-Aguirre at the 20% budget cutoff."""
    n_cz, n_soc = E.shape
    rows: list[dict[str, Any]] = []

    # 1a. Workforce-weighted (E > 0) with consistent E-weighted occupation and CZ averages
    m_e = E > 0.0
    e_soc = E.sum(axis=0)
    e_cz = E.sum(axis=1)
    q_occ_e = np.divide((E * q_joint_1500k).sum(axis=0), e_soc, out=np.zeros(n_soc), where=e_soc > 0.0)
    q_cz_e = np.divide((E * q_joint_1500k).sum(axis=1), e_cz, out=np.zeros(n_cz), where=e_cz > 0.0)
    q_occ_e_mat = np.broadcast_to(q_occ_e[None, :], (n_cz, n_soc))
    q_cz_e_mat = np.broadcast_to(q_cz_e[:, None], (n_cz, n_soc))

    mis_occ_e = 1.0 - budget_overlap(q_joint_1500k[m_e], q_occ_e_mat[m_e], E[m_e], 0.20)
    mis_cz_e = 1.0 - budget_overlap(q_joint_1500k[m_e], q_cz_e_mat[m_e], E[m_e], 0.20)

    # 1b. Displaced-weighted (N > 0) with consistent N-weighted occupation and CZ averages
    m_n = N_1500k > 0.0
    n_soc_tot = N_1500k.sum(axis=0)
    n_cz_tot = N_1500k.sum(axis=1)
    q_occ_n = np.divide((N_1500k * q_joint_1500k).sum(axis=0), n_soc_tot, out=np.zeros(n_soc), where=n_soc_tot > 0.0)
    q_cz_n = np.divide((N_1500k * q_joint_1500k).sum(axis=1), n_cz_tot, out=np.zeros(n_cz), where=n_cz_tot > 0.0)
    q_occ_n_mat = np.broadcast_to(q_occ_n[None, :], (n_cz, n_soc))
    q_cz_n_mat = np.broadcast_to(q_cz_n[:, None], (n_cz, n_soc))

    mis_occ_n = 1.0 - budget_overlap(q_joint_1500k[m_n], q_occ_n_mat[m_n], N_1500k[m_n], 0.20)
    mis_cz_n = 1.0 - budget_overlap(q_joint_1500k[m_n], q_cz_n_mat[m_n], N_1500k[m_n], 0.20)

    # 2. 352-MSIPP collapse check on matched SOCs
    matched_soc_mask = np.isfinite(manning_soc) & (msc_soc != "")
    uniq_msc = sorted(set(msc_soc[matched_soc_mask].tolist()))
    n_msc = len(uniq_msc)
    msc_to_idx = {m: i for i, m in enumerate(uniq_msc)}

    E_msc = np.zeros((n_cz, n_msc), dtype=np.float64)
    N_msc = np.zeros((n_cz, n_msc), dtype=np.float64)
    Eq_msc = np.zeros((n_cz, n_msc), dtype=np.float64)
    Nq_msc = np.zeros((n_cz, n_msc), dtype=np.float64)
    man_msc = np.zeros(n_msc, dtype=np.float64)

    for j in range(n_soc):
        if not matched_soc_mask[j]:
            continue
        mi = msc_to_idx[str(msc_soc[j])]
        E_msc[:, mi] += E[:, j]
        N_msc[:, mi] += N_1500k[:, j]
        Eq_msc[:, mi] += E[:, j] * q_joint_1500k[:, j]
        Nq_msc[:, mi] += N_1500k[:, j] * q_joint_1500k[:, j]
        man_msc[mi] = float(manning_soc[j])

    q_msc_e = np.divide(Eq_msc, E_msc, out=np.zeros_like(Eq_msc), where=E_msc > 0.0)
    q_msc_n = np.divide(Nq_msc, N_msc, out=np.zeros_like(Nq_msc), where=N_msc > 0.0)
    man_msc_mat = np.broadcast_to(man_msc[None, :], (n_cz, n_msc))

    m_msc_e = E_msc > 0.0
    m_msc_n = N_msc > 0.0
    shift_msc_n = 1.0 - budget_overlap(q_msc_n[m_msc_n], man_msc_mat[m_msc_n], N_msc[m_msc_n], 0.20)
    shift_msc_e = 1.0 - budget_overlap(q_msc_e[m_msc_e], man_msc_mat[m_msc_e], E_msc[m_msc_e], 0.20)

    rows.extend(
        [
            {"diagnostic": "single_dim_misalloc_occ_avg_E_weighted", "n_cells": int(m_e.sum()), "value_pct": 100.0 * mis_occ_e},
            {"diagnostic": "single_dim_misalloc_cz_avg_E_weighted", "n_cells": int(m_e.sum()), "value_pct": 100.0 * mis_cz_e},
            {"diagnostic": "single_dim_misalloc_occ_avg_N_weighted", "n_cells": int(m_n.sum()), "value_pct": 100.0 * mis_occ_n},
            {"diagnostic": "single_dim_misalloc_cz_avg_N_weighted", "n_cells": int(m_n.sum()), "value_pct": 100.0 * mis_cz_n},
            {"diagnostic": "msipp_collapse_shift_20pct_N_weighted", "n_cells": int(m_msc_e.sum()), "value_pct": 100.0 * shift_msc_n},
            {"diagnostic": "msipp_collapse_shift_20pct_E_weighted", "n_cells": int(m_msc_e.sum()), "value_pct": 100.0 * shift_msc_e},
        ]
    )
    summary = {
        "single_dim_misallocation_20pct": {
            "workforce_E_weighted_E_gt_0": {
                "n_cells": int(m_e.sum()),
                "occ_avg_misalloc_pct": 100.0 * mis_occ_e,
                "cz_avg_misalloc_pct": 100.0 * mis_cz_e,
            },
            "displaced_N_weighted_N_gt_0": {
                "n_cells": int(m_n.sum()),
                "occ_avg_misalloc_pct": 100.0 * mis_occ_n,
                "cz_avg_misalloc_pct": 100.0 * mis_cz_n,
            },
        },
        "msipp_collapse_check": {
            "n_msipp_categories": int(n_msc),
            "n_cz_msipp_cells_E_gt_0": int(m_msc_e.sum()),
            "n_cz_msipp_cells_N_gt_0": int(m_msc_n.sum()),
            "shift_20pct_within_displaced_N_weighted_pct": 100.0 * shift_msc_n,
            "shift_20pct_full_workforce_E_weighted_pct": 100.0 * shift_msc_e,
        },
    }
    return pd.DataFrame(rows), summary


def validate_lightcast_2025_cz_recovery(
    cz_ids: list[str],
    soc_codes: list[str],
    E: np.ndarray,
    u_rate_laus_cz: np.ndarray,
    u_soc_cps: np.ndarray,
    q0_assess: np.ndarray,
    a_clean: np.ndarray,
    manning_soc: np.ndarray,
    msc_soc: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Out-of-sample CZ-level geographic validation on strictly held-out 2025
    Lightcast 6-month recovery outcomes (v2 city_monthly_endings.parquet),
    evaluating both all-band and mature-profile samples with two-way (CZ, SOC)
    and (CZ, MSIPP) cluster-robust WLS inference and 500-draw two-way bootstrap."""
    n_cz, n_soc = len(cz_ids), len(soc_codes)
    grids = aggregate_lightcast_endings_multi(
        cz_ids=cz_ids,
        soc_codes=soc_codes,
        E=E,
        slice_specs={
            "all_2025": ("2025-01", "2025-12", None),
            "mature_2025": ("2025-01", "2025-12", MATURE_OBSERVATION_BANDS),
        },
        value_cols=("all_endings", "no_us_return_h6"),
        strict_unique_only=False,
    )

    E_soc = E.sum(axis=0)
    q0_nat_soc = np.divide((E * q0_assess).sum(axis=0), E_soc, out=np.zeros(n_soc), where=E_soc > 0)

    man_mat = np.broadcast_to(manning_soc[None, :], (n_cz, n_soc))
    q0_nat_mat = np.broadcast_to(q0_nat_soc[None, :], (n_cz, n_soc))
    cz_u_mat = np.broadcast_to(u_rate_laus_cz[:, None], (n_cz, n_soc))
    occ_u_mat = np.broadcast_to(u_soc_cps[None, :], (n_cz, n_soc))
    a_mat = np.broadcast_to(a_clean[None, :], (n_cz, n_soc))
    cz_idx_mat = np.broadcast_to(np.arange(n_cz)[:, None], (n_cz, n_soc))
    soc_idx_mat = np.broadcast_to(np.arange(n_soc)[None, :], (n_cz, n_soc))
    msc_mat = np.broadcast_to(msc_soc[None, :], (n_cz, n_soc))

    reg_rows: list[dict] = []
    cap_rows: list[dict] = []
    sample_metas: dict[str, dict] = {}
    budgets = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]

    for s_offset, sample_name in enumerate(["all_2025", "mature_2025"]):
        tot_all = grids[sample_name]["all_endings"]
        nonret_all = grids[sample_name]["no_us_return_h6"]

        mask = (tot_all > 0.0) & np.isfinite(man_mat) & (E > 0.0)
        w = tot_all[mask]
        nr = nonret_all[mask]
        assert np.all(nr >= -1e-12), f"Negative nonreturn count in {sample_name}"
        assert np.all(nr <= w + 1e-9), (
            f"Numerator exceeds denominator in {sample_name}: max diff={float(np.max(nr - w))}"
        )
        y = nr / w

        s_q0 = q0_assess[mask]
        s_man = man_mat[mask]
        s_nat = q0_nat_mat[mask]
        s_czu = cz_u_mat[mask]
        s_occu = occ_u_mat[mask]
        s_a = a_mat[mask]
        cl_cz = cz_idx_mat[mask]
        cl_soc = soc_idx_mat[mask]
        cl_msc = msc_mat[mask]

        n_soc_in_sample = int(len(np.unique(cl_soc)))
        n_cz_in_sample = int(len(np.unique(cl_cz)))
        n_msc_in_sample = int(len(np.unique(cl_msc)))
        fe_dof = max(n_soc_in_sample - 1, 0)

        # Exact occupation-FE demeaning
        df_fe = pd.DataFrame({"soc": cl_soc, "w": w, "y": y, "q0": s_q0, "czu": s_czu})
        for col in ["y", "q0", "czu"]:
            df_fe[f"w_{col}"] = df_fe["w"] * df_fe[col]
        soc_means = df_fe.groupby("soc", as_index=False)[["w", "w_y", "w_q0", "w_czu"]].sum()
        for col in ["y", "q0", "czu"]:
            soc_means[f"m_{col}"] = soc_means[f"w_{col}"] / soc_means["w"]
        df_fe = df_fe.merge(soc_means[["soc", "m_y", "m_q0", "m_czu"]], on="soc", how="left", validate="m:1")
        y_dm = (df_fe["y"] - df_fe["m_y"]).values
        q0_dm = (df_fe["q0"] - df_fe["m_q0"]).values
        czu_dm = (df_fe["czu"] - df_fe["m_czu"]).values

        z_q0 = weighted_zscore(s_q0, w)
        z_man = weighted_zscore(s_man, w)
        z_czu = weighted_zscore(s_czu, w)
        z_occu = weighted_zscore(s_occu, w)
        z_q0_dm = weighted_zscore(q0_dm, w)
        z_czu_dm = weighted_zscore(czu_dm, w)
        base_rate = float(np.average(y, weights=w))

        specs = [
            ("solo_lmss_q0_assess", y, [("lmss_q0_assess", z_q0)], 0),
            ("solo_manning", y, [("manning", z_man)], 0),
            ("solo_cz_unemp_rate", y, [("cz_u_rate", z_czu)], 0),
            ("solo_occ_unemp_rate", y, [("occ_u_rate", z_occu)], 0),
            ("joint_lmss_vs_manning", y, [("lmss_q0_assess", z_q0), ("manning", z_man)], 0),
            ("within_occ_FE_lmss_local_q0", y_dm, [("lmss_q0_within_occ_sd", z_q0_dm)], fe_dof),
            (
                "within_occ_FE_lmss_vs_czu",
                y_dm,
                [("lmss_q0_within_occ_sd", z_q0_dm), ("cz_u_rate_within_occ_sd", z_czu_dm)],
                fe_dof,
            ),
        ]
        for sname, yv, terms, absorbed_fe in specs:
            X = np.column_stack([np.ones(len(yv))] + [t[1] for t in terms])
            tw_soc = wls_twoway_cluster_se(X, yv, w, cl_cz, cl_soc, absorbed_fe=absorbed_fe)
            tw_msc = wls_twoway_cluster_se(X, yv, w, cl_cz, cl_msc, absorbed_fe=absorbed_fe)
            for idx, (tname, _) in enumerate(terms, 1):
                reg_rows.append(
                    {
                        "sample": sample_name,
                        "spec": sname,
                        "predictor": tname,
                        "beta_per_1sd": float(tw_soc["beta"][idx]),
                        "se_twoway_cz_soc": float(tw_soc["se_twoway"][idx]),
                        "p_twoway_cz_soc": float(tw_soc["p_twoway"][idx]),
                        "se_twoway_cz_msipp": float(tw_msc["se_twoway"][idx]),
                        "p_twoway_cz_msipp": float(tw_msc["p_twoway"][idx]),
                        "se_cz_only": float(tw_soc["se_g1"][idx]),
                        "p_cz_only": float(tw_soc["p_g1"][idx]),
                        "se_cz_cluster": float(tw_soc["se_g1"][idx]),
                        "p_value": float(tw_soc["p_twoway"][idx]),
                        "absorbed_fe": int(absorbed_fe),
                        "n_czs": n_cz_in_sample,
                        "n_socs": n_soc_in_sample,
                        "n_msipps": n_msc_in_sample,
                        "df_twoway_cz_soc": int(tw_soc["df_twoway"]),
                        "n_cells": int(len(w)),
                        "total_endings": float(w.sum()),
                        "base_6m_nonreturn_rate": base_rate,
                    }
                )

        # Cluster by (CZ, MSIPP) when comparing against Manning-Aguirre (which varies at MSIPP level)
        boot_am = twoway_cluster_bootstrap_capture(
            s_q0, s_man, w, y, cl_cz, cl_msc, budgets=budgets, n_boot=500, seed=20261124 + s_offset
        )
        boot_an = twoway_cluster_bootstrap_capture(
            s_q0, s_nat, w, y, cl_cz, cl_soc, budgets=budgets, n_boot=500, seed=20261134 + s_offset
        )

        ord_czu = np.argsort(-s_czu, kind="mergesort")
        ord_occu = np.argsort(-s_occu, kind="mergesort")
        ord_a = np.argsort(-s_a, kind="mergesort")
        for bf in budgets:
            r_lmss = boot_am[bf]["rate_a"]
            r_man = boot_am[bf]["rate_b"]
            r_nat = boot_an[bf]["rate_b"]
            r_czu = fast_budget_capture_presorted(s_czu[ord_czu], w[ord_czu], y[ord_czu], bf)
            r_occu = fast_budget_capture_presorted(s_occu[ord_occu], w[ord_occu], y[ord_occu], bf)
            r_a = fast_budget_capture_presorted(s_a[ord_a], w[ord_a], y[ord_a], bf)

            cap_rows.append(
                {
                    "sample": sample_name,
                    "budget_frac": bf,
                    "base_rate": base_rate,
                    "lmss_q0_capture": r_lmss,
                    "manning_capture": r_man,
                    "lmss_nat_avg_capture": r_nat,
                    "cz_u_rate_capture": r_czu,
                    "occ_u_rate_capture": r_occu,
                    "exposure_only_capture": r_a,
                    "lmss_minus_manning_pp": 100.0 * boot_am[bf]["diff"],
                    "se_twoway_boot_am_pp": 100.0 * boot_am[bf]["se_twoway_boot"],
                    "ci_lo_twoway_am_pp": 100.0 * boot_am[bf]["ci_lo_twoway"],
                    "ci_hi_twoway_am_pp": 100.0 * boot_am[bf]["ci_hi_twoway"],
                    "p_twoway_boot_am": boot_am[bf]["p_twoway_boot"],
                    "ci_lo_cz_boot_am_pp": 100.0 * boot_am[bf]["ci_lo_cz_boot"],
                    "ci_hi_cz_boot_am_pp": 100.0 * boot_am[bf]["ci_hi_cz_boot"],
                    "lmss_minus_nat_avg_pp": 100.0 * boot_an[bf]["diff"],
                    "se_twoway_boot_an_pp": 100.0 * boot_an[bf]["se_twoway_boot"],
                    "ci_lo_twoway_an_pp": 100.0 * boot_an[bf]["ci_lo_twoway"],
                    "ci_hi_twoway_an_pp": 100.0 * boot_an[bf]["ci_hi_twoway"],
                    "p_twoway_boot_an": boot_an[bf]["p_twoway_boot"],
                    "ci_lo_cz_boot_an_pp": 100.0 * boot_an[bf]["ci_lo_cz_boot"],
                    "ci_hi_cz_boot_an_pp": 100.0 * boot_an[bf]["ci_hi_cz_boot"],
                }
            )

        sample_metas[sample_name] = {
            "n_matched_cz_soc_cells": int(len(w)),
            "n_unique_czs": n_cz_in_sample,
            "n_unique_socs": n_soc_in_sample,
            "n_unique_msipps": n_msc_in_sample,
            "total_2025_first_endings": float(w.sum()),
            "total_2025_6m_nonreturns": float(nr.sum()),
            "base_6m_nonreturn_rate": base_rate,
        }

    reg_df = pd.DataFrame(reg_rows)
    cap_df = pd.DataFrame(cap_rows)
    meta = {
        **sample_metas["all_2025"],
        "samples": sample_metas,
    }
    return reg_df, cap_df, meta


def benchmark_manning_full_instrument(
    cz_ids: list[str],
    soc_codes: list[str],
    E: np.ndarray,
    N_1500k: np.ndarray,
    q0_6m: np.ndarray,
    q_solo_6m: np.ndarray,
    q_joint_6m: np.ndarray,
    manning_soc: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Full whole-instrument comparison of Revised LMSS (all CZs x matched SOCs)
    against Manning-Aguirre: unweighted & exact employment-weighted mid-rank
    Spearman correlations, nationwide & within-CZ 20% budget overlap/shift,
    and top divergent CZs."""
    n_cz, n_soc = E.shape
    man_mat = np.broadcast_to(manning_soc[None, :], (n_cz, n_soc))
    mask = (E > 0) & np.isfinite(man_mat)

    w_E = E[mask]
    m_v = man_mat[mask]
    q_j = q_joint_6m[mask]
    cong = (q_joint_6m - q_solo_6m)[mask]
    burden = (N_1500k * q_joint_6m)[mask]
    inc_risk = np.divide(N_1500k * q_joint_6m, E, out=np.zeros_like(E), where=E > 0)[mask]

    measures = [
        ("lmss_q_joint_6m", q_j, q_joint_6m),
        ("lmss_pure_congestion_6m", cong, q_joint_6m - q_solo_6m),
        ("lmss_total_burden_6m", burden, N_1500k * q_joint_6m),
        ("lmss_incumbent_risk_6m", inc_risk, np.divide(N_1500k * q_joint_6m, E, out=np.zeros_like(E), where=E > 0)),
    ]
    comp_rows = []
    for mname, vec, mat in measures:
        rho_u = float(stats.spearmanr(vec, m_v).statistic)
        rho_w = weighted_spearman(vec, m_v, w_E)

        ov_nat = budget_overlap(vec, m_v, w_E, 0.20)
        cz_ovs = []
        cz_ws = []
        for c in range(n_cz):
            cm = (E[c] > 0) & np.isfinite(manning_soc)
            if cm.sum() < 2:
                continue
            ov_c = budget_overlap(mat[c, cm], manning_soc[cm], E[c, cm], 0.20)
            cz_ovs.append(ov_c)
            cz_ws.append(float(E[c, cm].sum()))
        ov_within_cz = float(np.average(cz_ovs, weights=cz_ws))
        comp_rows.append(
            {
                "lmss_measure": mname,
                "n_matched_cells": int(mask.sum()),
                "n_matched_socs": int(np.isfinite(manning_soc).sum()),
                "matched_employment": float(w_E.sum()),
                "spearman_unweighted": rho_u,
                "spearman_emp_weighted": rho_w,
                "overlap_20pct_E_nationwide": ov_nat,
                "shift_20pct_E_nationwide": 1.0 - ov_nat,
                "overlap_20pct_E_within_cz": ov_within_cz,
                "shift_20pct_E_within_cz": 1.0 - ov_within_cz,
            }
        )

    cz_defs = pd.read_csv(resolve_crosswalk("cz_definitions.csv")).set_index("cz_id")["cz_name"].to_dict()
    div_rows = []
    for c in range(n_cz):
        cm = (E[c] > 0) & np.isfinite(manning_soc)
        if cm.sum() < 5:
            continue
        ec = E[c, cm]
        div_rows.append(
            {
                "cz_id": cz_ids[c],
                "cz_name": cz_defs.get(cz_ids[c], cz_ids[c]),
                "matched_E": float(ec.sum()),
                "manning_e_mean": float(np.average(manning_soc[cm], weights=ec)),
                "lmss_q_joint_6m_mean": float(np.average(q_joint_6m[c, cm], weights=ec)),
                "lmss_pure_cong_6m_mean": float(np.average((q_joint_6m[c, cm] - q_solo_6m[c, cm]), weights=ec)),
                "overlap_20pct_burden": budget_overlap((N_1500k[c, cm] * q_joint_6m[c, cm]), manning_soc[cm], ec, 0.20),
                "overlap_20pct_q_joint": budget_overlap(q_joint_6m[c, cm], manning_soc[cm], ec, 0.20),
            }
        )
    div_df = pd.DataFrame(div_rows)
    div_df["manning_rank_pct"] = 100.0 * stats.rankdata(div_df["manning_e_mean"]) / len(div_df)
    div_df["lmss_q_rank_pct"] = 100.0 * stats.rankdata(div_df["lmss_q_joint_6m_mean"]) / len(div_df)
    div_df["rank_gap_lmss_minus_manning"] = div_df["lmss_q_rank_pct"] - div_df["manning_rank_pct"]
    return pd.DataFrame(comp_rows), div_df


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    s1 = np.load(S1_DIR / "stage1_arrays.npz", allow_pickle=True)
    s3 = np.load(S3_DIR / "stage3_cell_outputs.npz", allow_pickle=True)

    cz_ids = [str(c) for c in s3["cz_ids"]]
    soc_codes = [str(s) for s in s3["soc_codes"]]
    E = s3["E"].astype(np.float64)
    U = s3["U"].astype(np.float64)
    u_rate_laus_cz = s3["u_rate_laus_cz"].astype(np.float64)
    u_soc_cps = s3["u_soc_cps"].astype(np.float64)
    N_1500k = s3["N_primary_1500k"].astype(np.float64)
    q0_assess = 1.0 - s3["F0_6m_assess"].astype(np.float64)
    q0_deploy = 1.0 - s3["F0_6m_deploy"].astype(np.float64)
    q_solo_1500k = 1.0 - s3["F_solo_6m_1500k"].astype(np.float64)
    q_joint_1500k = 1.0 - s3["F_joint_6m_1500k"].astype(np.float64)
    a_clean = s1["a_api_ee_clean"].astype(np.float64)

    manning_soc, msc_soc = load_manning_on_782_socs(soc_codes)
    manning_1m_ac_soc = load_manning_1_minus_ac_on_782_socs(soc_codes)

    # 1. Jan 2026 CPS DWS outcome validation is retired (standing rule 2026-12-07:
    #    pooled 1-36 month survey-date lookback mismatches LMSS's 6-month recovery horizon).

    # 2. Held-out 2025 Lightcast CZ Recovery Validation
    lc_reg, lc_cap, lc_meta = validate_lightcast_2025_cz_recovery(
        cz_ids,
        soc_codes,
        E,
        u_rate_laus_cz,
        u_soc_cps,
        q0_assess,
        a_clean,
        manning_soc,
        msc_soc,
    )
    lc_reg.to_csv(OUT_DIR / "lightcast_2025_cz_validation_regressions.csv", index=False)
    lc_cap.to_csv(OUT_DIR / "lightcast_2025_cz_budget_capture.csv", index=False)

    # 3. Full Manning External Benchmark (continuous index + apples-to-apples grid + binary flag)
    man_comp, man_div = benchmark_manning_full_instrument(
        cz_ids, soc_codes, E, N_1500k, q0_deploy, q_solo_1500k, q_joint_1500k, manning_soc
    )
    man_comp.to_csv(OUT_DIR / "manning_full_instrument_comparison.csv", index=False)
    man_div.to_csv(OUT_DIR / "manning_top_divergent_czs.csv", index=False)

    # Apples-to-apples multi-cutoff reallocation grid (Top 5%, 10%, 20%, 30%)
    n_cz, n_soc = E.shape
    man_mat = np.broadcast_to(manning_soc[None, :], (n_cz, n_soc))
    man_ac_mat = np.broadcast_to(manning_1m_ac_soc[None, :], (n_cz, n_soc))
    m_full = (E > 0) & np.isfinite(man_mat)
    m_disp = (N_1500k > 0) & np.isfinite(man_mat)
    inc_risk_mat = np.divide(N_1500k * q_joint_1500k, E, out=np.zeros_like(E), where=E > 0)
    caseload_mat = N_1500k * q_joint_1500k

    grid_specs = [
        ("within_displaced_q_vs_manning", m_disp, N_1500k, q_joint_1500k, man_mat),
        ("within_displaced_q_vs_manning_1m_ac", m_disp, N_1500k, q_joint_1500k, man_ac_mat),
        ("full_per_worker_risk_vs_manning", m_full, E, inc_risk_mat, man_mat),
        ("full_caseload_vs_manning", m_full, E, caseload_mat, man_mat),
        ("full_q_vs_manning_1m_ac", m_full, E, q_joint_1500k, man_ac_mat),
        ("full_q_vs_manning", m_full, E, q_joint_1500k, man_mat),
    ]
    realloc_rows = []
    for pname, pmask, wmat, amat, bmat in grid_specs:
        wv = wmat[pmask]
        av = amat[pmask]
        bv = bmat[pmask]
        rho_w = weighted_spearman(av, bv, wv)
        rho_u = float(stats.spearmanr(av, bv).statistic)
        for bf in [0.05, 0.10, 0.20, 0.30]:
            ov_nat = budget_overlap(av, bv, wv, bf)
            cz_ovs = []
            cz_ws = []
            for c in range(n_cz):
                cm = pmask[c]
                if cm.sum() < 2:
                    continue
                cz_ovs.append(budget_overlap(amat[c, cm], bmat[c, cm], wmat[c, cm], bf))
                cz_ws.append(float(wmat[c, cm].sum()))
            ov_cz = float(np.average(cz_ovs, weights=cz_ws)) if cz_ws else np.nan
            pool_w = bf * float(wv.sum())
            realloc_rows.append(
                {
                    "pairing": pname,
                    "budget_frac": bf,
                    "universe_weight": float(wv.sum()),
                    "priority_pool_weight": pool_w,
                    "spearman_unweighted": rho_u,
                    "spearman_weighted": rho_w,
                    "shift_nationwide": 1.0 - ov_nat,
                    "reallocated_weight_nationwide": (1.0 - ov_nat) * pool_w,
                    "shift_within_cz": 1.0 - ov_cz,
                }
            )
    realloc_df = pd.DataFrame(realloc_rows)
    realloc_df.to_csv(OUT_DIR / "manning_reallocation_grid.csv", index=False)

    hv_soc = load_manning_binary_on_782_socs(soc_codes)
    hv_mat = np.broadcast_to(hv_soc[None, :], E.shape)
    m_hv = (E > 0) & np.isfinite(hv_mat)
    ov_hv_q = budget_overlap(q_joint_1500k[m_hv], hv_mat[m_hv], E[m_hv], 0.20)
    ov_hv_b = budget_overlap((N_1500k * q_joint_1500k)[m_hv], hv_mat[m_hv], E[m_hv], 0.20)
    hv_summary = {
        "n_hv_socs_matched": int(np.sum(hv_soc == 1.0)),
        "hv_employment": float(E[:, hv_soc == 1.0].sum()),
        "shift_20pct_q_joint_vs_official_binary_hv": 1.0 - ov_hv_q,
        "shift_20pct_burden_vs_official_binary_hv": 1.0 - ov_hv_b,
    }

    b4_df, b4_summary = compute_appendix_b4_diagnostics(E, N_1500k, q_joint_1500k, manning_soc, msc_soc)
    b4_df.to_csv(OUT_DIR / "appendix_b4_diagnostics.csv", index=False)

    receipt = {
        "grid_shape": {"n_cz": int(len(cz_ids)), "n_soc": int(len(soc_codes))},
        "manning_source": "raw_data/manning_aguirre/adaptive_capacity_results.csv",
        "lightcast_endings_source": str(_default_lightcast_endings_path().relative_to(ROOT)),
        "cps_dws_outcome_validation_retired": True,
        "bootstrap_cluster_vs_manning": "twoway_cz_msipp",
        "lightcast_2025_cz_meta": lc_meta,
        "manning_full_instrument": man_comp.to_dict("records"),
        "manning_reallocation_grid": realloc_rows,
        "manning_official_binary_hv": hv_summary,
        "appendix_b4_diagnostics": b4_summary,
    }
    (OUT_DIR / "stage4_receipt.json").write_text(json.dumps(receipt, indent=2))

    print("\n=== Validation: Held-out 2025 Lightcast CZ Recovery Regressions ===")
    print(
        lc_reg[
            [
                "sample",
                "spec",
                "predictor",
                "beta_per_1sd",
                "se_twoway_cz_soc",
                "p_twoway_cz_soc",
                "se_twoway_cz_msipp",
                "se_cz_only",
            ]
        ].to_string(index=False)
    )
    print("\n=== Validation: Held-out 2025 Lightcast CZ Fixed-Budget Capture ===")
    print(
        lc_cap[
            [
                "sample",
                "budget_frac",
                "lmss_q0_capture",
                "manning_capture",
                "lmss_minus_manning_pp",
                "ci_lo_twoway_am_pp",
                "ci_hi_twoway_am_pp",
                "p_twoway_boot_am",
            ]
        ].to_string(index=False)
    )

    print(f"\n=== Full External Benchmark: Revised LMSS vs Manning-Aguirre ({len(cz_ids)} CZs) ===")
    print(
        man_comp[
            [
                "lmss_measure",
                "spearman_unweighted",
                "spearman_emp_weighted",
                "shift_20pct_E_nationwide",
                "shift_20pct_E_within_cz",
            ]
        ].to_string(index=False)
    )
    print("\n=== Apples-to-Apples Manning Reallocation Grid (Top 5/10/20/30%) ===")
    print(
        realloc_df[
            ["pairing", "budget_frac", "spearman_weighted", "shift_nationwide", "shift_within_cz"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
