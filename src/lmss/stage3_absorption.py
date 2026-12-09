"""Stage 3: Gap-free literature-grounded absorption and congestion models on the
584-CZ x 782-SOC grid, plus exact step-by-step August 520x594 bridge audit.

Key design guarantees:
  - ZERO Lightcast employment-gap-to-population-search scaling.
  - Baseline ordinary competitors U_{g,o} anchored strictly to LAUS 2025 county
    unemployment x CPS 2024-2025 occupation relative unemployment rates.
  - Local vacancies V_{g,d} anchored strictly to JOLTS 2025 national openings
    distributed across occupations by Lightcast 2025 active_ads stock shares
    (capped via iterative water-filling at 2.0x the national JOLTS vacancy rate)
    x 75% OEWS + 25% Lightcast county posting share.
  - Primary congestion model: 1-parameter DMP / Cobb-Douglas matching hazard
    h_{g,d}(theta) = mu * theta^(1 - alpha) with canonical alpha = 0.5
    (alpha = 0.7 sensitivity) and ONE scalar mu calibrated to national monthly
    CPS UE job-finding rate.
  - Paired robustness models:
      (1) Repaired conserved-budget annual allocation (H <= K, Lightcast-blended K)
      (2) 12-step monthly del Rio-Chanona urn-ball collision (single scalar rho,
          fixed P and vacancy-weighted Q = (P/V_ref)*V sensitivities)
      (3) Remote-work national vacancy pool sensitivity (Lightcast remote_type == 1)
      (4) Multi-route sensitivity (All-Move EB-PPML, Positive-Gap-Return EB-PPML,
          Pure Economic PPML)
      (5) Exact step-by-step August 520x594 bridge decomposition

Outputs written under outputs/lmss/stage3/:
  - scenario_absorption_summary.csv      (full matrix of X x beta x lambda x route x model)
  - cook_bookkeeping_deep_dive.csv       (verified Cook County 43-3031 & peer occupations)
  - cz_summary_primary.csv               (584 CZs: baseline, primary shock, congestion, burden)
  - soc_summary_primary.csv              (782 SOCs: baseline, primary shock, congestion, burden)
  - august_520x594_bridge.csv            (step-by-step bridge from commit 5465c42)
  - stage3_cell_outputs.npz              (584x782 arrays for Stage 4 validation & Manning)
  - stage3_receipt.json                  (all conservation checks, scalar mu/rho, provenance)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.optimize import brentq
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.lmss.paths import (
    OUT_ROOT,
    resolve_crosswalk,
    resolve_lightcast_parquet,
    resolve_raw,
)

S1_DIR = OUT_ROOT / "stage1"
S2_DIR = OUT_ROOT / "stage2"
OUT_DIR = OUT_ROOT / "stage3"


def build_laus_cz_unemployment(cz_ids: list[str], year: int = 2025) -> tuple[np.ndarray, np.ndarray, dict]:
    """Compute annual-average unemployment and labor force stocks by CZ strictly from LAUS."""
    cg = pd.read_csv(resolve_crosswalk("county_geo_crosswalk.csv"))
    cg["fips5"] = cg["county_fips"].astype(int).astype(str).str.zfill(5)
    fips_to_cz = cg.set_index("fips5")["cz_id"].to_dict()

    laus = pd.read_csv(
        resolve_raw("laus/laus_county_monthly_2013_2026.csv"),
        usecols=["year", "period", "value", "area_code", "measure_code"],
    )
    l_yr = laus[(laus["year"] == year) & (laus["measure_code"].isin([4, 6])) & (laus["period"] != "M13")].copy()
    l_yr["val"] = pd.to_numeric(l_yr["value"], errors="coerce")
    l_yr = l_yr.dropna(subset=["val"])
    l_yr["fips5"] = l_yr["area_code"].astype(str).str.slice(2, 7)
    l_yr["state_fips2"] = l_yr["fips5"].str.slice(0, 2)
    l_yr["cz_id"] = l_yr["fips5"].map(fips_to_cz)
    l_yr = l_yr[l_yr["cz_id"].isin(set(cz_ids))].copy()

    # Monthly sum within CZ, then average across available months
    cz_m = l_yr.groupby(["cz_id", "measure_code", "period"], as_index=False)["val"].sum()
    cz_months = cz_m.groupby(["cz_id", "measure_code"])["period"].nunique()
    cz_avg = cz_m.groupby(["cz_id", "measure_code"])["val"].mean().unstack()
    cz_u = cz_avg[4].reindex(cz_ids).fillna(0.0).values.astype(np.float64)
    cz_lf = cz_avg[6].reindex(cz_ids).fillna(0.0).values.astype(np.float64)
    cz_u_rate = np.divide(cz_u, cz_lf, out=np.zeros_like(cz_u), where=cz_lf > 0)

    # State-level LAUS unemployment rates (exact U / LF across available months)
    st_m = l_yr.groupby(["state_fips2", "measure_code", "period"], as_index=False)["val"].sum()
    st_avg = st_m.groupby(["state_fips2", "measure_code"])["val"].mean().unstack()
    st_u_rate = {
        str(st): float(st_avg.loc[st, 4] / st_avg.loc[st, 6])
        for st in sorted(st_avg.index.tolist())
        if pd.notna(st_avg.loc[st, 4]) and pd.notna(st_avg.loc[st, 6]) and st_avg.loc[st, 6] > 0
    }

    pos_lf = cz_lf > 0
    meta = {
        "year": int(year),
        "n_cz": int(len(cz_ids)),
        "n_cz_positive_u": int((cz_u > 0).sum()),
        "n_cz_positive_lf": int(pos_lf.sum()),
        f"laus_{year}_months_per_cz_min": int(cz_months.min()) if len(cz_months) > 0 else 0,
        f"laus_{year}_months_per_cz_max": int(cz_months.max()) if len(cz_months) > 0 else 0,
        f"total_laus_u_{year}": float(cz_u.sum()),
        f"total_laus_lf_{year}": float(cz_lf.sum()),
        f"implied_us_unemp_rate_{year}": float(cz_u.sum() / max(cz_lf.sum(), 1.0)),
        "u_rate_laus_cz_min": float(cz_u_rate[pos_lf].min()) if np.any(pos_lf) else 0.0,
        "u_rate_laus_cz_median": float(np.median(cz_u_rate[pos_lf])) if np.any(pos_lf) else 0.0,
        "u_rate_laus_cz_max": float(cz_u_rate[pos_lf].max()) if np.any(pos_lf) else 0.0,
        f"laus_state_u_rate_{year}": st_u_rate,
    }
    return cz_u, cz_lf, meta


def compute_cps_occ_unemp_and_ue_rate(soc_codes: list[str]) -> tuple[np.ndarray, float, dict]:
    """Compute (1) EB-shrunk relative occupational unemployment rate u_o across 782 SOCs
    and (2) exact national monthly CPS UE job-finding rate f_bar from 2024-2025 CPS microdata."""
    cps_chunks = []
    for chunk in pd.read_csv(
        resolve_raw("cps_monthly/cps_monthly_extract.csv"),
        usecols=["YEAR", "MONTH", "CPSIDP", "EMPSTAT", "OCC", "WTFINL", "LNKFW1MWT", "AGE"],
        chunksize=500_000,
    ):
        sub = chunk[(chunk["YEAR"].isin([2024, 2025])) & (chunk["AGE"] >= 16)]
        if len(sub) > 0:
            cps_chunks.append(sub)
    cps = pd.concat(cps_chunks, ignore_index=True)

    # 1. Exact linked monthly UE job-finding rate across consecutive months in 2024-2025.
    #    Keep all CPSIDP > 0 rows BEFORE shift(-1) so MISH 4 and MISH 8 destination rows
    #    (where forward link weight LNKFW1MWT == 0) are preserved for month-t forward links.
    cps["ym"] = cps["YEAR"] * 12 + cps["MONTH"]
    valid_id = cps[cps["CPSIDP"] > 0][
        ["CPSIDP", "YEAR", "MONTH", "ym", "EMPSTAT", "LNKFW1MWT"]
    ].copy()
    valid_id["is_emp"] = valid_id["EMPSTAT"].isin([10, 12]).astype(np.int8)
    valid_id["is_unemp"] = valid_id["EMPSTAT"].isin([20, 21, 22]).astype(np.int8)
    valid_id = valid_id.sort_values(["CPSIDP", "YEAR", "MONTH"])
    valid_id["next_id"] = valid_id["CPSIDP"].shift(-1)
    valid_id["next_ym"] = valid_id["ym"].shift(-1)
    valid_id["next_emp"] = valid_id["is_emp"].shift(-1)
    linked = valid_id[
        (valid_id["LNKFW1MWT"] > 0)
        & (valid_id["next_id"] == valid_id["CPSIDP"])
        & (valid_id["next_ym"] == valid_id["ym"] + 1)
    ]
    u_linked = linked[linked["is_unemp"] == 1]
    ue_rate = float(np.average(u_linked["next_emp"], weights=u_linked["LNKFW1MWT"]))
    u_to_e_n = int(len(u_linked))

    # 2. Occupational unemployment rates mapped Census OCC -> Modified SIPP -> 782 SOCs
    cm = pd.read_csv(resolve_crosswalk("census_msc_crosswalk.csv"))
    # Use 2018/2020 vintage (latest) for 2024-2025 CPS OCC codes
    latest_v = cm["census_vintage"].max()
    cm_lat = cm[cm["census_vintage"] == latest_v].drop_duplicates("census_occ_code")
    occ_to_msc = cm_lat.set_index("census_occ_code")["modified_sipp_code"].astype(str).str.zfill(4).to_dict()

    lf = cps[cps["EMPSTAT"].isin([10, 12, 20, 21, 22]) & (cps["WTFINL"] > 0) & (cps["OCC"] > 0)].copy()
    lf["msc"] = lf["OCC"].map(occ_to_msc)
    lf["is_u"] = lf["EMPSTAT"].isin([20, 21, 22]).astype(np.float64)
    lf["w_u"] = lf["WTFINL"] * lf["is_u"]
    msc_agg = lf.dropna(subset=["msc"]).groupby("msc", as_index=False).agg(
        w_lf=("WTFINL", "sum"), w_u=("w_u", "sum"), n_raw=("is_u", "count")
    )
    overall_u = float(lf["w_u"].sum() / lf["WTFINL"].sum())

    # Map Modified SIPP -> SOC6 via occupation_bridge
    bridge = pd.read_csv(resolve_crosswalk("occupation_bridge.csv"))
    bridge["msc"] = bridge["modified_sipp_code"].astype(str).str.zfill(4)
    soc_to_msc = bridge.drop_duplicates("oews_soc").set_index("oews_soc")["msc"].to_dict()

    soc_df = pd.DataFrame({"soc_code": soc_codes})
    soc_df["msc"] = soc_df["soc_code"].map(soc_to_msc)
    soc_df["major2"] = soc_df["soc_code"].str.slice(0, 2)
    soc_df = soc_df.merge(msc_agg, on="msc", how="left", validate="m:1")
    soc_df["w_lf"] = soc_df["w_lf"].fillna(0.0)
    soc_df["w_u"] = soc_df["w_u"].fillna(0.0)
    soc_df["n_raw"] = soc_df["n_raw"].fillna(0.0)

    # Major-group prior unemployment rate: deduplicate on (major2, msc) so repeated MSC codes
    # (e.g., postsecondary teachers sharing one MSC across 37 SOCs) are counted once per major group.
    maj = (
        soc_df.dropna(subset=["msc"])
        .drop_duplicates(["major2", "msc"])
        .groupby("major2", as_index=False)
        .agg(m_lf=("w_lf", "sum"), m_u=("w_u", "sum"))
    )
    maj["major_u"] = np.where(maj["m_lf"] > 0, maj["m_u"] / maj["m_lf"], overall_u)
    soc_df = soc_df.merge(maj[["major2", "major_u"]], on="major2", how="left", validate="m:1")
    soc_df["major_u"] = soc_df["major_u"].fillna(overall_u)

    # Empirical-Bayes shrinkage using raw person-month sample size (prior M = 300)
    M = 300.0
    raw_rate = np.where(soc_df["w_lf"] > 0, soc_df["w_u"] / soc_df["w_lf"], soc_df["major_u"])
    u_soc = (soc_df["n_raw"].values * raw_rate + M * soc_df["major_u"].values) / (soc_df["n_raw"].values + M)
    u_soc = np.clip(u_soc, 0.005, 0.25)

    meta = {
        "cps_years": [2024, 2025],
        "cps_overall_unemp_rate": overall_u,
        "cps_monthly_ue_job_finding_rate": ue_rate,
        "cps_ue_linked_unemployed_obs": u_to_e_n,
        "implied_mean_spell_months_1_over_f": 1.0 / ue_rate,
        "u_soc_min": float(u_soc.min()),
        "u_soc_median": float(np.median(u_soc)),
        "u_soc_max": float(u_soc.max()),
    }
    return u_soc, ue_rate, meta


def build_lightcast_local_posting_shares(cz_ids: list[str], soc_codes: list[str]) -> tuple[np.ndarray, np.ndarray, dict]:
    """Build (1) n_cz x 782 local posting share matrix (2025 calendar year events,
    Lightcast recent_county_posting_events.parquet) and (2) occupation-level
    fully-remote posting share (remote_type == 1) for remote-pool sensitivity."""
    cg = pd.read_csv(resolve_crosswalk("county_geo_crosswalk.csv"))
    cg["fips5"] = cg["county_fips"].astype(int).astype(str).str.zfill(5)
    fips_to_cz = cg.set_index("fips5")["cz_id"].to_dict()

    soc_to_idx = {s: i for i, s in enumerate(soc_codes)}
    cz_to_idx = {c: i for i, c in enumerate(cz_ids)}

    # Legacy AK FIPS 02261 (Valdez-Cordova Census Area, split into 02063 and 02066 in 2019)
    assert fips_to_cz["02063"] == fips_to_cz["02066"], "AK 02063 and 02066 must map to the same CZ"
    ak_legacy_cz = str(fips_to_cz["02063"])
    fips_to_cz["02261"] = ak_legacy_cz

    # Dynamically map unambiguous single-CZ state unknown-county codes (XX999)
    cg["state_fips2"] = cg["fips5"].str.slice(0, 2)
    st_cz_nunique = cg.groupby("state_fips2")["cz_id"].nunique()
    single_cz_xx999_map: dict[str, str] = {}
    for st in sorted(st_cz_nunique[st_cz_nunique == 1].index.tolist()):
        cz_single = str(cg.loc[cg["state_fips2"] == st, "cz_id"].iloc[0])
        if cz_single in cz_to_idx:
            code_999 = f"{st}999"
            fips_to_cz[code_999] = cz_single
            single_cz_xx999_map[code_999] = cz_single

    # Full proportional bridge distribution across all target SOCs (handles 25-1099 -> 37 25-1xxx SOCs)
    br = pd.read_csv(resolve_crosswalk("licensed_soc_bridge.csv"))
    br = br[br["soc_code"].isin(soc_to_idx)][["source_soc", "soc_code", "weight"]].copy()
    br["source_soc"] = br["source_soc"].astype(str)
    br["soc_code"] = br["soc_code"].astype(str)
    br["weight"] = pd.to_numeric(br["weight"], errors="coerce").fillna(0.0)

    src_codes = sorted(br["source_soc"].unique().tolist())
    src_to_idx = {s: i for i, s in enumerate(src_codes)}
    n_cz, n_src, n_soc = len(cz_ids), len(src_codes), len(soc_codes)
    W_bridge = np.zeros((n_src, n_soc), dtype=np.float64)
    for r in br.itertuples(index=False):
        W_bridge[src_to_idx[r.source_soc], soc_to_idx[r.soc_code]] += float(r.weight)

    post_mat_src = np.zeros((n_cz, n_src), dtype=np.float64)
    src_remote_ads = np.zeros(n_src, dtype=np.float64)
    src_total_ads = np.zeros(n_src, dtype=np.float64)
    ads_ak_02261 = 0.0
    ads_single_cz_999 = 0.0
    xx999_codes = set(single_cz_xx999_map.keys())

    pf = pq.ParquetFile(
        resolve_lightcast_parquet("recent_county_postings_20261022_v1/recent_county_posting_events.parquet")
    )
    for batch in pf.iter_batches(
        batch_size=1_000_000,
        columns=["record_type", "month", "destination_soc", "county_fips", "remote_type", "new_ads"],
    ):
        df = batch.to_pandas()
        df = df[df["record_type"] == "event"]
        if df.empty:
            continue
        m_str = df["month"].astype(str)
        df = df[m_str.str.startswith("2025-")]
        if df.empty:
            continue
        s_idx = df["destination_soc"].astype(str).map(src_to_idx).fillna(-1).astype(np.int32).values
        ads = pd.to_numeric(df["new_ads"], errors="coerce").fillna(0.0).values
        rem = pd.to_numeric(df["remote_type"], errors="coerce").fillna(0).astype(np.int32).values

        valid_s = (s_idx >= 0) & (ads > 0)
        if not np.any(valid_s):
            continue
        np.add.at(src_total_ads, s_idx[valid_s], ads[valid_s])
        rem_mask = valid_s & (rem == 1)
        if np.any(rem_mask):
            np.add.at(src_remote_ads, s_idx[rem_mask], ads[rem_mask])

        # County-mapped local postings (including AK 02261 and single-CZ XX999)
        fips = df["county_fips"].astype(str).str.zfill(5)
        c_idx = fips.map(fips_to_cz).map(cz_to_idx).fillna(-1).astype(np.int32).values
        valid_cs = valid_s & (c_idx >= 0)
        if np.any(valid_cs):
            np.add.at(post_mat_src, (c_idx[valid_cs], s_idx[valid_cs]), ads[valid_cs])
            f_vals = fips.values
            ak_mask = valid_cs & (f_vals == "02261")
            if np.any(ak_mask):
                ads_ak_02261 += float(ads[ak_mask].sum())
            if xx999_codes:
                x999_mask = valid_cs & fips.isin(xx999_codes).values
                if np.any(x999_mask):
                    ads_single_cz_999 += float(ads[x999_mask].sum())

    # Apply exact proportional bridge weights across all target SOCs
    post_mat = post_mat_src @ W_bridge
    soc_total_ads = src_total_ads @ W_bridge
    soc_remote_ads = src_remote_ads @ W_bridge

    col_sums = post_mat.sum(axis=0, keepdims=True)
    post_share = np.divide(post_mat, col_sums, out=np.zeros_like(post_mat), where=col_sums > 0)
    remote_share = np.divide(soc_remote_ads, soc_total_ads, out=np.zeros(n_soc), where=soc_total_ads > 0)
    remote_share = np.clip(remote_share, 0.0, 0.90)

    meta = {
        "total_2025_event_ads_mapped_soc": float(soc_total_ads.sum()),
        "total_2025_event_ads_mapped_cz_soc": float(post_mat.sum()),
        "n_socs_with_local_postings": int((col_sums > 0).sum()),
        "emp_unweighted_mean_remote_share": float(remote_share.mean()),
        "ads_weighted_remote_share": float(soc_remote_ads.sum() / max(soc_total_ads.sum(), 1.0)),
        "legacy_ak_02261_cz": ak_legacy_cz,
        "ads_recovered_ak_02261": ads_ak_02261,
        "single_cz_xx999_map": single_cz_xx999_map,
        "ads_recovered_single_cz_xx999": ads_single_cz_999,
    }
    return post_share, remote_share, meta


def _safe_theta(V: np.ndarray, denom: np.ndarray, cap: float = 10.0) -> np.ndarray:
    """Compute tightness V / denom with exact monotonicity and empirical cap:
    if V <= 1e-12 -> 0.0; if V > 1e-12 and denom <= 1e-12 -> cap; else min(V/denom, cap)."""
    out = np.where(V > 1e-12, cap, 0.0)
    np.divide(V, denom, out=out, where=(V > 1e-12) & (denom > 1e-12))
    return np.minimum(out, cap)


def calibrate_dmp_mu(
    U: np.ndarray,
    V: np.ndarray,
    P: np.ndarray,
    alpha: float,
    target_f: float,
    cap: float = 10.0,
    remote_share: np.ndarray | None = None,
    routed_baseline: bool = False,
) -> tuple[float, np.ndarray]:
    """Solve single scalar matching efficiency mu so U-weighted monthly job-finding
    matches target_f under observable baseline destination tightness theta0 = min(V / U, cap)
    (or routed baseline tightness theta0 = min(V / UP, cap) when routed_baseline=True),
    renormalizing transition weights onto locally positive-vacancy destinations."""
    p_exp = 1.0 - alpha
    if remote_share is not None:
        rem = remote_share[None, :]
        V_loc = V * (1.0 - rem)
        V_nat = (V * rem).sum(axis=0, keepdims=True)
        support_mask = ((V > 1e-12) | ((rem > 1e-12) & (V_nat > 1e-12))).astype(np.float64)
    else:
        support_mask = (V > 1e-12).astype(np.float64)

    Z_sup = support_mask @ P.T
    U_eff = np.divide(U, Z_sup, out=np.zeros_like(U), where=Z_sup > 1e-12)
    U_base = ((U_eff @ P) * support_mask) if routed_baseline else U

    if remote_share is not None:
        U_loc = U_base * (1.0 - rem)
        U_nat = (U_base * rem).sum(axis=0, keepdims=True)
        th0_loc = _safe_theta(V_loc, U_loc, cap=cap)
        th0_nat = _safe_theta(V_nat, U_nat, cap=cap)
        base_rate_dest = (1.0 - rem) * _fast_pow(th0_loc, p_exp) + rem * _fast_pow(th0_nat, p_exp)
        theta0_c = th0_loc
    else:
        theta0_c = _safe_theta(V, U_base, cap=cap)
        base_rate_dest = _fast_pow(theta0_c, p_exp)

    H0_raw = (base_rate_dest * support_mask) @ P.T
    H0_unit = np.divide(H0_raw, Z_sup, out=np.zeros_like(H0_raw), where=Z_sup > 1e-12)
    U_tot = float(U.sum())

    def resid(mu: float) -> float:
        f_cell = 1.0 - np.exp(-mu * H0_unit)
        return float(np.sum(U * f_cell) / U_tot - target_f)

    mu = float(brentq(resid, 1e-5, 10.0, xtol=1e-12, rtol=1e-12))
    return mu, theta0_c


def _fast_pow(x: np.ndarray, exp: float) -> np.ndarray:
    if exp == 0.5:
        return np.sqrt(x)
    return np.power(x, exp)


def evaluate_dmp_shock(
    U: np.ndarray,
    V: np.ndarray,
    N: np.ndarray,
    P: np.ndarray,
    alpha: float,
    mu: float,
    tau: float,
    cap: float = 10.0,
    remote_share: np.ndarray | None = None,
    vac_multiplier_dest: np.ndarray | None = None,
    compute_solo: bool = True,
    routed_baseline: bool = False,
) -> dict[str, np.ndarray]:
    """Evaluate baseline, solo-origin, and joint AI-shock 6m and 12m reemployment
    probabilities using observable baseline tightness theta0 = min(V / U, cap)
    (or routed baseline theta0 = min(V / UP, cap) when routed_baseline=True)
    paired with Dekle-Eaton-Kortum exact hat-algebra routed crowding:
        theta1 = theta0 * vac_mult * (UP / (UP + tau * A)),
    renormalizing transition weights onto locally positive-vacancy destinations so
    search mass and hazards conserve probability mass in smaller commuting zones."""
    p_exp = 1.0 - alpha
    vm = np.ones((1, P.shape[0]), dtype=np.float64) if vac_multiplier_dest is None else vac_multiplier_dest[None, :]

    if remote_share is not None:
        rem = remote_share[None, :]
        V_loc = V * (1.0 - rem)
        V_nat = (V * rem).sum(axis=0, keepdims=True)
        support_mask = ((V > 1e-12) | ((rem > 1e-12) & (V_nat > 1e-12))).astype(np.float64)
    else:
        support_mask = (V > 1e-12).astype(np.float64)

    Z_sup = support_mask @ P.T
    U_eff = np.divide(U, Z_sup, out=np.zeros_like(U), where=Z_sup > 1e-12)
    N_eff = np.divide(N, Z_sup, out=np.zeros_like(N), where=Z_sup > 1e-12)
    UP = (U_eff @ P) * support_mask
    A = (N_eff @ P) * support_mask
    U_base = UP if routed_baseline else U

    if remote_share is not None:
        U_loc = U_base * (1.0 - rem)
        U_nat = (U_base * rem).sum(axis=0, keepdims=True)
        th0_loc = _safe_theta(V_loc, U_loc, cap=cap)
        th0_nat = _safe_theta(V_nat, U_nat, cap=cap)

        UP_loc = UP * (1.0 - rem)
        A_loc = A * (1.0 - rem)
        crowd_loc = np.divide(UP_loc, UP_loc + tau * A_loc, out=np.ones_like(UP_loc), where=(UP_loc + tau * A_loc) > 1e-12)

        UP_nat = (UP * rem).sum(axis=0, keepdims=True)
        A_nat = (A * rem).sum(axis=0, keepdims=True)
        crowd_nat = np.divide(UP_nat, UP_nat + tau * A_nat, out=np.ones_like(UP_nat), where=(UP_nat + tau * A_nat) > 1e-12)

        th1_loc = th0_loc * vm * crowd_loc
        th1_nat = th0_nat * vm * crowd_nat
        h0_dest = mu * ((1.0 - rem) * _fast_pow(th0_loc, p_exp) + rem * _fast_pow(th0_nat, p_exp))
        h1_dest = mu * ((1.0 - rem) * _fast_pow(th1_loc, p_exp) + rem * _fast_pow(th1_nat, p_exp))
    else:
        th0 = _safe_theta(V, U_base, cap=cap)
        crowd1 = np.divide(UP, UP + tau * A, out=np.ones_like(UP), where=(UP + tau * A) > 1e-12)
        th1 = th0 * vm * crowd1
        h0_dest = mu * _fast_pow(th0, p_exp)
        h1_dest = mu * _fast_pow(th1, p_exp)

    H0_raw = (h0_dest * support_mask) @ P.T
    H1_raw = (h1_dest * support_mask) @ P.T
    H0 = np.divide(H0_raw, Z_sup, out=np.zeros_like(H0_raw), where=Z_sup > 1e-12)
    H1 = np.divide(H1_raw, Z_sup, out=np.zeros_like(H1_raw), where=Z_sup > 1e-12)

    # Exact source-alone counterfactual: add ONLY origin o's locally supported arrivals
    H_solo = H0.copy()
    if compute_solo:
        active_o = np.where(N.sum(axis=0) > 0)[0]
        if remote_share is None:
            for o in active_o:
                p_o = P[o]
                d_mask = p_o > 1e-4
                p_sub = p_o[d_mask]
                sup_sub = support_mask[:, d_mask]
                UP_sub = UP[:, d_mask]
                a_sub = (tau * N_eff[:, o : o + 1]) * p_sub[None, :] * sup_sub
                crowd_s = np.divide(UP_sub, UP_sub + a_sub, out=np.ones_like(UP_sub), where=(UP_sub + a_sub) > 1e-12)
                th_s = th0[:, d_mask] * vm[:, d_mask] * crowd_s
                delta_h = ((mu * _fast_pow(th_s, p_exp) - h0_dest[:, d_mask]) * sup_sub) @ p_sub
                H_solo[:, o] = H0[:, o] + np.divide(delta_h, Z_sup[:, o], out=np.zeros_like(delta_h), where=Z_sup[:, o] > 1e-12)
        else:
            rem = remote_share[None, :]
            for o in active_o:
                p_o = P[o]
                d_mask = p_o > 1e-4
                p_sub = p_o[d_mask]
                r_sub = rem[:, d_mask]
                sup_sub = support_mask[:, d_mask]
                a_sub = (tau * N_eff[:, o : o + 1]) * p_sub[None, :] * sup_sub
                UP_l_sub = UP[:, d_mask] * (1.0 - r_sub)
                a_l_sub = a_sub * (1.0 - r_sub)
                cr_l = np.divide(UP_l_sub, UP_l_sub + a_l_sub, out=np.ones_like(UP_l_sub), where=(UP_l_sub + a_l_sub) > 1e-12)
                UP_n_sub = (UP[:, d_mask] * r_sub).sum(axis=0, keepdims=True)
                a_n_sub = (a_sub * r_sub).sum(axis=0, keepdims=True)
                cr_n = np.divide(UP_n_sub, UP_n_sub + a_n_sub, out=np.ones_like(UP_n_sub), where=(UP_n_sub + a_n_sub) > 1e-12)
                h_s = mu * (
                    (1.0 - r_sub) * _fast_pow(th0_loc[:, d_mask] * vm[:, d_mask] * cr_l, p_exp)
                    + r_sub * _fast_pow(th0_nat[:, d_mask] * vm[:, d_mask] * cr_n, p_exp)
                )
                delta_h = ((h_s - h0_dest[:, d_mask]) * sup_sub) @ p_sub
                H_solo[:, o] = H0[:, o] + np.divide(delta_h, Z_sup[:, o], out=np.zeros_like(delta_h), where=Z_sup[:, o] > 1e-12)

    # Strict monotonicity guard: adding nonnegative entrants (and vac_mult <= 1) can NEVER raise hazard
    assert float(np.max(H1 - H0)) <= 1e-10, f"Monotonicity violated H1 > H0: {np.max(H1 - H0)}"
    assert float(np.max(H_solo - H0)) <= 1e-10, f"Monotonicity violated H_solo > H0: {np.max(H_solo - H0)}"
    assert float(np.max(H1 - H_solo)) <= 1e-6, f"Monotonicity violated H1 > H_solo: {np.max(H1 - H_solo)}"

    return {
        "F0_6m": 1.0 - np.exp(-6.0 * H0),
        "F_solo_6m": 1.0 - np.exp(-6.0 * H_solo),
        "F_joint_6m": 1.0 - np.exp(-6.0 * H1),
        "F0_12m": 1.0 - np.exp(-12.0 * H0),
        "F_solo_12m": 1.0 - np.exp(-12.0 * H_solo),
        "F_joint_12m": 1.0 - np.exp(-12.0 * H1),
        "H0_mo": H0,
        "H1_mo": H1,
    }


def evaluate_conserved_annual(K: np.ndarray, N: np.ndarray, P: np.ndarray) -> dict[str, float]:
    """Repaired August conserved-budget annual allocation: H = min(K, I), exact joint vs solo."""
    I = N @ P
    sat = np.where(K > 0, np.minimum(np.divide(K, I, out=np.ones_like(I), where=I > 0), 1.0), 0.0)
    q_joint = 1.0 - (sat @ P.T)
    zero_part = float(np.sum(np.where(K <= 0, I, 0.0)))
    pos_part = float(np.sum(np.where(K > 0, np.maximum(I - K, 0.0), 0.0)))
    tot_unabs = float(np.sum(N * q_joint))
    assert abs((zero_part + pos_part) - tot_unabs) < 1e-4

    # Exact solo calculation: zero-cap part equals zero_part identically; positive-cap overflow
    # only occurs where I_s > K > 0, so slice destinations where max_c(N_co) * p_od > min_pos_K or p_od > 1e-4
    solo_pos_unabs = 0.0
    active_o = np.where(N.sum(axis=0) > 0)[0]
    K_pos_mask = K > 0
    for o in active_o:
        p_o = P[o]
        n_max = float(N[:, o].max())
        # Destinations that could possibly exceed any positive K
        d_mask = (p_o > 1e-4) | (n_max * p_o > 0.1)
        if not np.any(d_mask):
            continue
        I_s = N[:, o : o + 1] * p_o[None, d_mask]
        K_sub = K[:, d_mask]
        solo_pos_unabs += float(np.sum(np.where(K_pos_mask[:, d_mask], np.maximum(I_s - K_sub, 0.0), 0.0)))
    solo_unabs = zero_part + solo_pos_unabs

    X = float(N.sum())
    return {
        "conserved_unabsorbed": tot_unabs,
        "conserved_q_joint": tot_unabs / X,
        "conserved_q_solo": solo_unabs / X,
        "conserved_congestion_extra": (tot_unabs - solo_unabs) / X,
        "conserved_zero_cap_share_of_X": zero_part / X,
        "conserved_pos_cap_share_of_X": pos_part / X,
    }


def run_12step_urn_ball(
    U: np.ndarray,
    K_annual: np.ndarray,
    N: np.ndarray,
    P: np.ndarray,
    target_f: float,
    vacancy_weighted: bool = False,
    prewarm_months: int = 0,
) -> dict[str, float]:
    """Parsimonious 12-step monthly del Rio-Chanona urn-ball robustness check:
    ONE single common attempt rate rho calibrated to match baseline monthly job-finding,
    stationary LAUS/CPS ordinary background, monthly budget K/12, Poisson collision
    H = V * (1 - exp(-S/V))."""
    K_mo = K_annual / 12.0
    C, O = U.shape

    # Precompute routing matrix (fixed P or vacancy-weighted Q_g proportional to (P / V_ref) * K_g)
    if vacancy_weighted:
        K_ref = np.maximum(K_annual.sum(axis=0), 1.0)  # (O,)
        W = P / K_ref[None, :]  # (O, O)
        # Note: per-CZ normalization computed inside step or precomputed per CZ
        # Since K_mo is fixed over the 12 months, Q_g is constant across steps!
        # Avoid allocating (n_cz, n_soc, n_soc) ~ 2.8GB; compute matrix-vector on the fly per CZ!
        use_vw = True
    else:
        use_vw = False

    def route_seekers(pool: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        if not use_vw:
            return pool @ P, None
        # Compute destination attempts S_{g,d} = sum_o pool_{g,o} * (W_{o,d} * K_{g,d}) / Z_{g,o}
        Z = K_mo @ W.T  # (C, O): normalizing denominator for each (g, o)
        pos_z = Z > 1e-12
        norm_pool = np.divide(pool, Z, out=np.zeros_like(pool), where=pos_z)
        S = (norm_pool @ W) * K_mo
        # Fallback to fixed P where Z <= 1e-12 so seeker mass is strictly conserved
        if np.any(~pos_z):
            S = S + (np.where(pos_z, 0.0, pool) @ P)
        return S, Z

    def accept_to_origin(a_dest: np.ndarray, Z: np.ndarray | None) -> np.ndarray:
        if not use_vw:
            return a_dest @ P.T
        pos_z = Z > 1e-12
        num = (a_dest * K_mo) @ W.T
        res = np.divide(num, Z, out=np.zeros_like(num), where=pos_z)
        if np.any(~pos_z):
            res = np.where(pos_z, res, a_dest @ P.T)
        return res

    # Calibrate single scalar rho so baseline monthly U placement equals target_f
    S_u_unit, Z_cache = route_seekers(U)
    U_tot = float(U.sum())

    def resid_rho(rho: float) -> float:
        S = rho * S_u_unit
        ratio = np.divide(S, K_mo, out=np.zeros_like(S), where=K_mo > 1e-12)
        H = np.where(K_mo > 1e-12, K_mo * (1.0 - np.exp(-np.minimum(ratio, 60.0))), 0.0)
        a_dest = np.divide(H, S, out=np.zeros_like(H), where=S > 1e-12)
        f_orig = rho * accept_to_origin(a_dest, Z_cache)
        return float(np.sum(U * np.minimum(f_orig, 1.0)) / U_tot - target_f)

    # Bracket cleanly (if K_mo/U < target_f in aggregate, rho may saturate; cap rho at 10)
    if resid_rho(10.0) < 0:
        rho = 10.0
    else:
        rho = float(brentq(resid_rho, 1e-4, 10.0, xtol=1e-8))

    # Baseline (no AI shock) 6m & 12m survival for tagged U cohort
    S0 = rho * S_u_unit
    r0 = np.divide(S0, K_mo, out=np.zeros_like(S0), where=K_mo > 1e-12)
    H0 = np.where(K_mo > 1e-12, K_mo * (1.0 - np.exp(-np.minimum(r0, 60.0))), 0.0)
    a0 = np.divide(H0, S0, out=np.zeros_like(H0), where=S0 > 1e-12)
    p0_orig = np.minimum(rho * accept_to_origin(a0, Z_cache), 1.0)
    F0_6m_ord = float(1.0 - np.sum(U * np.power(1.0 - p0_orig, 6)) / U_tot)
    F0_6m_shock_weights = float(1.0 - np.sum(N * np.power(1.0 - p0_orig, 6)) / float(N.sum()))

    # With AI shock: optional pre-warming burn-in of active_shock_stock to steady state,
    # followed by tracking a full entering cohort alongside the ongoing N/12 monthly wave.
    active_shock_stock = np.zeros_like(N)
    for _ in range(prewarm_months):
        active_shock_stock = active_shock_stock + (N / 12.0)
        total_pool = U + active_shock_stock
        S_tot, _ = route_seekers(total_pool)
        S_tot = rho * S_tot
        rat = np.divide(S_tot, K_mo, out=np.zeros_like(S_tot), where=K_mo > 1e-12)
        H_tot = np.where(K_mo > 1e-12, K_mo * (1.0 - np.exp(-np.minimum(rat, 60.0))), 0.0)
        a_dest = np.divide(H_tot, S_tot, out=np.zeros_like(H_tot), where=S_tot > 1e-12)
        p_orig = np.minimum(rho * accept_to_origin(a_dest, Z_cache), 1.0)
        active_shock_stock = active_shock_stock * (1.0 - p_orig)

    cohort_rem = N.copy()
    ord_rem = U.copy()
    f6_shock = None
    f6_ord = None
    for t in range(1, 13):
        active_shock_stock = active_shock_stock + (N / 12.0)
        total_pool = U + active_shock_stock
        S_tot, _ = route_seekers(total_pool)
        S_tot = rho * S_tot
        rat = np.divide(S_tot, K_mo, out=np.zeros_like(S_tot), where=K_mo > 1e-12)
        H_tot = np.where(K_mo > 1e-12, K_mo * (1.0 - np.exp(-np.minimum(rat, 60.0))), 0.0)
        a_dest = np.divide(H_tot, S_tot, out=np.zeros_like(H_tot), where=S_tot > 1e-12)
        p_orig = np.minimum(rho * accept_to_origin(a_dest, Z_cache), 1.0)

        active_shock_stock = active_shock_stock * (1.0 - p_orig)
        cohort_rem = cohort_rem * (1.0 - p_orig)
        ord_rem = ord_rem * (1.0 - p_orig)
        if t == 6:
            f6_shock = float(1.0 - cohort_rem.sum() / float(N.sum()))
            f6_ord = float(1.0 - ord_rem.sum() / U_tot)

    f12_shock = float(1.0 - cohort_rem.sum() / float(N.sum()))
    f12_ord = float(1.0 - ord_rem.sum() / U_tot)
    return {
        "prewarm_months": int(prewarm_months),
        "urn_rho": rho,
        "urn_F0_6m_shock_w": F0_6m_shock_weights,
        "urn_F1_6m_shock": f6_shock,
        "urn_cong_drop_6m": F0_6m_shock_weights - f6_shock,
        "urn_F1_12m_shock": f12_shock,
        "urn_ord_crowdout_6m": F0_6m_ord - f6_ord,
    }


def run_august_520x594_bridge() -> pd.DataFrame:
    """Exact step-by-step bridge from commit 5465c42 (520x594) showing how each
    revision step changes unabsorbed shortfall and AI-composition penalty."""
    aug = np.load(
        ROOT / "outputs/foundation/external_inputs/historical_parent_routes.npz",
        allow_pickle=True,
    )
    E, D, V = aug["E"], aug["D"], aug["V"]
    P_orig, P_hist = aug["P_original"], aug["P_empirical_history"]

    # Helper for conserved annual evaluation on 520x594
    def eval_520(N_mat, P_mat, V_mat):
        I = N_mat @ P_mat
        sat = np.where(V_mat > 0, np.minimum(np.divide(V_mat, I, out=np.ones_like(I), where=I > 0), 1.0), 0.0)
        q = 1.0 - (sat @ P_mat.T)
        zero_u = float(np.sum(np.where(V_mat <= 0, I, 0.0)))
        pos_u = float(np.sum(np.where(V_mat > 0, np.maximum(I - V_mat, 0.0), 0.0)))
        tot = zero_u + pos_u
        X = float(N_mat.sum())
        return tot, tot / X, zero_u / X, pos_u / X, zero_u / max(tot, 1e-12)

    rows = []
    for r_val in [0.02, 0.10]:
        N_lin = r_val * D
        X = float(N_lin.sum())
        # Step 0: Exact August 5465c42
        tot, qx, z_sh, p_sh, z_of_u = eval_520(N_lin, P_orig, V)
        rows.append(
            {
                "r_ref": r_val,
                "step": "0_exact_august_5465c42",
                "target_X": X,
                "unabsorbed": tot,
                "q_joint": qx,
                "zero_cap_share_X": z_sh,
                "pos_cap_share_X": p_sh,
                "zero_share_of_shortfall": z_of_u,
            }
        )
        # Step 1: Upgrade Stage 2 to Lightcast empirical-history routes (keep August D, V, linear r)
        tot, qx, z_sh, p_sh, z_of_u = eval_520(N_lin, P_hist, V)
        rows.append(
            {
                "r_ref": r_val,
                "step": "1_add_lightcast_routes",
                "target_X": X,
                "unabsorbed": tot,
                "q_joint": qx,
                "zero_cap_share_X": z_sh,
                "pos_cap_share_X": p_sh,
                "zero_share_of_shortfall": z_of_u,
            }
        )
        # Step 2: Add Stage 1 logistic concentration (beta=4, beta=8) on 520 grid
        a_520 = np.divide(D.sum(axis=0), E.sum(axis=0), out=np.zeros(D.shape[1]), where=E.sum(axis=0) > 0)
        D_soc = D.sum(axis=0)
        for beta in [4.0, 8.0]:
            def f_root(al):
                return float(np.dot(D_soc, 1.0 / (1.0 + np.exp(-np.clip(al + beta * a_520, -60, 60)))) - X)
            al = brentq(f_root, -40.0, 40.0, xtol=1e-13)
            r_i = 1.0 / (1.0 + np.exp(-np.clip(al + beta * a_520, -60, 60)))
            N_log = D * r_i[None, :]
            tot, qx, z_sh, p_sh, z_of_u = eval_520(N_log, P_hist, V)
            rows.append(
                {
                    "r_ref": r_val,
                    "step": f"2_add_logistic_beta{int(beta)}",
                    "target_X": X,
                    "unabsorbed": tot,
                    "q_joint": qx,
                    "zero_cap_share_X": z_sh,
                    "pos_cap_share_X": p_sh,
                    "zero_share_of_shortfall": z_of_u,
                }
            )
    return pd.DataFrame(rows)


def _build_capped_vacancy_matrix(
    V_nat_soc_raw: np.ndarray,
    E_soc_nat: np.ndarray,
    spatial_blend: np.ndarray,
    U: np.ndarray,
    j25_jo: float,
    v_rate_cap_mult: float,
) -> tuple[np.ndarray, dict]:
    """Apply JOLTS-anchored iterative water-filling cap on occupational vacancy rates,
    distribute locally via spatial_blend, and conserve exact JOLTS national vacancy total."""
    v_nat_rate = j25_jo / max(float(E_soc_nat.sum()), 1.0)
    v_rate_cap = v_rate_cap_mult * v_nat_rate
    v_cap_vec = v_rate_cap * E_soc_nat
    V_nat_soc = V_nat_soc_raw.copy()
    for _ in range(100):
        over = (E_soc_nat > 0) & (V_nat_soc > v_cap_vec + 1e-9)
        if not np.any(over):
            break
        V_nat_soc = np.where(E_soc_nat > 0, np.minimum(V_nat_soc, v_cap_vec), 0.0)
        rem = j25_jo - float(V_nat_soc.sum())
        under = (~over) & (E_soc_nat > 0) & (V_nat_soc > 0) & (V_nat_soc < v_cap_vec - 1e-9)
        if rem <= 1e-9 or not np.any(under):
            break
        V_nat_soc[under] += rem * (V_nat_soc[under] / float(V_nat_soc[under].sum()))
    capped_mask = (E_soc_nat > 0) & (V_nat_soc >= v_cap_vec - 1e-6)
    n_socs_capped = int(np.sum(capped_mask))
    v_cap_meta = {
        "vacancy_rate_cap_multiplier": float(v_rate_cap_mult),
        "national_jolts_vacancy_rate": float(v_nat_rate),
        "vacancy_rate_cap": float(v_rate_cap),
        "n_socs_capped": n_socs_capped,
        "capped_emp_share": float(E_soc_nat[capped_mask].sum() / max(float(E_soc_nat.sum()), 1.0)),
        "capped_vac_share": float(V_nat_soc[capped_mask].sum() / max(float(V_nat_soc.sum()), 1.0)),
        "max_raw_occ_vacancy_rate": float(
            np.max(np.divide(V_nat_soc_raw, E_soc_nat, out=np.zeros_like(E_soc_nat), where=E_soc_nat > 0))
        ),
        "max_capped_occ_vacancy_rate": float(
            np.max(np.divide(V_nat_soc, E_soc_nat, out=np.zeros_like(E_soc_nat), where=E_soc_nat > 0))
        ),
    }

    V_mat = spatial_blend * V_nat_soc[None, :]
    # Mask tiny rounding cells where U == 0 and redistribute strictly to preserve exact JOLTS total
    V_mat = np.where(U > 1e-12, V_mat, 0.0)
    V_mat = V_mat * (j25_jo / max(float(V_mat.sum()), 1.0))
    v_cons_err = abs(float(V_mat.sum()) - j25_jo)
    assert v_cons_err < 1e-3, f"JOLTS V conservation err={v_cons_err}"
    v_cap_meta["jolts_v_total_err"] = float(v_cons_err)
    return V_mat, v_cap_meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage 3 local absorption and congestion models.")
    parser.add_argument(
        "--with-legacy-bridge",
        action="store_true",
        help="Optionally compute the legacy August 520x594 bridge table (requires historical_parent_routes.npz).",
    )
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    s1 = np.load(S1_DIR / "stage1_arrays.npz", allow_pickle=True)
    s2 = np.load(S2_DIR / "stage2_routes.npz", allow_pickle=True)
    cz_ids = [str(c) for c in s1["cz_ids"]]
    soc_codes = [str(s) for s in s1["soc_codes"]]
    assert np.array_equal(s1["soc_codes"], s2["soc_codes"])

    E = s1["E"].astype(np.float64)  # (n_cz, n_soc), dynamically read from Stage 1 (584 x 782)
    n_cz, n_soc = E.shape
    assert len(cz_ids) == n_cz and len(soc_codes) == n_soc, f"Grid shape mismatch: E={E.shape}"
    E_soc = E.sum(axis=0)
    E_share_cz = np.divide(E, E_soc[None, :], out=np.zeros_like(E), where=E_soc[None, :] > 0)
    bls_net_nat = s1["bls_net_openings_annual"].astype(np.float64)
    bls_gross_nat = s1["bls_gross_openings_annual"].astype(np.float64)

    # 1. Build 75% OEWS + 25% Lightcast county posting spatial share FIRST so U and V share
    #    identical local support (eliminating OEWS-zero / posting-positive mismatch cells)
    post_share_cz, remote_share_soc, post_meta = build_lightcast_local_posting_shares(cz_ids, soc_codes)
    has_post = post_share_cz.sum(axis=0, keepdims=True) > 0.5

    def _make_spatial_blend(w_e: float) -> np.ndarray:
        sb = np.where(has_post, w_e * E_share_cz + (1.0 - w_e) * post_share_cz, E_share_cz)
        sb_s = sb.sum(axis=0, keepdims=True)
        return np.divide(sb, sb_s, out=np.zeros_like(sb), where=sb_s > 0)

    spatial_blend = _make_spatial_blend(0.75)
    spatial_blend_100_0 = _make_spatial_blend(1.00)
    spatial_blend_50_50 = _make_spatial_blend(0.50)
    E_blend = spatial_blend * E_soc[None, :]

    # 2. Gap-free baseline local unemployment U_{c,o} on consistent spatial_blend support
    #    Rate-consistent LAUS scaling (eliminates OEWS payroll vs LAUS household E/LF distortion
    #    in rural/commuting zones while conserving exact total U.S. LAUS unemployment)
    cz_u_laus, cz_lf_laus, laus_meta = build_laus_cz_unemployment(cz_ids, year=2025)
    assert np.all(cz_lf_laus > 0), f"Zero LAUS labor force in {(cz_lf_laus <= 0).sum()} CZs"
    u_rate_laus_cz = np.divide(cz_u_laus, cz_lf_laus, out=np.zeros_like(cz_u_laus), where=cz_lf_laus > 0)
    u_nat_laus = float(cz_u_laus.sum() / max(float(cz_lf_laus.sum()), 1.0))
    u_soc_cps, f_cps_mo, cps_meta = compute_cps_occ_unemp_and_ue_rate(soc_codes)

    def _build_u_matrix(e_bl: np.ndarray, u_rate_cz: np.ndarray, u_nat_r: float, u_tot_target: float) -> np.ndarray:
        rw = e_bl * u_soc_cps[None, :] * (u_rate_cz[:, None] / max(u_nat_r, 1e-12))
        return float(u_tot_target) * np.divide(rw, max(float(rw.sum()), 1e-12))

    U = _build_u_matrix(E_blend, u_rate_laus_cz, u_nat_laus, float(cz_u_laus.sum()))
    u_cons_err = float(abs(float(U.sum()) - float(cz_u_laus.sum())))
    assert u_cons_err < 1e-6, f"LAUS national U conservation err={u_cons_err}"

    # Strictly pre-2023 (2022 LAUS) unemployment rate sensitivity for Section 3.1 / Appendix B.2
    cz_u_laus_2022, cz_lf_laus_2022, laus_2022_meta = build_laus_cz_unemployment(cz_ids, year=2022)
    u_rate_laus_cz_2022 = np.divide(
        cz_u_laus_2022, cz_lf_laus_2022, out=np.zeros_like(cz_u_laus_2022), where=cz_lf_laus_2022 > 0
    )
    u_nat_laus_2022 = float(cz_u_laus_2022.sum() / max(float(cz_lf_laus_2022.sum()), 1.0))
    U_laus2022 = _build_u_matrix(E_blend, u_rate_laus_cz_2022, u_nat_laus_2022, float(cz_u_laus_2022.sum()))

    # Spatial-blend sensitivity U matrices (100/0 OEWS-only and 50/50 OEWS/postings)
    U_blend_100_0 = _build_u_matrix(spatial_blend_100_0 * E_soc[None, :], u_rate_laus_cz, u_nat_laus, float(cz_u_laus.sum()))
    U_blend_50_50 = _build_u_matrix(spatial_blend_50_50 * E_soc[None, :], u_rate_laus_cz, u_nat_laus, float(cz_u_laus.sum()))

    # 3. Gap-free local vacancies V_{c,d} (JOLTS 2025 total x Lightcast active_ads stock x spatial_blend)
    #    and JOLTS 2025 annual hires K_jolts_hires (for interior-calibrated 12-step urn-ball)
    jolts = pd.read_csv(resolve_raw("jolts/jolts_monthly_2013_onward.csv"))
    j25_sub = jolts[
        (jolts["year"] == 2025)
        & (jolts["industry_code"] == 0)
        & (jolts["state_code"] == 0)
        & (jolts["seasonal"] == "S")
        & (jolts["ratelevel_code"] == "L")
    ]
    j25_jo = float(j25_sub[j25_sub["dataelement_code"] == "JO"]["value"].mean() * 1000.0)
    j25_hi_annual = float(j25_sub[j25_sub["dataelement_code"] == "HI"]["value"].mean() * 1000.0 * 12.0)

    # National occupation vacancy stock anchored to JOLTS 2025 total vacancies using
    # Lightcast 2025 active_ads stock shares (full proportional SOC bridge weights across
    # all target SOCs, including 25-1099 -> 37 25-1xxx postsecondary teaching SOCs).
    p_nat = pq.read_table(
        resolve_lightcast_parquet("20261002T153532Z/postings_monthly_national.parquet"),
        columns=["month", "destination_soc", "active_ads"],
    ).to_pandas()
    p_nat25 = p_nat[pd.to_datetime(p_nat["month"]).dt.year == 2025].groupby("destination_soc")["active_ads"].mean()
    br_v = pd.read_csv(resolve_crosswalk("licensed_soc_bridge.csv"))
    br_v_f = br_v[br_v["soc_code"].isin(set(soc_codes))][["source_soc", "soc_code", "weight"]].copy()
    br_v_f["source_soc"] = br_v_f["source_soc"].astype(str)
    br_v_f["soc_code"] = br_v_f["soc_code"].astype(str)
    br_v_f["weight"] = pd.to_numeric(br_v_f["weight"], errors="coerce").fillna(0.0)
    p25_mapped = pd.DataFrame(
        {"source_soc": p_nat25.index.astype(str), "active_ads": p_nat25.values}
    ).merge(br_v_f, on="source_soc", how="inner", validate="1:m")
    p25_mapped["weighted_ads"] = p25_mapped["active_ads"] * p25_mapped["weight"]
    active_ads_soc = p25_mapped.groupby("soc_code")["weighted_ads"].sum().reindex(soc_codes).fillna(0.0).values
    bls_gross_share = bls_gross_nat / max(float(bls_gross_nat.sum()), 1.0)
    raw_stock_w = np.where(active_ads_soc > 0, active_ads_soc, bls_gross_share * float(active_ads_soc.sum()))
    lc_active_share = raw_stock_w / max(float(raw_stock_w.sum()), 1.0)
    V_nat_soc_raw = j25_jo * lc_active_share

    # JOLTS-anchored upper cap on occupational vacancy rates (2.0x primary; 1.5x and 3.0x sensitivities)
    E_soc_nat = E.sum(axis=0)
    V, v_cap_meta = _build_capped_vacancy_matrix(V_nat_soc_raw, E_soc_nat, spatial_blend, U, j25_jo, 2.0)
    v_cons_err = float(v_cap_meta["jolts_v_total_err"])
    V_cap1p5, v_cap1p5_meta = _build_capped_vacancy_matrix(V_nat_soc_raw, E_soc_nat, spatial_blend, U, j25_jo, 1.5)
    V_cap3p0, v_cap3p0_meta = _build_capped_vacancy_matrix(V_nat_soc_raw, E_soc_nat, spatial_blend, U, j25_jo, 3.0)
    V_blend_100_0, _ = _build_capped_vacancy_matrix(V_nat_soc_raw, E_soc_nat, spatial_blend_100_0, U_blend_100_0, j25_jo, 2.0)
    V_blend_50_50, _ = _build_capped_vacancy_matrix(V_nat_soc_raw, E_soc_nat, spatial_blend_50_50, U_blend_50_50, j25_jo, 2.0)

    # Annual conserved openings budgets K_{c,d} and JOLTS hires budget for urn-ball
    K_net = spatial_blend * bls_net_nat[None, :]
    K_gross = spatial_blend * bls_gross_nat[None, :]
    K_jolts_hires = spatial_blend * (j25_hi_annual * bls_gross_share)[None, :]

    # 4. Little's Law stock-flow conversion tau = 1 / (12 * f_cps_mo) (discrete primary)
    #    and continuous-time hazard conversion tau_cont = 1 / (12 * (-ln(1 - f_cps_mo)))
    tau_steady = 1.0 / (12.0 * f_cps_mo)
    h_cps_cont_mo = float(-np.log(1.0 - f_cps_mo))
    tau_cont = 1.0 / (12.0 * h_cps_cont_mo)

    # 5. Calibrate ONE single scalar mu for each model specification (cap = 10.0 primary)
    P_eb_deploy = s2["P_eb_deploy_2010_2025"].astype(np.float64)
    P_eb_assess = s2["P_eb_assess_2010_2022"].astype(np.float64)
    P_gap_deploy = s2["P_gap_deploy_2026"].astype(np.float64)
    P_ppml_deploy = s2["P_ppml_deploy_2010_2025"].astype(np.float64)

    mu_deploy_a05, _ = calibrate_dmp_mu(U, V, P_eb_deploy, alpha=0.5, target_f=f_cps_mo, cap=10.0)
    mu_deploy_a07, _ = calibrate_dmp_mu(U, V, P_eb_deploy, alpha=0.7, target_f=f_cps_mo, cap=10.0)
    mu_assess_a05, _ = calibrate_dmp_mu(U, V, P_eb_assess, alpha=0.5, target_f=f_cps_mo, cap=10.0)
    mu_remote_a05, _ = calibrate_dmp_mu(
        U, V, P_eb_deploy, alpha=0.5, target_f=f_cps_mo, cap=10.0, remote_share=remote_share_soc
    )
    mu_gap_a05, _ = calibrate_dmp_mu(U, V, P_gap_deploy, alpha=0.5, target_f=f_cps_mo, cap=10.0)
    mu_ppml_a05, _ = calibrate_dmp_mu(U, V, P_ppml_deploy, alpha=0.5, target_f=f_cps_mo, cap=10.0)
    mu_cap5_a05, _ = calibrate_dmp_mu(U, V, P_eb_deploy, alpha=0.5, target_f=f_cps_mo, cap=5.0)
    mu_cap20_a05, _ = calibrate_dmp_mu(U, V, P_eb_deploy, alpha=0.5, target_f=f_cps_mo, cap=20.0)
    mu_routed_a05, _ = calibrate_dmp_mu(
        U, V, P_eb_deploy, alpha=0.5, target_f=f_cps_mo, cap=10.0, routed_baseline=True
    )
    mu_vcap1p5_a05, _ = calibrate_dmp_mu(U, V_cap1p5, P_eb_deploy, alpha=0.5, target_f=f_cps_mo, cap=10.0)
    mu_vcap3p0_a05, _ = calibrate_dmp_mu(U, V_cap3p0, P_eb_deploy, alpha=0.5, target_f=f_cps_mo, cap=10.0)
    mu_blend100_a05, _ = calibrate_dmp_mu(U_blend_100_0, V_blend_100_0, P_eb_deploy, alpha=0.5, target_f=f_cps_mo, cap=10.0)
    mu_blend50_a05, _ = calibrate_dmp_mu(U_blend_50_50, V_blend_50_50, P_eb_deploy, alpha=0.5, target_f=f_cps_mo, cap=10.0)
    mu_assess_laus2022_a05, _ = calibrate_dmp_mu(U_laus2022, V, P_eb_assess, alpha=0.5, target_f=f_cps_mo, cap=10.0)

    print(
        f"Gap-free calibration: U_LAUS={U.sum():,.0f}, V_JOLTS={V.sum():,.0f}, "
        f"f_CPS={f_cps_mo:.4f}/mo, tau={tau_steady:.4f}, mu(a=0.5)={mu_deploy_a05:.4f}, mu(a=0.7)={mu_deploy_a07:.4f}"
    )

    # 5. Evaluate full scenario matrix
    #    PRIMARY: dimensionally pure exposure logistic (lam0: r_o = sigmoid(alpha + beta * E_o))
    #    SENSITIVITY: horizon-consistent annual attrition buffer (attr5yr: E_o/5 - delta_o, both yr^-1)
    scen_rows = []
    primary_key = "a_api_ee_clean__lam0__X1500k__b4"
    primary_low_key = "a_api_ee_clean__lam0__X300k__b4"
    primary_arrays = {}

    def unpack_N_cell(key: str) -> np.ndarray:
        N_soc = s1[f"N__{key}"].astype(np.float64)
        return E_share_cz * N_soc[None, :]

    core_keys = [
        f"{exp}__{mtag}__X{Xk}k__b{b}"
        for exp in ["a_api_ee_clean", "a_api_work_clean"]
        for mtag in ["lam0", "attr5yr"]
        for Xk in [300, 1500, 3000]
        for b in [0, 4, 8]
        if f"N__{exp}__{mtag}__X{Xk}k__b{b}" in s1
    ] + [
        f"{exp}__lam0__X{Xk}k__b4"
        for exp in ["a_api_auto_ee_clean", "a_combined_work_clean", "a_claude_work_clean"]
        for Xk in [300, 1500, 3000]
        if f"N__{exp}__lam0__X{Xk}k__b4" in s1
    ]

    for key in core_keys:
        parts = key.split("__")
        exp_name, mode_tag, X_s, b_s = parts[0], parts[1], parts[2], parts[3]
        N_cell = unpack_N_cell(key)
        X_tot = float(N_cell.sum())

        dmp = evaluate_dmp_shock(U, V, N_cell, P_eb_deploy, alpha=0.5, mu=mu_deploy_a05, tau=tau_steady)
        cons = evaluate_conserved_annual(K_net, N_cell, P_eb_deploy)

        f0_6 = float(np.sum(N_cell * dmp["F0_6m"]) / X_tot)
        fs_6 = float(np.sum(N_cell * dmp["F_solo_6m"]) / X_tot)
        fj_6 = float(np.sum(N_cell * dmp["F_joint_6m"]) / X_tot)
        f0_12 = float(np.sum(N_cell * dmp["F0_12m"]) / X_tot)
        fj_12 = float(np.sum(N_cell * dmp["F_joint_12m"]) / X_tot)
        ord_f0_6 = float(np.sum(U * dmp["F0_6m"]) / U.sum())
        ord_f1_6 = float(np.sum(U * dmp["F_joint_6m"]) / U.sum())

        row = {
            "scenario_key": key,
            "exposure_variant": exp_name,
            "realization_mode": mode_tag,
            "target_X": X_tot,
            "beta": int(b_s[1:]),
            "route_model": "eb_ppml_deploy",
            "alpha_matching": 0.5,
            "tau_stock_conv": tau_steady,
            "remote_pool": False,
            "dmp_F0_6m": f0_6,
            "dmp_F_solo_6m": fs_6,
            "dmp_F_joint_6m": fj_6,
            "dmp_q_joint_6m": 1.0 - fj_6,
            "dmp_total_drop_6m": f0_6 - fj_6,
            "dmp_pure_cong_6m": fs_6 - fj_6,
            "dmp_shared_share_of_drop": (fs_6 - fj_6) / max(f0_6 - fj_6, 1e-12),
            "dmp_F0_12m": f0_12,
            "dmp_F_joint_12m": fj_12,
            "dmp_ord_crowdout_6m": ord_f0_6 - ord_f1_6,
            "dmp_burden_6m_workers": X_tot * (1.0 - fj_6),
            **cons,
        }
        scen_rows.append(row)

        if key == primary_key:
            primary_arrays["N_primary_1500k"] = N_cell
            primary_arrays["dmp_1500k"] = dmp
        if key == primary_low_key:
            primary_arrays["N_primary_300k"] = N_cell
            primary_arrays["dmp_300k"] = dmp

    # 6. Targeted high-value sensitivity runs (including vacancy contraction, cap=5/20,
    #    recalibrated remote pool, routed baseline theta0, continuous-time tau, JOLTS cap 1.5x/3.0x)
    a_api_vec = s1["a_api_ee_clean"].astype(np.float64)
    sens_receipt_store: dict[str, dict[str, dict]] = {
        "routed_theta0": {},
        "continuous_tau": {},
        "jolts_vcap_1p5x": {},
        "jolts_vcap_3p0x": {},
    }
    for skey in [primary_low_key, primary_key]:
        N_cell = unpack_N_cell(skey)
        X_tot = float(N_cell.sum())
        x_tag = "X300k" if skey == primary_low_key else "X1500k"
        inc_loss_soc = np.divide(N_cell.sum(axis=0), E_soc, out=np.zeros_like(E_soc), where=E_soc > 0)
        vac_mult_prop = np.clip(1.0 - inc_loss_soc, 0.05, 1.0)
        vac_mult_ai25 = np.clip(1.0 - 0.25 * a_api_vec, 0.05, 1.0)
        vac_mult_ai100 = np.clip(1.0 - 1.0 * a_api_vec, 0.05, 1.0)
        sens_specs = [
            ("alpha07_sensitivity", V, P_eb_deploy, 0.7, mu_deploy_a07, tau_steady, 10.0, False, None, False),
            ("burst_wave_tau050", V, P_eb_deploy, 0.5, mu_deploy_a05, 0.50, 10.0, False, None, False),
            ("continuous_tau", V, P_eb_deploy, 0.5, mu_deploy_a05, tau_cont, 10.0, False, None, False),
            ("routed_theta0", V, P_eb_deploy, 0.5, mu_routed_a05, tau_steady, 10.0, False, None, True),
            ("jolts_vcap_1p5x", V_cap1p5, P_eb_deploy, 0.5, mu_vcap1p5_a05, tau_steady, 10.0, False, None, False),
            ("jolts_vcap_3p0x", V_cap3p0, P_eb_deploy, 0.5, mu_vcap3p0_a05, tau_steady, 10.0, False, None, False),
            ("remote_national_pool", V, P_eb_deploy, 0.5, mu_remote_a05, tau_steady, 10.0, True, None, False),
            ("route_gap_return_eb", V, P_gap_deploy, 0.5, mu_gap_a05, tau_steady, 10.0, False, None, False),
            ("route_pure_ppml", V, P_ppml_deploy, 0.5, mu_ppml_a05, tau_steady, 10.0, False, None, False),
            ("theta_cap_5", V, P_eb_deploy, 0.5, mu_cap5_a05, tau_steady, 5.0, False, None, False),
            ("theta_cap_20", V, P_eb_deploy, 0.5, mu_cap20_a05, tau_steady, 20.0, False, None, False),
            ("vac_freeze_prop_inc_loss", V, P_eb_deploy, 0.5, mu_deploy_a05, tau_steady, 10.0, False, vac_mult_prop, False),
            ("vac_contraction_25pct_exp", V, P_eb_deploy, 0.5, mu_deploy_a05, tau_steady, 10.0, False, vac_mult_ai25, False),
            ("vac_contraction_100pct_ee", V, P_eb_deploy, 0.5, mu_deploy_a05, tau_steady, 10.0, False, vac_mult_ai100, False),
        ]
        for sname, V_mat, P_mat, alph, mu_v, tau_v, cap_v, use_rem, vmult, use_routed in sens_specs:
            dmp = evaluate_dmp_shock(
                U,
                V_mat,
                N_cell,
                P_mat,
                alpha=alph,
                mu=mu_v,
                tau=tau_v,
                cap=cap_v,
                remote_share=remote_share_soc if use_rem else None,
                vac_multiplier_dest=vmult,
                routed_baseline=use_routed,
            )
            cons = evaluate_conserved_annual(K_net, N_cell, P_mat)
            f0_6 = float(np.sum(N_cell * dmp["F0_6m"]) / X_tot)
            fs_6 = float(np.sum(N_cell * dmp["F_solo_6m"]) / X_tot)
            fj_6 = float(np.sum(N_cell * dmp["F_joint_6m"]) / X_tot)
            ord_f0_6 = float(np.sum(U * dmp["F0_6m"]) / U.sum())
            ord_f1_6 = float(np.sum(U * dmp["F_joint_6m"]) / U.sum())
            drop_6 = f0_6 - fj_6
            pure_6 = fs_6 - fj_6
            shared_sh = pure_6 / max(drop_6, 1e-12)
            scen_rows.append(
                {
                    "scenario_key": f"{skey}__{sname}",
                    "exposure_variant": "a_api_ee_clean",
                    "realization_mode": "lam0",
                    "target_X": X_tot,
                    "beta": 4,
                    "route_model": sname,
                    "alpha_matching": alph,
                    "tau_stock_conv": tau_v,
                    "remote_pool": use_rem,
                    "dmp_F0_6m": f0_6,
                    "dmp_F_solo_6m": fs_6,
                    "dmp_F_joint_6m": fj_6,
                    "dmp_q_joint_6m": 1.0 - fj_6,
                    "dmp_total_drop_6m": drop_6,
                    "dmp_pure_cong_6m": pure_6,
                    "dmp_shared_share_of_drop": shared_sh,
                    "dmp_F0_12m": float(np.sum(N_cell * dmp["F0_12m"]) / X_tot),
                    "dmp_F_joint_12m": float(np.sum(N_cell * dmp["F_joint_12m"]) / X_tot),
                    "dmp_ord_crowdout_6m": ord_f0_6 - ord_f1_6,
                    "dmp_burden_6m_workers": X_tot * (1.0 - fj_6),
                    **cons,
                }
            )
            if sname in sens_receipt_store:
                sens_receipt_store[sname][x_tag] = {
                    "F0_6m": f0_6,
                    "F_solo_6m": fs_6,
                    "F_joint_6m": fj_6,
                    "total_drop_6m": drop_6,
                    "drop_pp": 100.0 * drop_6,
                    "pure_cong_6m": pure_6,
                    "shared_share_of_drop": shared_sh,
                    "ord_crowdout_6m": ord_f0_6 - ord_f1_6,
                }

    # 7. Equal-CZ-headcount AI-composition test under revised DMP congestion (X=1.5M, lam=0, b=4 vs E-proportional)
    N_ai = primary_arrays["N_primary_1500k"]
    cz_N_tot = N_ai.sum(axis=1, keepdims=True)
    cz_E_tot = E.sum(axis=1, keepdims=True)
    N_emp_ctrl = E * np.divide(cz_N_tot, cz_E_tot, out=np.zeros_like(cz_N_tot), where=cz_E_tot > 0)
    assert np.max(np.abs(N_emp_ctrl.sum(axis=1) - N_ai.sum(axis=1))) < 1e-6
    dmp_ctrl = evaluate_dmp_shock(U, V, N_emp_ctrl, P_eb_deploy, alpha=0.5, mu=mu_deploy_a05, tau=tau_steady)
    cons_ctrl = evaluate_conserved_annual(K_net, N_emp_ctrl, P_eb_deploy)
    X_15 = float(N_ai.sum())
    ai_comp_summary = {
        "target_X": X_15,
        "ai_dmp_drop_6m": float(np.sum(N_ai * (primary_arrays["dmp_1500k"]["F0_6m"] - primary_arrays["dmp_1500k"]["F_joint_6m"])) / X_15),
        "emp_ctrl_dmp_drop_6m": float(np.sum(N_emp_ctrl * (dmp_ctrl["F0_6m"] - dmp_ctrl["F_joint_6m"])) / X_15),
        "ai_dmp_pure_cong_6m": float(np.sum(N_ai * (primary_arrays["dmp_1500k"]["F_solo_6m"] - primary_arrays["dmp_1500k"]["F_joint_6m"])) / X_15),
        "emp_ctrl_dmp_pure_cong_6m": float(np.sum(N_emp_ctrl * (dmp_ctrl["F_solo_6m"] - dmp_ctrl["F_joint_6m"])) / X_15),
        "ai_conserved_q_joint": evaluate_conserved_annual(K_net, N_ai, P_eb_deploy)["conserved_q_joint"],
        "emp_ctrl_conserved_q_joint": cons_ctrl["conserved_q_joint"],
    }

    # 8. 12-step monthly del Rio-Chanona urn-ball robustness anchored to JOLTS 2025 hires
    #    Report both cold-start ramp-up (prewarm_months=0) and pre-warmed steady-state wave (prewarm_months=24).
    urn_fixed_15 = run_12step_urn_ball(
        U, K_jolts_hires, N_ai, P_eb_deploy, target_f=f_cps_mo, vacancy_weighted=False, prewarm_months=0
    )
    urn_fixed_15_prewarm24 = run_12step_urn_ball(
        U, K_jolts_hires, N_ai, P_eb_deploy, target_f=f_cps_mo, vacancy_weighted=False, prewarm_months=24
    )
    urn_vw_15 = run_12step_urn_ball(
        U, K_jolts_hires, N_ai, P_eb_deploy, target_f=f_cps_mo, vacancy_weighted=True, prewarm_months=0
    )
    urn_vw_15_prewarm24 = run_12step_urn_ball(
        U, K_jolts_hires, N_ai, P_eb_deploy, target_f=f_cps_mo, vacancy_weighted=True, prewarm_months=24
    )
    urn_fixed_300 = run_12step_urn_ball(
        U, K_jolts_hires, primary_arrays["N_primary_300k"], P_eb_deploy, target_f=f_cps_mo, vacancy_weighted=False, prewarm_months=0
    )

    # 8b. Compact 36-month discrete-month carryover appendix check (hat-algebra DMP)
    def run_36m_carryover(N_mat: np.ndarray) -> dict[str, float]:
        sup = (V > 1e-12).astype(np.float64)
        Z_s = sup @ P_eb_deploy.T
        U_eff_m = np.divide(U, Z_s, out=np.zeros_like(U), where=Z_s > 1e-12)
        N_eff_m = np.divide(N_mat, Z_s, out=np.zeros_like(N_mat), where=Z_s > 1e-12)
        UP_mat = (U_eff_m @ P_eb_deploy) * sup
        th0_mat = _safe_theta(V, U, cap=10.0)
        a_mo = ((N_eff_m @ P_eb_deploy) * sup) / 12.0
        S_rem = np.zeros_like(a_mo)
        X_t = float(N_mat.sum())
        res = {}
        for m in range(1, 37):
            S_act = S_rem + a_mo
            cr = np.divide(UP_mat, UP_mat + S_act, out=np.ones_like(UP_mat), where=(UP_mat + S_act) > 1e-12)
            h_d = mu_deploy_a05 * np.sqrt(th0_mat * cr)
            S_rem = S_act * np.exp(-h_d)
            if m in (12, 24, 36):
                H_o = np.divide((h_d * sup) @ P_eb_deploy.T, Z_s, out=np.zeros_like(Z_s), where=Z_s > 1e-12)
                q6_m = np.exp(-6.0 * H_o)
                res[f"dyn_m{m}_Q6"] = float(np.sum(N_mat * q6_m) / X_t)
                if m == 36:
                    # CZ Spearman vs static 1-year Q6
                    from scipy.stats import spearmanr
                    q6_stat = 1.0 - primary_arrays["dmp_1500k"]["F_joint_6m"]
                    cz_stat = np.sum(N_mat * q6_stat, axis=1) / np.maximum(N_mat.sum(axis=1), 1e-12)
                    cz_dyn = np.sum(N_mat * q6_m, axis=1) / np.maximum(N_mat.sum(axis=1), 1e-12)
                    res["cz_spearman_static_vs_m36"] = float(spearmanr(cz_stat, cz_dyn).statistic)
        return res

    carryover_1500k = run_36m_carryover(N_ai)

    # 9. Exact Cook County (CZ152) deep-dive table for Bookkeeping Clerks (43-3031) & peers
    s1_soc = pd.read_csv(S1_DIR / "soc_exposure_and_attrition.csv").set_index("soc_code")
    c_cook = cz_ids.index("CZ152")
    dmp15 = primary_arrays["dmp_1500k"]
    dmp300 = primary_arrays["dmp_300k"]
    N300 = primary_arrays["N_primary_300k"]
    cook_rows = []
    for sc in ["43-3031", "43-9061", "15-1252", "43-4051", "43-6014", "11-9021", "43-9021", "13-2011"]:
        if sc not in soc_codes:
            continue
        oi = soc_codes.index(sc)
        cook_rows.append(
            {
                "cz_id": "CZ152",
                "soc_code": sc,
                "title": str(s1_soc.loc[sc, "title"]),
                "E_cook": float(E[c_cook, oi]),
                "U_cook": float(U[c_cook, oi]),
                "V_cook": float(V[c_cook, oi]),
                "K_net_cook": float(K_net[c_cook, oi]),
                "a_api_ee_clean": float(s1_soc.loc[sc, "a_api_ee_clean"]),
                "a_api_work_clean": float(s1_soc.loc[sc, "a_api_work_clean"]),
                "q_attr_annual": float(s1_soc.loc[sc, "q_attr_annual"]),
                "N_300k_b4": float(N300[c_cook, oi]),
                "N_1500k_b4": float(N_ai[c_cook, oi]),
                "F0_6m": float(dmp15["F0_6m"][c_cook, oi]),
                "F_solo_6m_1500k": float(dmp15["F_solo_6m"][c_cook, oi]),
                "F_joint_6m_1500k": float(dmp15["F_joint_6m"][c_cook, oi]),
                "pure_cong_drop_6m_1500k": float(dmp15["F_solo_6m"][c_cook, oi] - dmp15["F_joint_6m"][c_cook, oi]),
                "total_drop_6m_1500k": float(dmp15["F0_6m"][c_cook, oi] - dmp15["F_joint_6m"][c_cook, oi]),
                "total_drop_6m_300k": float(dmp300["F0_6m"][c_cook, oi] - dmp300["F_joint_6m"][c_cook, oi]),
                "burden_6m_1500k": float(N_ai[c_cook, oi] * (1.0 - dmp15["F_joint_6m"][c_cook, oi])),
            }
        )
    pd.DataFrame(cook_rows).to_csv(OUT_DIR / "cook_bookkeeping_deep_dive.csv", index=False)

    # 10. CZ-level and SOC-level summary tables (primary 1.5M & baseline)
    cz_defs = pd.read_csv(resolve_crosswalk("cz_definitions.csv")).set_index("cz_id")["cz_name"].to_dict()
    q0_6 = 1.0 - dmp15["F0_6m"]
    qj_6 = 1.0 - dmp15["F_joint_6m"]
    qs_6 = 1.0 - dmp15["F_solo_6m"]
    cz_sum = pd.DataFrame(
        {
            "cz_id": cz_ids,
            "cz_name": [cz_defs.get(c, c) for c in cz_ids],
            "E_total": E.sum(axis=1),
            "U_modeled_2025": U.sum(axis=1),
            "U_laus_raw_2025": cz_u_laus,
            "V_jolts_lc_2025": V.sum(axis=1),
            "N_1500k_b4": N_ai.sum(axis=1),
            "q0_6m_u_weighted": np.sum(U * q0_6, axis=1) / np.maximum(U.sum(axis=1), 1e-12),
            "q_joint_6m_n_weighted": np.sum(N_ai * qj_6, axis=1) / np.maximum(N_ai.sum(axis=1), 1e-12),
            "pure_cong_6m_n_weighted": np.sum(N_ai * (qj_6 - qs_6), axis=1) / np.maximum(N_ai.sum(axis=1), 1e-12),
            "ord_crowdout_6m_u_weighted": np.sum(U * (dmp15["F0_6m"] - dmp15["F_joint_6m"]), axis=1)
            / np.maximum(U.sum(axis=1), 1e-12),
            "burden_6m_workers": np.sum(N_ai * qj_6, axis=1),
            "LF_laus_2025": cz_lf_laus,
            "u_rate_laus_2025": u_rate_laus_cz,
        }
    )
    cz_sum["burden_per_1000_workers"] = 1000.0 * cz_sum["burden_6m_workers"] / np.maximum(cz_sum["E_total"], 1.0)
    cz_sum.to_csv(OUT_DIR / "cz_summary_primary.csv", index=False)

    soc_sum = pd.DataFrame(
        {
            "soc_code": soc_codes,
            "title": [str(s1_soc.loc[s, "title"]) for s in soc_codes],
            "E_total": E.sum(axis=0),
            "a_api_ee_clean": s1["a_api_ee_clean"],
            "a_api_work_clean": s1["a_api_work_clean"],
            "q_attr_annual": s1["q_attr_annual"],
            "N_1500k_b4": N_ai.sum(axis=0),
            "q0_6m_e_weighted": np.sum(E * q0_6, axis=0) / np.maximum(E.sum(axis=0), 1e-12),
            "q_joint_6m_n_weighted": np.sum(N_ai * qj_6, axis=0) / np.maximum(N_ai.sum(axis=0), 1e-12),
            "pure_cong_6m_n_weighted": np.sum(N_ai * (qj_6 - qs_6), axis=0) / np.maximum(N_ai.sum(axis=0), 1e-12),
            "burden_6m_workers": np.sum(N_ai * qj_6, axis=0),
            "u_soc_cps": u_soc_cps,
        }
    )
    soc_sum.to_csv(OUT_DIR / "soc_summary_primary.csv", index=False)

    # 11. Exact baseline assessment DMP arrays (strictly 2010-2022 P_eb_assess, zero 2023-2025 route leakage)
    # Used in Stage 4 and Stage 4c out-of-sample recovery validation on 2023-2025 Lightcast CZ recovery.
    dmp_assess_base = evaluate_dmp_shock(
        U, V, np.zeros_like(E), P_eb_assess, alpha=0.5, mu=mu_assess_a05, tau=tau_steady
    )
    dmp_assess_laus2022 = evaluate_dmp_shock(
        U_laus2022, V, np.zeros_like(E), P_eb_assess, alpha=0.5, mu=mu_assess_laus2022_a05, tau=tau_steady
    )

    # 12. Optional legacy August 520x594 bridge (opt-in only; uncited in manuscript)
    if args.with_legacy_bridge:
        bridge_df = run_august_520x594_bridge()
        bridge_df.to_csv(OUT_DIR / "august_520x594_bridge.csv", index=False)

    # Save scenario summary & cell arrays
    scen_df = pd.DataFrame(scen_rows)
    scen_df.to_csv(OUT_DIR / "scenario_absorption_summary.csv", index=False)

    np.savez_compressed(
        OUT_DIR / "stage3_cell_outputs.npz",
        cz_ids=np.array(cz_ids, dtype="<U8"),
        soc_codes=np.array(soc_codes, dtype="<U10"),
        E=E,
        U=U,
        V=V,
        V_cap1p5=V_cap1p5,
        V_cap3p0=V_cap3p0,
        U_blend_100_0=U_blend_100_0,
        V_blend_100_0=V_blend_100_0,
        U_blend_50_50=U_blend_50_50,
        V_blend_50_50=V_blend_50_50,
        K_net=K_net,
        LF_laus_cz=cz_lf_laus,
        u_rate_laus_cz=u_rate_laus_cz,
        u_rate_laus_cz_2022=u_rate_laus_cz_2022,
        U_laus2022=U_laus2022,
        u_soc_cps=u_soc_cps,
        a_api_ee_clean=s1["a_api_ee_clean"],
        a_api_work_clean=s1["a_api_work_clean"],
        N_primary_300k=N300,
        N_primary_1500k=N_ai,
        F0_6m_assess=dmp_assess_base["F0_6m"],
        F0_12m_assess=dmp_assess_base["F0_12m"],
        F0_6m_assess_laus2022=dmp_assess_laus2022["F0_6m"],
        F0_6m_deploy=dmp15["F0_6m"],
        F_solo_6m_1500k=dmp15["F_solo_6m"],
        F_joint_6m_1500k=dmp15["F_joint_6m"],
        F_joint_12m_1500k=dmp15["F_joint_12m"],
        F_joint_6m_300k=dmp300["F_joint_6m"],
    )

    receipt = {
        "grid_shape": {"n_cz": int(n_cz), "n_soc": int(n_soc)},
        "laus_meta": laus_meta,
        "laus_2022_meta": laus_2022_meta,
        "cps_meta": cps_meta,
        "jolts_2025_mean_vacancies": j25_jo,
        "jolts_2025_annual_hires": j25_hi_annual,
        "vacancy_rate_cap_meta": v_cap_meta,
        "theta_cap_primary": 10.0,
        "postings_meta": post_meta,
        "tau_steady_littles_law": tau_steady,
        "tau_continuous_littles_law": tau_cont,
        "mu_calibrated": {
            "eb_deploy_alpha05": mu_deploy_a05,
            "eb_deploy_alpha07": mu_deploy_a07,
            "eb_assess_alpha05": mu_assess_a05,
            "eb_assess_laus2022_alpha05": mu_assess_laus2022_a05,
            "remote_deploy_alpha05": mu_remote_a05,
            "gap_deploy_alpha05": mu_gap_a05,
            "ppml_deploy_alpha05": mu_ppml_a05,
            "cap5_alpha05": mu_cap5_a05,
            "cap20_alpha05": mu_cap20_a05,
            "routed_theta0_alpha05": mu_routed_a05,
            "vcap_1p5x_alpha05": mu_vcap1p5_a05,
            "vcap_3p0x_alpha05": mu_vcap3p0_a05,
            "spatial_blend_100_0_alpha05": mu_blend100_a05,
            "spatial_blend_50_50_alpha05": mu_blend50_a05,
        },
        "routed_theta0_sensitivity": {
            "mu_routed_alpha05": mu_routed_a05,
            **sens_receipt_store["routed_theta0"],
        },
        "continuous_tau_sensitivity": {
            "tau_discrete": tau_steady,
            "tau_continuous": tau_cont,
            "implied_cont_hazard_mo": h_cps_cont_mo,
            **sens_receipt_store["continuous_tau"],
        },
        "jolts_cap_1p5x_and_3p0x": {
            "cap_1p5x": {
                "v_cap_meta": v_cap1p5_meta,
                "mu_alpha05": mu_vcap1p5_a05,
                **sens_receipt_store["jolts_vcap_1p5x"],
            },
            "cap_3p0x": {
                "v_cap_meta": v_cap3p0_meta,
                "mu_alpha05": mu_vcap3p0_a05,
                **sens_receipt_store["jolts_vcap_3p0x"],
            },
        },
        "carryover_36m_appendix_1500k": carryover_1500k,
        "conservation_errors": {
            "laus_national_u_err": u_cons_err,
            "jolts_v_total_err": v_cons_err,
        },
        "ai_composition_equal_cz_headcount_1500k": ai_comp_summary,
        "urn_ball_12step_robustness": {
            "hire_allocation_basis": "bls_gross_openings_share_times_spatial_blend",
            "fixed_P_1500k": urn_fixed_15,
            "fixed_P_1500k_prewarmed_24m": urn_fixed_15_prewarm24,
            "vacancy_weighted_Q_1500k": urn_vw_15,
            "vacancy_weighted_Q_1500k_prewarmed_24m": urn_vw_15_prewarm24,
            "fixed_P_300k": urn_fixed_300,
        },
    }
    (OUT_DIR / "stage3_receipt.json").write_text(json.dumps(receipt, indent=2))

    print("\n=== Stage 3 Primary Scenario Summary (a_api_ee_clean, lam0 pure exposure logistic) ===")
    sub = scen_df[(scen_df["exposure_variant"] == "a_api_ee_clean") & (scen_df["realization_mode"] == "lam0") & (scen_df["route_model"] == "eb_ppml_deploy")]
    cols_show = ["target_X", "beta", "dmp_F0_6m", "dmp_F_joint_6m", "dmp_total_drop_6m", "dmp_pure_cong_6m", "dmp_shared_share_of_drop", "dmp_ord_crowdout_6m", "conserved_q_joint"]
    print(sub[cols_show].to_string(index=False))

    print("\n=== Equal-CZ-Headcount AI Composition Contrast (1.5M) ===")
    print(json.dumps(ai_comp_summary, indent=2))

    print("\n=== 12-Step Urn-Ball Robustness ===")
    print(json.dumps(receipt["urn_ball_12step_robustness"], indent=2))

    print("\n=== Cook County (CZ152) Deep Dive ===")
    print(pd.DataFrame(cook_rows)[["soc_code", "title", "E_cook", "N_1500k_b4", "F0_6m", "F_joint_6m_1500k", "pure_cong_drop_6m_1500k", "burden_6m_1500k"]].to_string(index=False))


if __name__ == "__main__":
    main()
