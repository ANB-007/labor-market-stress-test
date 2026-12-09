"""Stage 4c: Multi-year (2023-2025) Lightcast commuting-zone out-of-sample
validation on workers experiencing a non-employment gap (primary, mature-profile
and all-band) and all separations (sensitivity), using strictly pre-2023
(2010-2022) Stage 2 routes, exact v2 numerators with zero rate clipping,
proportional local-employment 25-1099 SOC allocation, true LAUS/CPS unemployment
benchmarks, Cameron-Gelbach-Miller (2011) two-way (CZ, SOC) and (CZ, MSIPP)
cluster-robust WLS inference, and 500-draw two-way cluster bootstrap CIs.

Inputs:
  - outputs/lmss/stage3/stage3_cell_outputs.npz
  - raw_data/lightcast/releases/economy_wide_city_flows_20261202_v2/city_monthly_endings.parquet
  - outputs/foundation/crosswalks/lightcast_city_to_cz_crosswalk.csv
  - outputs/stress_test/cohort/cohort_2025_v4_collision/routes/licensed_soc_bridge.csv
  - raw_data/manning_aguirre/adaptive_capacity_results.csv

Outputs:
  - outputs/lmss/stage4/lightcast_2023_2025_validation_regressions.csv
  - outputs/lmss/stage4/lightcast_2023_2025_budget_capture.csv
  - outputs/lmss/stage4/lightcast_2023_2025_validation_receipt.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.lmss.paths import OUT_ROOT
from src.lmss.stage3_absorption import _safe_theta
from src.lmss.stage4_validation_and_manning import (
    MATURE_OBSERVATION_BANDS,
    _default_lightcast_endings_path,
    aggregate_lightcast_endings_multi,
    fast_budget_capture_presorted,
    load_manning_1_minus_ac_on_782_socs,
    load_manning_on_782_socs,
    twoway_cluster_bootstrap_capture,
    weighted_zscore,
    wls_twoway_cluster_se,
)

S3_DIR = OUT_ROOT / "stage3"
OUT_DIR = OUT_ROOT / "stage4"


def run_sample_evaluation(
    sample_name: str,
    denom: np.ndarray,
    nonret: np.ndarray,
    E: np.ndarray,
    q0_assess: np.ndarray,
    man_mat: np.ndarray,
    man_ac_mat: np.ndarray,
    occ_u_mat: np.ndarray,
    cz_u_mat: np.ndarray,
    u_cell: np.ndarray,
    neg_theta_own: np.ndarray,
    cz_idx_mat: np.ndarray,
    soc_idx_mat: np.ndarray,
    msc_mat: np.ndarray,
    seed: int,
    n_boot: int = 500,
) -> tuple[list[dict], list[dict], dict]:
    """Evaluate standalone, head-to-head, within-occupation FE, and fixed-budget
    capture metrics with zero rate clipping and two-way (CZ, SOC) / (CZ, MSIPP)
    cluster-robust inference."""
    mask = (denom > 0.0) & np.isfinite(man_mat) & (E > 0.0)
    w = denom[mask]
    nr = nonret[mask]
    assert np.all(nr >= -1e-12), f"Negative numerator in {sample_name}"
    assert np.all(nr <= w + 1e-9), (
        f"Numerator exceeds denominator in {sample_name}: max diff={float(np.max(nr - w))}"
    )
    y = nr / w

    cl_cz = cz_idx_mat[mask]
    cl_soc = soc_idx_mat[mask]
    cl_msc = msc_mat[mask]
    n_cz_u = int(len(np.unique(cl_cz)))
    n_soc_u = int(len(np.unique(cl_soc)))
    n_msc_u = int(len(np.unique(cl_msc)))
    fe_dof = max(n_soc_u - 1, 0)
    base_rate = float(np.average(y, weights=w))

    vecs = {
        "q0": q0_assess[mask],
        "man": man_mat[mask],
        "man_ac": man_ac_mat[mask],
        "ou": occ_u_mat[mask],
        "czu": cz_u_mat[mask],
        "uc": u_cell[mask],
        "nth": neg_theta_own[mask],
    }
    z = {k: weighted_zscore(v, w) for k, v in vecs.items()}

    # Exact within-occupation FE demeaning
    df_fe = pd.DataFrame(
        {
            "soc": cl_soc,
            "w": w,
            "y": y,
            "q0": vecs["q0"],
            "czu": vecs["czu"],
            "uc": vecs["uc"],
        }
    )
    for col in ["y", "q0", "czu", "uc"]:
        df_fe[f"w_{col}"] = df_fe["w"] * df_fe[col]
    soc_means = df_fe.groupby("soc", as_index=False)[["w", "w_y", "w_q0", "w_czu", "w_uc"]].sum()
    for col in ["y", "q0", "czu", "uc"]:
        soc_means[f"m_{col}"] = soc_means[f"w_{col}"] / soc_means["w"]
    df_fe = df_fe.merge(soc_means[["soc", "m_y", "m_q0", "m_czu", "m_uc"]], on="soc", how="left", validate="m:1")
    y_dm = (df_fe["y"] - df_fe["m_y"]).values
    z_q0_dm = weighted_zscore((df_fe["q0"] - df_fe["m_q0"]).values, w)
    z_czu_dm = weighted_zscore((df_fe["czu"] - df_fe["m_czu"]).values, w)
    z_uc_dm = weighted_zscore((df_fe["uc"] - df_fe["m_uc"]).values, w)

    specs = [
        ("solo_q0", y, [("q0", z["q0"])], 0),
        ("solo_manning", y, [("manning", z["man"])], 0),
        ("solo_manning_1_minus_ac", y, [("manning_1_minus_ac", z["man_ac"])], 0),
        ("solo_occ_u", y, [("occ_u", z["ou"])], 0),
        ("solo_cz_u", y, [("cz_u", z["czu"])], 0),
        ("solo_neg_theta_own", y, [("neg_theta_own", z["nth"])], 0),
        ("joint_q0_vs_manning", y, [("q0", z["q0"]), ("manning", z["man"])], 0),
        ("joint_q0_vs_manning_1_minus_ac", y, [("q0", z["q0"]), ("manning_1_minus_ac", z["man_ac"])], 0),
        ("joint_q0_vs_neg_theta_own", y, [("q0", z["q0"]), ("neg_theta_own", z["nth"])], 0),
        ("joint_q0_vs_occ_u", y, [("q0", z["q0"]), ("occ_u", z["ou"])], 0),
        ("joint_q0_vs_cz_u", y, [("q0", z["q0"]), ("cz_u", z["czu"])], 0),
        (
            "joint_q0_vs_occ_u_cz_u",
            y,
            [("q0", z["q0"]), ("occ_u", z["ou"]), ("cz_u", z["czu"])],
            0,
        ),
        (
            "joint_q0_vs_all_unemp",
            y,
            [("q0", z["q0"]), ("occ_u", z["ou"]), ("cz_u", z["czu"]), ("u_cell", z["uc"])],
            0,
        ),
        ("within_occ_FE_q0", y_dm, [("q0_within_occ", z_q0_dm)], fe_dof),
        (
            "within_occ_FE_q0_vs_cz_u",
            y_dm,
            [("q0_within_occ", z_q0_dm), ("cz_u_within_occ", z_czu_dm)],
            fe_dof,
        ),
        (
            "within_occ_FE_q0_vs_u_cell",
            y_dm,
            [("q0_within_occ", z_q0_dm), ("u_cell_within_occ", z_uc_dm)],
            fe_dof,
        ),
    ]

    reg_rows: list[dict] = []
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
                    "beta_pp": 100.0 * float(tw_soc["beta"][idx]),
                    "se_twoway_cz_soc_pp": 100.0 * float(tw_soc["se_twoway"][idx]),
                    "p_twoway_cz_soc": float(tw_soc["p_twoway"][idx]),
                    "se_twoway_cz_msipp_pp": 100.0 * float(tw_msc["se_twoway"][idx]),
                    "p_twoway_cz_msipp": float(tw_msc["p_twoway"][idx]),
                    "se_cz_only_pp": 100.0 * float(tw_soc["se_g1"][idx]),
                    "p_cz_only": float(tw_soc["p_g1"][idx]),
                    "se_cz_cluster_pp": 100.0 * float(tw_soc["se_g1"][idx]),
                    "p_value": float(tw_soc["p_twoway"][idx]),
                    "absorbed_fe": int(absorbed_fe),
                    "n_cells": int(len(w)),
                    "n_czs": n_cz_u,
                    "n_socs": n_soc_u,
                    "n_msipps": n_msc_u,
                    "df_twoway_cz_soc": int(tw_soc["df_twoway"]),
                    "n_workers": float(w.sum()),
                    "base_6m_nonreturn_pct": 100.0 * base_rate,
                }
            )

    budgets = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
    # Cluster by (CZ, MSIPP) when comparing against Manning-Aguirre (which varies at MSIPP level)
    boot_am = twoway_cluster_bootstrap_capture(
        vecs["q0"],
        vecs["man"],
        w,
        y,
        cl_cz,
        cl_msc,
        budgets=budgets,
        n_boot=n_boot,
        seed=seed,
    )
    boot_ao = twoway_cluster_bootstrap_capture(
        vecs["q0"],
        vecs["ou"],
        w,
        y,
        cl_cz,
        cl_soc,
        budgets=budgets,
        n_boot=n_boot,
        seed=seed + 1000,
    )

    ord_mac = np.argsort(-vecs["man_ac"], kind="mergesort")
    ord_ou = np.argsort(-vecs["ou"], kind="mergesort")
    ord_czu = np.argsort(-vecs["czu"], kind="mergesort")
    ord_nth = np.argsort(-vecs["nth"], kind="mergesort")

    cap_rows: list[dict] = []
    for bf in budgets:
        r_q0 = boot_am[bf]["rate_a"]
        r_man = boot_am[bf]["rate_b"]
        r_mac = fast_budget_capture_presorted(vecs["man_ac"][ord_mac], w[ord_mac], y[ord_mac], bf)
        r_ou = fast_budget_capture_presorted(vecs["ou"][ord_ou], w[ord_ou], y[ord_ou], bf)
        r_czu = fast_budget_capture_presorted(vecs["czu"][ord_czu], w[ord_czu], y[ord_czu], bf)
        r_nth = fast_budget_capture_presorted(vecs["nth"][ord_nth], w[ord_nth], y[ord_nth], bf)

        cap_rows.append(
            {
                "sample": sample_name,
                "budget_frac": bf,
                "base_rate_pct": 100.0 * base_rate,
                "cap_q0_pct": 100.0 * r_q0,
                "cap_manning_pct": 100.0 * r_man,
                "cap_manning_1_minus_ac_pct": 100.0 * r_mac,
                "cap_occ_u_pct": 100.0 * r_ou,
                "cap_cz_u_pct": 100.0 * r_czu,
                "cap_neg_theta_own_pct": 100.0 * r_nth,
                "q0_minus_manning_pp": 100.0 * boot_am[bf]["diff"],
                "se_twoway_boot_pp": 100.0 * boot_am[bf]["se_twoway_boot"],
                "ci_lo_twoway_pp": 100.0 * boot_am[bf]["ci_lo_twoway"],
                "ci_hi_twoway_pp": 100.0 * boot_am[bf]["ci_hi_twoway"],
                "p_twoway_boot": boot_am[bf]["p_twoway_boot"],
                "ci_lo_cz_boot_pp": 100.0 * boot_am[bf]["ci_lo_cz_boot"],
                "ci_hi_cz_boot_pp": 100.0 * boot_am[bf]["ci_hi_cz_boot"],
                "q0_minus_occ_u_pp": 100.0 * boot_ao[bf]["diff"],
                "se_twoway_boot_ou_pp": 100.0 * boot_ao[bf]["se_twoway_boot"],
                "ci_lo_twoway_ou_pp": 100.0 * boot_ao[bf]["ci_lo_twoway"],
                "ci_hi_twoway_ou_pp": 100.0 * boot_ao[bf]["ci_hi_twoway"],
                "p_twoway_boot_ou": boot_ao[bf]["p_twoway_boot"],
            }
        )

    # Exact sample-drop waterfall for Section 3.1 transparency
    w_all_cz = float(denom.sum())
    w_e_pos = float(denom[E > 0.0].sum())
    w_matched = float(w.sum())
    meta = {
        "n_workers_cz_mapped_total": w_all_cz,
        "n_workers_e_gt_0": w_e_pos,
        "n_workers": w_matched,
        "matched_share_of_cz_mapped_pct": 100.0 * w_matched / max(w_all_cz, 1e-12),
        "n_nonreturns": float(nr.sum()),
        "n_cells": int(len(w)),
        "n_czs": n_cz_u,
        "n_socs": n_soc_u,
        "n_msipps": n_msc_u,
        "base_6m_nonreturn_pct": 100.0 * base_rate,
    }
    return reg_rows, cap_rows, meta


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    s3 = np.load(S3_DIR / "stage3_cell_outputs.npz", allow_pickle=True)
    cz_ids = [str(c) for c in s3["cz_ids"]]
    soc_codes = [str(s) for s in s3["soc_codes"]]
    E = s3["E"].astype(np.float64)
    U = s3["U"].astype(np.float64)
    V = s3["V"].astype(np.float64)
    q0_assess = 1.0 - s3["F0_6m_assess"].astype(np.float64)
    manning_soc, msc_soc = load_manning_on_782_socs(soc_codes)
    manning_ac_soc = load_manning_1_minus_ac_on_782_socs(soc_codes)

    # True 2025 LAUS CZ unemployment rate and true 2024-2025 CPS occupation unemployment rate
    cz_u = s3["u_rate_laus_cz"].astype(np.float64)
    occ_u = s3["u_soc_cps"].astype(np.float64)
    u_cell = U / np.maximum(E + U, 1e-12)
    neg_theta_own = -_safe_theta(V, U, cap=10.0)

    n_cz, n_soc = len(cz_ids), len(soc_codes)
    man_mat = np.broadcast_to(manning_soc[None, :], (n_cz, n_soc))
    man_ac_mat = np.broadcast_to(manning_ac_soc[None, :], (n_cz, n_soc))
    occ_u_mat = np.broadcast_to(occ_u[None, :], (n_cz, n_soc))
    cz_u_mat = np.broadcast_to(cz_u[:, None], (n_cz, n_soc))
    cz_idx_mat = np.broadcast_to(np.arange(n_cz)[:, None], (n_cz, n_soc))
    soc_idx_mat = np.broadcast_to(np.arange(n_soc)[None, :], (n_cz, n_soc))
    msc_mat = np.broadcast_to(msc_soc[None, :], (n_cz, n_soc))

    # Single-pass v2 parquet aggregation across ALL date, maturity, and strict-unique-CZ slices
    grids = aggregate_lightcast_endings_multi(
        cz_ids=cz_ids,
        soc_codes=soc_codes,
        E=E,
        slice_specs={
            "mature_23_25": ("2023-01", "2025-12", MATURE_OBSERVATION_BANDS, False),
            "allband_23_25": ("2023-01", "2025-12", None, False),
            "allband_25": ("2025-01", "2025-12", None, False),
            "strict_23_25": ("2023-01", "2025-12", None, True),
        },
        value_cols=(
            "all_endings",
            "no_us_return_h6",
            "positive_gap_endings",
            "posgap_no_us_return_h6",
            "posgap_no_any_return_h6",
        ),
        strict_unique_only=False,
    )

    sample_defs = [
        (
            "posgap_2023_2025_mature",
            grids["mature_23_25"]["positive_gap_endings"],
            grids["mature_23_25"]["posgap_no_us_return_h6"],
            20261201,
        ),
        (
            "posgap_2023_2025_no_any_mature",
            grids["mature_23_25"]["positive_gap_endings"],
            grids["mature_23_25"]["posgap_no_any_return_h6"],
            20261202,
        ),
        (
            "posgap_2023_2025",
            grids["allband_23_25"]["positive_gap_endings"],
            grids["allband_23_25"]["posgap_no_us_return_h6"],
            20261203,
        ),
        (
            "all_2023_2025_mature",
            grids["mature_23_25"]["all_endings"],
            grids["mature_23_25"]["no_us_return_h6"],
            20261204,
        ),
        (
            "all_2023_2025",
            grids["allband_23_25"]["all_endings"],
            grids["allband_23_25"]["no_us_return_h6"],
            20261205,
        ),
        (
            "posgap_2025",
            grids["allband_25"]["positive_gap_endings"],
            grids["allband_25"]["posgap_no_us_return_h6"],
            20261206,
        ),
        (
            "all_2025",
            grids["allband_25"]["all_endings"],
            grids["allband_25"]["no_us_return_h6"],
            20261207,
        ),
    ]

    all_regs: list[dict] = []
    all_caps: list[dict] = []
    meta_out: dict[str, dict] = {
        "lightcast_endings_source": str(_default_lightcast_endings_path().relative_to(ROOT)),
        "bootstrap_cluster_vs_manning": "twoway_cz_msipp",
        "grid_shape": {"n_cz": int(n_cz), "n_soc": int(n_soc)},
    }
    for sname, den, nr, seed in sample_defs:
        r_rows, c_rows, m_info = run_sample_evaluation(
            sample_name=sname,
            denom=den,
            nonret=nr,
            E=E,
            q0_assess=q0_assess,
            man_mat=man_mat,
            man_ac_mat=man_ac_mat,
            occ_u_mat=occ_u_mat,
            cz_u_mat=cz_u_mat,
            u_cell=u_cell,
            neg_theta_own=neg_theta_own,
            cz_idx_mat=cz_idx_mat,
            soc_idx_mat=soc_idx_mat,
            msc_mat=msc_mat,
            seed=seed,
            n_boot=500,
        )
        all_regs.extend(r_rows)
        all_caps.extend(c_rows)
        meta_out[sname] = m_info

    # Sensitivity 1: restrict city lookup strictly to 100%-unique Census CZs (from single-pass grids)
    strict_regs, strict_caps, strict_meta = run_sample_evaluation(
        sample_name="posgap_2023_2025_strict_unique_cz",
        denom=grids["strict_23_25"]["positive_gap_endings"],
        nonret=grids["strict_23_25"]["posgap_no_us_return_h6"],
        E=E,
        q0_assess=q0_assess,
        man_mat=man_mat,
        man_ac_mat=man_ac_mat,
        occ_u_mat=occ_u_mat,
        cz_u_mat=cz_u_mat,
        u_cell=u_cell,
        neg_theta_own=neg_theta_own,
        cz_idx_mat=cz_idx_mat,
        soc_idx_mat=soc_idx_mat,
        msc_mat=msc_mat,
        seed=20261208,
        n_boot=500,
    )
    meta_out["posgap_2023_2025_strict_unique_cz"] = {
        **strict_meta,
        "regressions": strict_regs,
        "budget_capture": strict_caps,
    }

    # Sensitivity 2 (A9): strictly pre-2023 (2022-lagged LAUS) local slack check on 2023-2025 outcomes
    q0_assess_laus2022 = 1.0 - s3["F0_6m_assess_laus2022"].astype(np.float64)
    cz_u_2022 = s3["u_rate_laus_cz_2022"].astype(np.float64)
    U_2022 = s3["U_laus2022"].astype(np.float64)
    u_cell_2022 = U_2022 / np.maximum(E + U_2022, 1e-12)
    neg_theta_own_2022 = -_safe_theta(V, U_2022, cap=10.0)
    cz_u_2022_mat = np.broadcast_to(cz_u_2022[:, None], (n_cz, n_soc))

    for sname_22, slice_key, seed_22 in [
        ("posgap_2023_2025_laus2022", "allband_23_25", 20261209),
        ("posgap_2023_2025_mature_laus2022", "mature_23_25", 20261210),
    ]:
        r22, c22, m22 = run_sample_evaluation(
            sample_name=sname_22,
            denom=grids[slice_key]["positive_gap_endings"],
            nonret=grids[slice_key]["posgap_no_us_return_h6"],
            E=E,
            q0_assess=q0_assess_laus2022,
            man_mat=man_mat,
            man_ac_mat=man_ac_mat,
            occ_u_mat=occ_u_mat,
            cz_u_mat=cz_u_2022_mat,
            u_cell=u_cell_2022,
            neg_theta_own=neg_theta_own_2022,
            cz_idx_mat=cz_idx_mat,
            soc_idx_mat=soc_idx_mat,
            msc_mat=msc_mat,
            seed=seed_22,
            n_boot=500,
        )
        all_regs.extend(r22)
        all_caps.extend(c22)
        meta_out[sname_22] = m22

    reg_df = pd.DataFrame(all_regs)
    cap_df = pd.DataFrame(all_caps)
    reg_df.to_csv(OUT_DIR / "lightcast_2023_2025_validation_regressions.csv", index=False)
    cap_df.to_csv(OUT_DIR / "lightcast_2023_2025_budget_capture.csv", index=False)
    (OUT_DIR / "lightcast_2023_2025_validation_receipt.json").write_text(json.dumps(meta_out, indent=2))

    print("Saved 2023-2025 Lightcast validation outputs.")
    for sname, _, _, _ in sample_defs:
        print(f"\n=== {sname} ({meta_out[sname]}) ===")
        print(
            reg_df[reg_df["sample"] == sname][
                [
                    "spec",
                    "predictor",
                    "beta_pp",
                    "se_twoway_cz_soc_pp",
                    "p_twoway_cz_soc",
                    "se_twoway_cz_msipp_pp",
                    "se_cz_only_pp",
                ]
            ].to_string(index=False)
        )
        print(
            cap_df[(cap_df["sample"] == sname) & (cap_df["budget_frac"].isin([0.10, 0.20, 0.30]))][
                [
                    "budget_frac",
                    "cap_q0_pct",
                    "cap_manning_pct",
                    "cap_occ_u_pct",
                    "cap_cz_u_pct",
                    "q0_minus_manning_pp",
                    "ci_lo_twoway_pp",
                    "ci_hi_twoway_pp",
                    "p_twoway_boot",
                ]
            ].to_string(index=False)
        )


if __name__ == "__main__":
    main()
