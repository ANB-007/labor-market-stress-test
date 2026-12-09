"""Standalone, non-destructive referee robustness and appendix completion suite.

Reads existing audited inputs from outputs/lmss/ and writes
strictly to outputs/lmss/referee_checks/ so it never collides
with any concurrent pipeline run or manuscript edits.

Produces:
  1. Horse-race validation vs simple LAUS/CPS unemployment and own-cell tightness
     (Held-out 2025 Lightcast separations from economy_wide_city_flows_20261202_v2
     with two-way CGM cluster SEs and 500-draw two-way cluster bootstrap capture;
     Jan 2026 CPS DWS outcome validation retired per standing rule 2026-12-07) +
     explicit u0 vs AI-shock decomposition.
  2. Table A2 (tab:app_stage2_comp): Comparative performance of alternative transition
     models on held-out 2025 transitions + PPML fitted parameter table.
  3. Table A1 (tab:app_realization_sens): Stage 1 realization-curve functional-form
     and slope sensitivity at N_US = 1.5M (linear, logistic grid, power-law, quartile/
     decile cutoffs) with exact root calibration and equal-CZ-headcount controls.
  4. Table A3 additions: Two-sided GE bracket (endogenous DMP free-entry vacancy
     response and cross-CZ migration bounds) plus Stage 3 routed-theta0,
     continuous-tau, JOLTS vacancy-cap (1.5x, 3.0x), and spatial vacancy-blend
     (100/0, 50/50) sensitivities at N_US = 1.5M, beta = 4 with employment-weighted
     CZ Spearman correlations.
  5. System-wide WIOA redirection crowding-feedback equilibrium check across
     all commuting zones at N_US = 1.5M, beta = 4 (uptake shares 0% to 100%).

Inputs:
  - outputs/lmss/stage1/stage1_arrays.npz
  - outputs/lmss/stage2/stage2_routes.npz
  - outputs/lmss/stage3/stage3_cell_outputs.npz
  - outputs/lmss/stage3/stage3_receipt.json
  - outputs/foundation/crosswalks/route_economic_covariates.csv
  - raw_data/lightcast/releases/economy_wide_city_flows_20261202_v2/city_monthly_endings.parquet
  - outputs/stress_test/cohort/cohort_2025_v4_collision/routes/

Outputs (under outputs/lmss/referee_checks/):
  - lightcast_2025_horserace_regressions.csv
  - lightcast_2025_horserace_budget_capture.csv
  - table_a3_transition_model_comparison_2025.csv
  - ppml_economic_fe_coefficients.csv
  - table_a5_realization_curve_sensitivity.csv
  - table_a4_ge_bracket_additions.csv
  - wioa_redirection_equilibrium.csv
  - referee_checks_receipt.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.lmss.paths import (
    OUT_ROOT,
    resolve_crosswalk,
    resolve_route_file,
)
from src.lmss.stage2_transitions import (
    accumulate_transition_counts,
    eb_shrink,
    score_transition_matrix,
)
from src.lmss.stage3_absorption import (
    _fast_pow,
    _safe_theta,
    calibrate_dmp_mu,
    evaluate_conserved_annual,
    evaluate_dmp_shock,
)
from src.lmss.stage4_validation_and_manning import (
    aggregate_lightcast_endings_to_grid,
    budget_overlap,
    load_manning_on_782_socs,
    twoway_cluster_bootstrap_capture,
    weighted_spearman,
    weighted_zscore,
    wls_twoway_cluster_se,
)

S1_DIR = OUT_ROOT / "stage1"
S2_DIR = OUT_ROOT / "stage2"
S3_DIR = OUT_ROOT / "stage3"
OUT_DIR = OUT_ROOT / "referee_checks"


def solve_logistic_inflows(
    E: np.ndarray, a_soc: np.ndarray, target_X: float, beta: float
) -> tuple[np.ndarray, float]:
    """Solve alpha via Brent's method so sum(L * a * sigma(alpha + beta * a)) = target_X."""
    D_soc = (E.sum(axis=0)) * a_soc
    assert float(D_soc.sum()) > target_X, "Total exposed stock below target_X"

    def resid(alpha: float) -> float:
        r = 1.0 / (1.0 + np.exp(-(alpha + beta * a_soc)))
        return float(np.sum(D_soc * r) - target_X)

    alpha_star = float(brentq(resid, -40.0, 40.0, xtol=1e-12, rtol=1e-12))
    r_soc = 1.0 / (1.0 + np.exp(-(alpha_star + beta * a_soc)))
    N_cell = E * (a_soc * r_soc)[None, :]
    err = abs(float(N_cell.sum()) - target_X)
    assert err < 1e-5, f"Mass conservation error {err}"
    return N_cell, alpha_star


def solve_power_inflows(
    E: np.ndarray, a_soc: np.ndarray, target_X: float, power: float
) -> tuple[np.ndarray, float]:
    """Solve scale c via Brent so sum(L * a * min(c * a^power, 1)) = target_X."""
    D_soc = (E.sum(axis=0)) * a_soc
    pos = a_soc > 0

    def resid(log_c: float) -> float:
        c = np.exp(log_c)
        r = np.where(pos, np.minimum(c * np.power(np.maximum(a_soc, 0.0), power), 1.0), 0.0)
        return float(np.sum(D_soc * r) - target_X)

    log_c_star = float(brentq(resid, -30.0, 30.0, xtol=1e-12, rtol=1e-12))
    c_star = float(np.exp(log_c_star))
    r_soc = np.where(pos, np.minimum(c_star * np.power(np.maximum(a_soc, 0.0), power), 1.0), 0.0)
    N_cell = E * (a_soc * r_soc)[None, :]
    err = abs(float(N_cell.sum()) - target_X)
    assert err < 1e-5, f"Power mass conservation error {err}"
    return N_cell, c_star


def solve_threshold_inflows(
    E: np.ndarray, a_soc: np.ndarray, target_X: float, emp_quantile: float
) -> tuple[np.ndarray, float, float]:
    """Hard exposure threshold: displace uniformly (proportional to L*a) only in
    occupations at or above employment-weighted exposure quantile emp_quantile."""
    E_soc = E.sum(axis=0)
    order = np.argsort(a_soc)
    cum_e = np.cumsum(E_soc[order]) / max(float(E_soc.sum()), 1.0)
    cutoff_idx = int(np.searchsorted(cum_e, emp_quantile))
    cutoff = float(a_soc[order[min(cutoff_idx, len(a_soc) - 1)]])
    elig = a_soc >= cutoff
    D_elig = float(np.sum(E_soc[elig] * a_soc[elig]))
    assert D_elig > target_X, f"Eligible exposed stock {D_elig} below {target_X}"
    r_flat = target_X / D_elig
    assert r_flat <= 1.0
    r_soc = np.where(elig, r_flat, 0.0)
    N_cell = E * (a_soc * r_soc)[None, :]
    err = abs(float(N_cell.sum()) - target_X)
    assert err < 1e-5, f"Threshold mass conservation error {err}"
    return N_cell, cutoff, r_flat


def build_equal_cz_control(E: np.ndarray, N_ai: np.ndarray) -> np.ndarray:
    """Exact equal-CZ-headcount general downturn control matching N_ai's CZ totals."""
    N_cz = N_ai.sum(axis=1, keepdims=True)
    E_cz = E.sum(axis=1, keepdims=True)
    return np.divide(E, E_cz, out=np.zeros_like(E), where=E_cz > 0) * N_cz


def evaluate_dmp_endogenous_vacancies(
    U: np.ndarray,
    V: np.ndarray,
    N: np.ndarray,
    P: np.ndarray,
    alpha: float,
    mu: float,
    tau: float,
    eps_v: float,
    a_soc: np.ndarray,
    scale_by_unexposed: bool = True,
    exposed_freeze_coeff: float = 0.0,
    cap: float = 10.0,
) -> dict[str, np.ndarray]:
    """DMP hat-algebra with endogenous free-entry vacancy response:
        V1/V0 = (1 - exposed_freeze_coeff * E_d) * ((UP + tau*A) / UP)^(eps_v * w_d),
    where w_d = (1 - E_d) if scale_by_unexposed else 1.0,
    renormalizing transition weights onto locally positive-vacancy destinations."""
    support_mask = (V > 1e-12).astype(np.float64)
    Z_sup = support_mask @ P.T
    U_eff = np.divide(U, Z_sup, out=np.zeros_like(U), where=Z_sup > 1e-12)
    N_eff = np.divide(N, Z_sup, out=np.zeros_like(N), where=Z_sup > 1e-12)
    UP = (U_eff @ P) * support_mask
    A = (N_eff @ P) * support_mask
    p_exp = 1.0 - alpha
    th0 = _safe_theta(V, U, cap=cap)
    h0_dest = mu * _fast_pow(th0, p_exp)

    w_d = (1.0 - a_soc)[None, :] if scale_by_unexposed else np.ones((1, P.shape[0]), dtype=np.float64)
    vm_exog = (1.0 - exposed_freeze_coeff * a_soc)[None, :]
    eff_exp = 1.0 - eps_v * w_d  # in (0, 1], preserves monotonicity

    crowd1 = np.divide(UP, UP + tau * A, out=np.ones_like(UP), where=(UP + tau * A) > 1e-12)
    th1 = th0 * vm_exog * np.power(crowd1, eff_exp)
    h1_dest = mu * _fast_pow(th1, p_exp)

    H0 = np.divide((h0_dest * support_mask) @ P.T, Z_sup, out=np.zeros_like(Z_sup), where=Z_sup > 1e-12)
    H1 = np.divide((h1_dest * support_mask) @ P.T, Z_sup, out=np.zeros_like(Z_sup), where=Z_sup > 1e-12)

    H_solo = H0.copy()
    active_o = np.where(N.sum(axis=0) > 0)[0]
    for o in active_o:
        p_o = P[o]
        d_mask = p_o > 1e-4
        p_sub = p_o[d_mask]
        sup_sub = support_mask[:, d_mask]
        UP_sub = UP[:, d_mask]
        a_sub = (tau * N_eff[:, o : o + 1]) * p_sub[None, :] * sup_sub
        crowd_s = np.divide(UP_sub, UP_sub + a_sub, out=np.ones_like(UP_sub), where=(UP_sub + a_sub) > 1e-12)
        th_s = th0[:, d_mask] * vm_exog[:, d_mask] * np.power(crowd_s, eff_exp[:, d_mask])
        delta_h = ((mu * _fast_pow(th_s, p_exp) - h0_dest[:, d_mask]) * sup_sub) @ p_sub
        H_solo[:, o] = H0[:, o] + np.divide(delta_h, Z_sup[:, o], out=np.zeros_like(delta_h), where=Z_sup[:, o] > 1e-12)

    assert float(np.max(H1 - H0)) <= 1e-10
    assert float(np.max(H_solo - H0)) <= 1e-10
    assert float(np.max(H1 - H_solo)) <= 1e-6

    return {
        "F0_6m": 1.0 - np.exp(-6.0 * H0),
        "F_solo_6m": 1.0 - np.exp(-6.0 * H_solo),
        "F_joint_6m": 1.0 - np.exp(-6.0 * H1),
    }


def run_module1_horserace_and_decomposition(
    cz_ids: list[str],
    soc_codes: list[str],
    E: np.ndarray,
    U: np.ndarray,
    V: np.ndarray,
    u_rate_laus_cz: np.ndarray,
    u_soc_cps: np.ndarray,
    N_1500k: np.ndarray,
    q0_assess: np.ndarray,
    q0_deploy: np.ndarray,
    q_solo_1500k: np.ndarray,
    q_joint_1500k: np.ndarray,
    a_clean: np.ndarray,
    P_deploy: np.ndarray,
    mu_primary: float,
    tau: float,
) -> dict:
    """Module 1: Horse-race vs simple LAUS/CPS unemployment & own-cell tightness
    on held-out 2025 Lightcast separations, plus explicit u0 vs AI-shock decomposition
    (Jan 2026 CPS DWS outcome validation retired per standing rule 2026-12-07)."""
    print("\n=== MODULE 1: Horse-Race Validation & u0-vs-AI-Shock Decomposition ===")
    manning_soc, msc_soc = load_manning_on_782_socs(soc_codes)

    u_cell = U / np.maximum(E + U, 1e-12)
    theta_own = _safe_theta(V, U, cap=10.0)
    neg_theta_own = -theta_own
    occ_u = u_soc_cps.astype(np.float64)
    cz_u = u_rate_laus_cz.astype(np.float64)
    add_u = cz_u[:, None] + occ_u[None, :]

    # 1B. Held-out 2025 Lightcast separations (v2 release, proportional local-E 25-1099)
    lc_grid = aggregate_lightcast_endings_to_grid(
        cz_ids=cz_ids,
        soc_codes=soc_codes,
        E=E,
        ym_min="2025-01",
        ym_max="2025-12",
        value_cols=("all_endings", "no_us_return_h6"),
    )
    tot_all = lc_grid["all_endings"]
    nonret_all = lc_grid["no_us_return_h6"]
    assert np.all(nonret_all >= -1e-12), "Negative non-return count in Lightcast v2 grid"
    assert np.all(nonret_all <= tot_all + 1e-9), (
        f"no_us_return_h6 exceeded all_endings: max diff={float(np.max(nonret_all - tot_all))}"
    )

    n_cz, n_soc = len(cz_ids), len(soc_codes)
    man_mat = np.broadcast_to(manning_soc[None, :], (n_cz, n_soc))
    occ_u_mat = np.broadcast_to(occ_u[None, :], (n_cz, n_soc))
    cz_u_mat = np.broadcast_to(cz_u[:, None], (n_cz, n_soc))
    cz_idx_mat = np.broadcast_to(np.arange(n_cz)[:, None], (n_cz, n_soc))
    soc_idx_mat = np.broadcast_to(np.arange(n_soc)[None, :], (n_cz, n_soc))
    msc_mat = np.broadcast_to(msc_soc[None, :], (n_cz, n_soc))

    mask = (tot_all > 0) & np.isfinite(man_mat) & (E > 0)
    wl = tot_all[mask]
    yl = nonret_all[mask] / wl
    assert float(yl.min()) >= -1e-12 and float(yl.max()) <= 1.0 + 1e-9, (
        f"Lightcast non-return rate outside [0, 1]: [{yl.min()}, {yl.max()}]"
    )
    cl_cz = cz_idx_mat[mask]
    cl_soc = soc_idx_mat[mask]
    cl_msc = msc_mat[mask]
    n_unique_soc_lc = int(len(np.unique(cl_soc)))
    fe_dof_lc = max(n_unique_soc_lc - 1, 0)

    vecs = {
        "q0": q0_assess[mask],
        "man": man_mat[mask],
        "uc": u_cell[mask],
        "ou": occ_u_mat[mask],
        "czu": cz_u_mat[mask],
        "add_u": add_u[mask],
        "nth": neg_theta_own[mask],
    }
    zl = {k: weighted_zscore(v, wl) for k, v in vecs.items()}

    # Within-occupation FE demeaning for q0, nth, czu, uc
    df_fe = pd.DataFrame({"soc": cl_soc, "w": wl, "y": yl, "q0": vecs["q0"], "nth": vecs["nth"], "czu": vecs["czu"], "uc": vecs["uc"]})
    for col in ["y", "q0", "nth", "czu", "uc"]:
        df_fe[f"w_{col}"] = df_fe["w"] * df_fe[col]
    sm = df_fe.groupby("soc", as_index=False)[["w", "w_y", "w_q0", "w_nth", "w_czu", "w_uc"]].sum()
    for col in ["y", "q0", "nth", "czu", "uc"]:
        sm[f"m_{col}"] = sm[f"w_{col}"] / sm["w"]
    df_fe = df_fe.merge(sm[["soc", "m_y", "m_q0", "m_nth", "m_czu", "m_uc"]], on="soc", how="left", validate="m:1")
    y_dm = (df_fe["y"] - df_fe["m_y"]).values
    z_dm = {col: weighted_zscore((df_fe[col] - df_fe[f"m_{col}"]).values, wl) for col in ["q0", "nth", "czu", "uc"]}

    # Spec tuples: (name, y_vec, terms, cl2_arr, cl2_label, absorbed_fe)
    lc_specs = [
        ("solo_q0", yl, [("q0", zl["q0"])], cl_soc, "CZ_SOC", 0),
        ("solo_manning", yl, [("manning", zl["man"])], cl_msc, "CZ_MSIPP", 0),
        ("solo_occ_u", yl, [("occ_u", zl["ou"])], cl_soc, "CZ_SOC", 0),
        ("solo_cz_u", yl, [("cz_u", zl["czu"])], cl_soc, "CZ_SOC", 0),
        ("solo_add_u", yl, [("cz_u_plus_occ_u", zl["add_u"])], cl_soc, "CZ_SOC", 0),
        ("solo_u_cell", yl, [("u_cell", zl["uc"])], cl_soc, "CZ_SOC", 0),
        ("solo_neg_theta_own", yl, [("neg_theta_own", zl["nth"])], cl_soc, "CZ_SOC", 0),
        ("horse_q0_vs_manning", yl, [("q0", zl["q0"]), ("manning", zl["man"])], cl_msc, "CZ_MSIPP", 0),
        ("horse_q0_vs_occ_u_cz_u_u_cell", yl, [("q0", zl["q0"]), ("occ_u", zl["ou"]), ("cz_u", zl["czu"]), ("u_cell", zl["uc"])], cl_soc, "CZ_SOC", 0),
        ("horse_q0_vs_neg_theta_own", yl, [("q0", zl["q0"]), ("neg_theta_own", zl["nth"])], cl_soc, "CZ_SOC", 0),
        ("within_occ_FE_q0_vs_neg_theta_own", y_dm, [("q0_within_occ", z_dm["q0"]), ("neg_theta_own_within_occ", z_dm["nth"])], cl_soc, "CZ_SOC", fe_dof_lc),
        ("within_occ_FE_q0_vs_u_cell", y_dm, [("q0_within_occ", z_dm["q0"]), ("u_cell_within_occ", z_dm["uc"])], cl_soc, "CZ_SOC", fe_dof_lc),
    ]
    lc_rows = []
    for sname, yv, terms, cl2_arr, cl2_lbl, abs_fe in lc_specs:
        X = np.column_stack([np.ones(len(yv))] + [t[1] for t in terms])
        tw = wls_twoway_cluster_se(X, yv, wl, cl_cz, cl2_arr, absorbed_fe=abs_fe)
        for idx, (tname, _) in enumerate(terms, 1):
            lc_rows.append(
                {
                    "spec": sname,
                    "predictor": tname,
                    "cluster_dims": cl2_lbl,
                    "n_cl1": int(tw["n_g1"]),
                    "n_cl2": int(tw["n_g2"]),
                    "absorbed_fe": int(abs_fe),
                    "df_t": int(tw["df_twoway"]),
                    "beta_pp": 100.0 * float(tw["beta"][idx]),
                    "se_twoway_pp": 100.0 * float(tw["se_twoway"][idx]),
                    "p_twoway": float(tw["p_twoway"][idx]),
                    "se_cz_cluster_pp": 100.0 * float(tw["se_g1"][idx]),
                    "p_cz_cluster": float(tw["p_g1"][idx]),
                }
            )
    lc_hr_df = pd.DataFrame(lc_rows)
    lc_hr_df.to_csv(OUT_DIR / "lightcast_2025_horserace_regressions.csv", index=False)

    # Lightcast budget capture with Stage 4 500-draw two-way pigeonhole cluster bootstrap
    lc_budgets = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
    lc_competitors = ["man", "ou", "czu", "add_u", "uc", "nth"]
    boot_results: dict[str, dict[float, dict[str, float]]] = {}
    for c_i, col in enumerate(lc_competitors):
        cl2_boot = cl_msc if col == "man" else cl_soc
        boot_results[col] = twoway_cluster_bootstrap_capture(
            score_a=vecs["q0"],
            score_b=vecs[col],
            w=wl,
            y=yl,
            cl_cz=cl_cz,
            cl_soc=cl2_boot,
            budgets=lc_budgets,
            n_boot=500,
            seed=20261125 + c_i,
        )
    lc_cap_rows = []
    for bf in lc_budgets:
        row: dict[str, float] = {
            "budget_frac": bf,
            "cap_q0": 100.0 * float(boot_results["man"][bf]["rate_a"]),
        }
        for col in lc_competitors:
            st_d = boot_results[col][bf]
            row[f"cap_{col}"] = 100.0 * float(st_d["rate_b"])
            row[f"q0_minus_{col}_pp"] = 100.0 * float(st_d["diff"])
            row[f"q0_minus_{col}_se_boot_pp"] = 100.0 * float(st_d["se_twoway_boot"])
            row[f"q0_minus_{col}_ci95_lo_pp"] = 100.0 * float(st_d["ci_lo_twoway"])
            row[f"q0_minus_{col}_ci95_hi_pp"] = 100.0 * float(st_d["ci_hi_twoway"])
            row[f"q0_minus_{col}_p_boot"] = float(st_d["p_twoway_boot"])
        lc_cap_rows.append(row)
    lc_cap_df = pd.DataFrame(lc_cap_rows)
    lc_cap_df.to_csv(OUT_DIR / "lightcast_2025_horserace_budget_capture.csv", index=False)

    # 1C. Explicit u0 (baseline slack) vs u_joint (AI shock) decomposition
    m_all = E > 0
    m_mat = (E > 0) & np.isfinite(man_mat)
    m_ent = N_1500k > 0
    m_ent_mat = (N_1500k > 0) & np.isfinite(man_mat)

    # Also compute 3.0M severe shock and vacancy-contraction V1 = V0*(1 - E_d) at 1.5M
    N_3000k, _ = solve_logistic_inflows(E, a_clean, 3_000_000.0, 4.0)
    res_3000k = evaluate_dmp_shock(U, V, N_3000k, P_deploy, 0.5, mu_primary, tau, cap=10.0, compute_solo=False)
    q_joint_3000k = 1.0 - res_3000k["F_joint_6m"]

    res_vfreeze = evaluate_dmp_shock(
        U, V, N_1500k, P_deploy, 0.5, mu_primary, tau, cap=10.0, vac_multiplier_dest=(1.0 - a_clean), compute_solo=False
    )
    q_joint_vfreeze = 1.0 - res_vfreeze["F_joint_6m"]

    decomp = {
        "spearman_q0_vs_qjoint_1500k_all_E": float(stats.spearmanr(q0_deploy[m_all], q_joint_1500k[m_all]).statistic),
        "spearman_q0_vs_qjoint_1500k_entrants": float(stats.spearmanr(q0_deploy[m_ent], q_joint_1500k[m_ent]).statistic),
        "spearman_q0_vs_u_cell_all_E": float(stats.spearmanr(q0_deploy[m_all], u_cell[m_all]).statistic),
        "shift_20pct_q0_vs_manning_matched_E": float(1.0 - budget_overlap(q0_deploy[m_mat], man_mat[m_mat], E[m_mat], 0.20)),
        "shift_20pct_qjoint_vs_manning_matched_E": float(1.0 - budget_overlap(q_joint_1500k[m_mat], man_mat[m_mat], E[m_mat], 0.20)),
        "shift_20pct_q0_vs_qjoint_1500k_all_E": float(1.0 - budget_overlap(q0_deploy[m_all], q_joint_1500k[m_all], E[m_all], 0.20)),
        "shift_20pct_q0_vs_qjoint_1500k_entrants": float(1.0 - budget_overlap(q0_deploy[m_ent], q_joint_1500k[m_ent], N_1500k[m_ent], 0.20)),
        "shift_20pct_q0_vs_qjoint_3000k_entrants": float(1.0 - budget_overlap(q0_deploy[N_3000k > 0], q_joint_3000k[N_3000k > 0], N_3000k[N_3000k > 0], 0.20)),
        "shift_20pct_q0_vs_qjoint_vfreeze_entrants": float(1.0 - budget_overlap(q0_deploy[m_ent], q_joint_vfreeze[m_ent], N_1500k[m_ent], 0.20)),
        "shift_20pct_qjoint_vs_manning_entrants": float(1.0 - budget_overlap(q_joint_1500k[m_ent_mat], man_mat[m_ent_mat], N_1500k[m_ent_mat], 0.20)),
    }
    lc_meta = {
        "parquet_release": "economy_wide_city_flows_20261202_v2",
        "multi_target_25_1099_rule": "proportional_local_E_with_bridge_fallback",
        "zero_silent_clipping_verified": True,
        "n_cells": int(len(wl)),
        "n_cz": int(len(np.unique(cl_cz))),
        "n_soc": n_unique_soc_lc,
        "n_msipp": int(len(np.unique(cl_msc))),
        "total_2025_endings": float(wl.sum()),
        "total_2025_6m_nonreturns": float(nonret_all[mask].sum()),
        "base_6m_nonreturn_rate": float(np.average(yl, weights=wl)),
        "bootstrap_draws": 500,
    }
    print("\n--- Lightcast 2025 Horse Race (Two-Way CGM Cluster SE) ---")
    print(lc_hr_df.to_string(index=False))
    print("\n--- u0 vs AI-Shock Decomposition ---")
    for k, v in decomp.items():
        print(f"  {k}: {v:.4f}")
    return {
        "cps_dws_outcome_validation_retired": True,
        "lightcast_meta": lc_meta,
        "lightcast_horserace": lc_hr_df.to_dict("records"),
        "lightcast_budget_capture": lc_cap_df.to_dict("records"),
        "u0_vs_shock_decomposition": decomp,
    }


def run_module2_table_a3_and_ppml_params(soc_codes: list[str]) -> dict:
    """Module 2: Populate Appendix Table A3 (alternative transition models on held-out 2025)
    and export PPML fitted parameter summary."""
    print("\n=== MODULE 2: Table A3 Comparative Transition Models (Held-Out 2025) ===")
    s2 = np.load(S2_DIR / "stage2_routes.npz", allow_pickle=True)
    assert [str(s) for s in s2["soc_codes"]] == soc_codes

    P_eb = s2["P_eb_assess_2010_2022"].astype(np.float64)
    P_ppml = s2["P_ppml_assess_2010_2022"].astype(np.float64)
    P_gap = s2["P_gap_assess_pre2025"].astype(np.float64)

    # Uses stage2_transitions.accumulate_transition_counts, which preserves
    # same-source multi-target bridge rows (25-1099 -> 25-1099) on the diagonal.
    counts = accumulate_transition_counts(soc_codes)
    c_train = counts["2010_2022"]
    c_2025 = counts["2025"]

    # Raw unshrunk empirical counts (kappa = 0): for any zero-outflow origin, uniform fallback
    row_tot = c_train.sum(axis=1, keepdims=True)
    n_soc = len(soc_codes)
    P_raw = np.divide(c_train, row_tot, out=np.full((n_soc, n_soc), 1.0 / n_soc), where=row_tot > 0)
    P_raw = P_raw / P_raw.sum(axis=1, keepdims=True)
    # Light-shrinkage reference (kappa = 50)
    P_eb50 = eb_shrink(c_train, P_ppml, 50.0)
    # Uniform-Laplace minimal smoothing on raw counts (eps = 1e-3 per pair) for finite log-loss reference
    P_raw_lap = (c_train + 1e-3 / n_soc) / (row_tot + 1e-3)
    P_raw_lap = P_raw_lap / P_raw_lap.sum(axis=1, keepdims=True)

    # Load frozen 2010-2022 candidate matrices
    def load_cand(fname: str) -> np.ndarray:
        d = np.load(resolve_route_file(fname), allow_pickle=True)
        assert [str(s) for s in d["soc_codes"]] == soc_codes, f"SOC mismatch in {fname}"
        P = d["national_matrix"].astype(np.float64)
        P = P / P.sum(axis=1, keepdims=True)
        return P

    P_hurdle = load_cand("candidate_andrew_hurdle_economics_major_groups.npz")
    P_onet4 = load_cand("candidate_ppml_four_domains_fe.npz")
    P_ppml_mg = load_cand("candidate_ppml_explicit_economics_major_groups.npz")
    P_dws_nt = load_cand("candidate_non_trivial_actual_family_historical_refit.npz")

    models = [
        ("Lightcast Empirical Bayes (kappa=500, primary)", P_eb),
        ("Gap-Return Empirical Bayes (kappa=500, pre-2025)", P_gap),
        ("Lightcast Empirical Bayes (kappa=50, light shrink)", P_eb50),
        ("Raw unshrunk empirical counts (kappa=0)", P_raw),
        ("Raw empirical counts + tiny Laplace (eps=1e-3)", P_raw_lap),
        ("Structural Economic Prior (PPML + occ FE)", P_ppml),
        ("O*NET 4-domain similarity + occ FE (no wage/ed)", P_onet4),
        ("PPML explicit economics + major-group FE", P_ppml_mg),
        ("Hurdle NB2 economic model (major-group FE)", P_hurdle),
        ("Historical DWS routing baseline (NT refit)", P_dws_nt),
    ]
    rows = []
    for label, P in models:
        sc = score_transition_matrix(P, c_2025)
        zero_support_share = float(np.sum(c_2025[P <= 1e-12]) / c_2025.sum())
        rows.append(
            {
                "model": label,
                "n_eval_moves": int(round(sc["n_eval_moves"])),
                "log_loss": sc["log_loss"],
                "brier": sc["brier"],
                "top5_pct": 100.0 * sc["top5_coverage"],
                "top10_pct": 100.0 * sc["top10_coverage"],
                "cross_top5_pct": 100.0 * sc["cross_soc_top5_coverage"],
                "zero_prob_eval_move_share_pct": 100.0 * zero_support_share,
            }
        )
    comp_df = pd.DataFrame(rows)
    comp_df.to_csv(OUT_DIR / "table_a3_transition_model_comparison_2025.csv", index=False)
    print(comp_df.to_string(index=False))

    # Export clean PPML economic parameter summary
    ec = pd.read_csv(resolve_route_file("economic_coefficients.csv"))
    ec_pri = ec[ec["candidate_id"] == "ppml_four_domains_economic_fe"].copy()
    ec_pri.to_csv(OUT_DIR / "ppml_economic_fe_coefficients.csv", index=False)
    return {
        "table_a3": comp_df.to_dict("records"),
        "ppml_coefficients": ec_pri[["feature_id", "coefficient"]].to_dict("records"),
    }


def run_module3_table_a5_realization_sensitivity(
    E: np.ndarray,
    U: np.ndarray,
    V: np.ndarray,
    K_net: np.ndarray,
    a_clean: np.ndarray,
    P_deploy: np.ndarray,
    mu_primary: float,
    tau: float,
) -> dict:
    """Module 3: Populate Appendix Table A5 (realization-curve slope and functional-form
    sensitivity at N_US = 1.5M) with exact root calibration and equal-CZ controls."""
    print("\n=== MODULE 3: Table A5 Realization-Curve Sensitivity (N_US = 1.5M) ===")
    target_X = 1_500_000.0

    # Primary reference CZ-level u_joint for true employment/entrant-weighted Spearman rank stability
    N_pri, alpha_pri = solve_logistic_inflows(E, a_clean, target_X, 4.0)
    res_pri = evaluate_dmp_shock(U, V, N_pri, P_deploy, 0.5, mu_primary, tau, cap=10.0, compute_solo=True)
    w_cz_E = E.sum(axis=1)
    w_cz_N_pri = N_pri.sum(axis=1)
    u_cz_pri = np.sum(E * (1.0 - res_pri["F_joint_6m"]), axis=1) / np.maximum(w_cz_E, 1.0)
    u_cz_pri_ent = np.sum(N_pri * (1.0 - res_pri["F_joint_6m"]), axis=1) / np.maximum(w_cz_N_pri, 1.0)

    specs: list[tuple[str, np.ndarray, str]] = []
    for beta in [0.0, 2.0, 4.0, 8.0, 12.0]:
        N_m, a_star = solve_logistic_inflows(E, a_clean, target_X, beta)
        lbl = f"Logistic (beta={int(beta)})" + (" [primary]" if beta == 4.0 else "")
        specs.append((lbl, N_m, f"alpha={a_star:.4f}"))

    for pwr, plbl in [(1.0, "Power-law quadratic (r ~ E, N ~ L*E^2)"), (2.0, "Power-law cubic (r ~ E^2, N ~ L*E^3)")]:
        N_m, c_star = solve_power_inflows(E, a_clean, target_X, pwr)
        specs.append((plbl, N_m, f"c={c_star:.4f}"))

    for q_cut, qlbl in [
        (0.75, "Top-quartile exposure threshold (E >= p75)"),
        (0.90, "Top-decile exposure threshold (E >= p90)"),
    ]:
        N_m, cut_v, r_fl = solve_threshold_inflows(E, a_clean, target_X, q_cut)
        specs.append((qlbl, N_m, f"E>={cut_v:.4f}, r={r_fl:.4f}"))

    rows = []
    for label, N_m, note in specs:
        dmp = evaluate_dmp_shock(U, V, N_m, P_deploy, 0.5, mu_primary, tau, cap=10.0, compute_solo=True)
        cons = evaluate_conserved_annual(K_net, N_m, P_deploy)

        # Equal-CZ-headcount control matched to this specification's CZ totals
        N_ctrl = build_equal_cz_control(E, N_m)
        dmp_ctrl = evaluate_dmp_shock(U, V, N_ctrl, P_deploy, 0.5, mu_primary, tau, cap=10.0, compute_solo=False)

        f0 = float(np.sum(N_m * dmp["F0_6m"]) / target_X)
        fs = float(np.sum(N_m * dmp["F_solo_6m"]) / target_X)
        fj = float(np.sum(N_m * dmp["F_joint_6m"]) / target_X)
        tot_drop = f0 - fj
        sh_drop = fs - fj
        sh_pct = 100.0 * sh_drop / max(tot_drop, 1e-12)

        f0_c = float(np.sum(N_ctrl * dmp_ctrl["F0_6m"]) / target_X)
        fj_c = float(np.sum(N_ctrl * dmp_ctrl["F_joint_6m"]) / target_X)
        ctrl_drop = f0_c - fj_c
        ai_ctrl_ratio = tot_drop / max(ctrl_drop, 1e-12)

        u_cz = np.sum(E * (1.0 - dmp["F_joint_6m"]), axis=1) / np.maximum(w_cz_E, 1.0)
        cz_rho_emp = float(weighted_spearman(u_cz, u_cz_pri, w_cz_E))
        u_cz_ent = np.sum(N_m * (1.0 - dmp["F_joint_6m"]), axis=1) / np.maximum(N_m.sum(axis=1), 1.0)
        cz_rho_ent = float(weighted_spearman(u_cz_ent, u_cz_pri_ent, w_cz_N_pri))
        top10_occ_share = float(np.sort(N_m.sum(axis=0))[::-1][:10].sum() / target_X)

        rows.append(
            {
                "specification": label,
                "param_note": note,
                "F0_6m_pct": 100.0 * f0,
                "F_joint_6m_pct": 100.0 * fj,
                "total_drop_pp": -100.0 * tot_drop,
                "shared_drop_pp": -100.0 * sh_drop,
                "shared_share_pct": sh_pct,
                "u_cons_pct": 100.0 * cons["conserved_q_joint"],
                "ai_over_ctrl_drop_ratio": ai_ctrl_ratio,
                "cz_spearman_emp_vs_primary": cz_rho_emp,
                "cz_spearman_ent_vs_primary": cz_rho_ent,
                "top10_occ_entrant_share_pct": 100.0 * top10_occ_share,
            }
        )
    df_a5 = pd.DataFrame(rows)
    df_a5.to_csv(OUT_DIR / "table_a5_realization_curve_sensitivity.csv", index=False)
    print(df_a5.to_string(index=False))
    return {"table_a5": df_a5.to_dict("records")}


def run_module4_ge_brackets(
    soc_codes: list[str],
    E: np.ndarray,
    U: np.ndarray,
    V: np.ndarray,
    V_cap1p5: np.ndarray,
    V_cap3p0: np.ndarray,
    U_blend_100_0: np.ndarray,
    V_blend_100_0: np.ndarray,
    U_blend_50_50: np.ndarray,
    V_blend_50_50: np.ndarray,
    N_1500k: np.ndarray,
    a_clean: np.ndarray,
    P_deploy: np.ndarray,
    mu_primary: float,
    tau: float,
    target_f: float,
    s3_rec: dict,
) -> dict:
    """Module 4: Optimistic GE side (endogenous DMP free-entry vacancy response +
    cross-CZ migration bounds) plus Stage 3 routed-theta0, continuous-tau,
    JOLTS vacancy-cap (1.5x, 3.0x), and spatial vacancy-blend (100/0, 50/50)
    sensitivities at N_US = 1.5M, beta = 4 with employment-weighted CZ Spearman."""
    print("\n=== MODULE 4: Two-Sided GE Bracket & Stage 3 Table A3 Sensitivities ===")
    target_X = float(N_1500k.sum())
    N_ctrl = build_equal_cz_control(E, N_1500k)
    w_cz_E = E.sum(axis=1)

    # Primary reference
    dmp_pri = evaluate_dmp_shock(U, V, N_1500k, P_deploy, 0.5, mu_primary, tau, cap=10.0, compute_solo=True)
    u_cz_pri = np.sum(E * (1.0 - dmp_pri["F_joint_6m"]), axis=1) / np.maximum(w_cz_E, 1.0)

    rows = []

    def record_ge(label: str, dmp: dict[str, np.ndarray], dmp_ctrl: dict[str, np.ndarray]) -> None:
        f0 = float(np.sum(N_1500k * dmp["F0_6m"]) / target_X)
        fs = float(np.sum(N_1500k * dmp["F_solo_6m"]) / target_X)
        fj = float(np.sum(N_1500k * dmp["F_joint_6m"]) / target_X)
        tot_drop = f0 - fj
        sh_drop = fs - fj
        sh_pct = 100.0 * sh_drop / max(tot_drop, 1e-12)

        f0_c = float(np.sum(N_ctrl * dmp_ctrl["F0_6m"]) / target_X)
        fj_c = float(np.sum(N_ctrl * dmp_ctrl["F_joint_6m"]) / target_X)
        ctrl_drop = f0_c - fj_c
        ratio = tot_drop / max(ctrl_drop, 1e-12)

        u_cz = np.sum(E * (1.0 - dmp["F_joint_6m"]), axis=1) / np.maximum(w_cz_E, 1.0)
        cz_rho_ew = float(weighted_spearman(u_cz, u_cz_pri, w_cz_E))
        cz_rho_unw = float(stats.spearmanr(u_cz, u_cz_pri).statistic)
        rows.append(
            {
                "specification": label,
                "F0_6m_pct": 100.0 * f0,
                "F_joint_6m_pct": 100.0 * fj,
                "total_drop_pp": -100.0 * tot_drop,
                "shared_drop_pp": -100.0 * sh_drop,
                "shared_share_pct": sh_pct,
                "ai_over_ctrl_drop_ratio": ratio,
                "cz_spearman_vs_primary": cz_rho_ew,
                "cz_spearman_unweighted_vs_primary": cz_rho_unw,
            }
        )

    dmp_ctrl_pri = evaluate_dmp_shock(U, V, N_ctrl, P_deploy, 0.5, mu_primary, tau, cap=10.0, compute_solo=False)
    record_ge("Primary fixed-vacancy baseline (eps_V=0)", dmp_pri, dmp_ctrl_pri)

    # 1. Endogenous DMP free-entry vacancy response (optimistic GE side)
    ge_vac_specs = [
        ("Endogenous vacancy entry (eps_V=0.25, unexposed 1-E_d)", 0.25, True, 0.0),
        ("Endogenous vacancy entry (eps_V=0.50, unexposed 1-E_d)", 0.50, True, 0.0),
        ("Endogenous vacancy entry (eps_V=0.25, uniform all occs)", 0.25, False, 0.0),
        ("Combined GE: entry eps_V=0.25(1-E_d) + freeze -0.25*E_d", 0.25, True, 0.25),
    ]
    for lbl, ev, scale_u, frz in ge_vac_specs:
        d_ai = evaluate_dmp_endogenous_vacancies(
            U, V, N_1500k, P_deploy, 0.5, mu_primary, tau, eps_v=ev, a_soc=a_clean, scale_by_unexposed=scale_u, exposed_freeze_coeff=frz
        )
        # For control: apply same vacancy-entry elasticity, no AI exposure freeze
        d_ct = evaluate_dmp_endogenous_vacancies(
            U, V, N_ctrl, P_deploy, 0.5, mu_primary, tau, eps_v=ev, a_soc=a_clean, scale_by_unexposed=scale_u, exposed_freeze_coeff=0.0
        )
        record_ge(lbl, d_ai, d_ct)

    # 2. Cross-CZ migration bounds (reusing exact national-pool operator with recalibrated mu)
    cov = pd.read_csv(resolve_crosswalk("route_economic_covariates.csv")).set_index("soc_code")["education_level"].to_dict()
    ba_plus = np.array([1.0 if cov.get(s, 0) >= 5 else 0.0 for s in soc_codes], dtype=np.float64)

    mig_specs = [
        ("Cross-CZ migration bound (15% uniform national search)", np.full(len(soc_codes), 0.15)),
        ("Cross-CZ migration bound (20% BA+, 5% sub-BA search)", np.where(ba_plus > 0.5, 0.20, 0.05)),
    ]
    for lbl, m_share in mig_specs:
        mu_m, _ = calibrate_dmp_mu(U, V, P_deploy, alpha=0.5, target_f=target_f, cap=10.0, remote_share=m_share)
        d_ai = evaluate_dmp_shock(U, V, N_1500k, P_deploy, 0.5, mu_m, tau, cap=10.0, remote_share=m_share, compute_solo=True)
        d_ct = evaluate_dmp_shock(U, V, N_ctrl, P_deploy, 0.5, mu_m, tau, cap=10.0, remote_share=m_share, compute_solo=False)
        record_ge(lbl, d_ai, d_ct)

    # 3. Stage 3 Table A4 sensitivities pulled from stage3_receipt.json
    stage3_sens = {
        "routed_theta0_sensitivity": s3_rec["routed_theta0_sensitivity"],
        "continuous_tau_sensitivity": s3_rec["continuous_tau_sensitivity"],
        "jolts_cap_1p5x_and_3p0x": s3_rec["jolts_cap_1p5x_and_3p0x"],
    }

    # Routed baseline tightness theta0 = V / (U @ P): compute equal-CZ control & CZ Spearman, verify receipt parity
    routed_rec = s3_rec["routed_theta0_sensitivity"]
    mu_routed = float(routed_rec["mu_routed_alpha05"])
    d_ai_rt = evaluate_dmp_shock(U, V, N_1500k, P_deploy, 0.5, mu_routed, tau, cap=10.0, compute_solo=True, routed_baseline=True)
    d_ct_rt = evaluate_dmp_shock(U, V, N_ctrl, P_deploy, 0.5, mu_routed, tau, cap=10.0, compute_solo=False, routed_baseline=True)
    assert abs(float(np.sum(N_1500k * d_ai_rt["F_joint_6m"]) / target_X) - float(routed_rec["X1500k"]["F_joint_6m"])) < 1e-8
    record_ge("Routed baseline tightness (theta0 = V / (U P))", d_ai_rt, d_ct_rt)

    # Continuous-time Little's Law tau_cont = 1 / (12 * (-ln(1 - f_CPS)))
    ctau_rec = s3_rec["continuous_tau_sensitivity"]
    tau_cont = float(ctau_rec["tau_continuous"])
    d_ai_ct = evaluate_dmp_shock(U, V, N_1500k, P_deploy, 0.5, mu_primary, tau_cont, cap=10.0, compute_solo=True)
    d_ct_ct = evaluate_dmp_shock(U, V, N_ctrl, P_deploy, 0.5, mu_primary, tau_cont, cap=10.0, compute_solo=False)
    assert abs(float(np.sum(N_1500k * d_ai_ct["F_joint_6m"]) / target_X) - float(ctau_rec["X1500k"]["F_joint_6m"])) < 1e-8
    record_ge("Continuous-time Little's Law tau (tau_cont)", d_ai_ct, d_ct_ct)

    # JOLTS vacancy-rate cap sensitivities (1.5x and 3.0x national JOLTS vacancy rate)
    jcap_rec = s3_rec["jolts_cap_1p5x_and_3p0x"]
    for cap_key, cap_lbl, V_cap_mat in [
        ("cap_1p5x", "JOLTS vacancy-rate cap 1.5x (vs 2.0x primary)", V_cap1p5),
        ("cap_3p0x", "JOLTS vacancy-rate cap 3.0x (vs 2.0x primary)", V_cap3p0),
    ]:
        mu_cap = float(jcap_rec[cap_key]["mu_alpha05"])
        d_ai_cap = evaluate_dmp_shock(U, V_cap_mat, N_1500k, P_deploy, 0.5, mu_cap, tau, cap=10.0, compute_solo=True)
        d_ct_cap = evaluate_dmp_shock(U, V_cap_mat, N_ctrl, P_deploy, 0.5, mu_cap, tau, cap=10.0, compute_solo=False)
        assert abs(float(np.sum(N_1500k * d_ai_cap["F_joint_6m"]) / target_X) - float(jcap_rec[cap_key]["X1500k"]["F_joint_6m"])) < 1e-8
        record_ge(cap_lbl, d_ai_cap, d_ct_cap)

    # Spatial vacancy-blend sensitivities (100/0 OEWS-only and 50/50 OEWS/Lightcast vs 75/25 primary)
    for mu_key, b_lbl, U_b, V_b in [
        ("spatial_blend_100_0_alpha05", "Spatial vacancy blend 100/0 (OEWS only)", U_blend_100_0, V_blend_100_0),
        ("spatial_blend_50_50_alpha05", "Spatial vacancy blend 50/50 (OEWS/Lightcast)", U_blend_50_50, V_blend_50_50),
    ]:
        mu_b = float(s3_rec["mu_calibrated"][mu_key])
        d_ai_b = evaluate_dmp_shock(U_b, V_b, N_1500k, P_deploy, 0.5, mu_b, tau, cap=10.0, compute_solo=True)
        d_ct_b = evaluate_dmp_shock(U_b, V_b, N_ctrl, P_deploy, 0.5, mu_b, tau, cap=10.0, compute_solo=False)
        record_ge(b_lbl, d_ai_b, d_ct_b)

    df_ge = pd.DataFrame(rows)
    df_ge.to_csv(OUT_DIR / "table_a4_ge_bracket_additions.csv", index=False)
    print(df_ge.to_string(index=False))
    ge_records = [
        {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in rec.items()}
        for rec in df_ge.to_dict("records")
    ]
    return {
        "table_a4_ge": ge_records,
        "stage3_sensitivities": stage3_sens,
    }


def run_module5_wioa_redirection_equilibrium(
    cz_ids: list[str],
    soc_codes: list[str],
    U: np.ndarray,
    V: np.ndarray,
    N_1500k: np.ndarray,
    a_clean: np.ndarray,
    P_deploy: np.ndarray,
    mu_primary: float,
    tau: float,
    uptake_shares: tuple[float, ...] = (0.0, 0.10, 0.25, 0.50, 1.00),
    f1_priority_threshold: float = 0.80,
    exposure_priority_threshold: float = 0.10,
    cook_cz_id: str = "CZ152",
    cook_origin_soc: str = "43-3031",
    cook_priority_socs: tuple[str, ...] = ("13-2011", "43-1011", "41-4012", "43-3051"),
) -> dict:
    """Module 5: System-wide WIOA redirection crowding-feedback equilibrium check
    at the primary 1.5M shock (beta=4, P_eb_deploy_2010_2025). Simultaneously
    redirects uptake_share of non-priority transition mass into local priority
    destinations (F1_base_dest >= 0.80, a_clean <= 0.10, V > 0) proportional to
    P_deploy across all commuting zones, and re-solves exact Stage 3 DMP post-shock tightness."""
    print("\n=== MODULE 5: System-Wide WIOA Redirection Crowding-Feedback Equilibrium ===")
    support_mask = (V > 1e-12).astype(np.float64)
    Z_sup = support_mask @ P_deploy.T
    U_eff = np.divide(U, Z_sup, out=np.zeros_like(U), where=Z_sup > 1e-12)
    N_eff = np.divide(N_1500k, Z_sup, out=np.zeros_like(N_1500k), where=Z_sup > 1e-12)
    S0 = (U_eff @ P_deploy) * support_mask
    A_base = (N_eff @ P_deploy) * support_mask
    th0 = _safe_theta(V, U, cap=10.0)
    crowd_base = np.divide(
        S0, S0 + tau * A_base, out=np.ones_like(S0), where=(S0 + tau * A_base) > 1e-12
    )
    th1_base = th0 * crowd_base
    h1_base_dest = mu_primary * _fast_pow(th1_base, 0.5)
    F1_base_dest = 1.0 - np.exp(-6.0 * h1_base_dest)

    good_mask = (
        (F1_base_dest >= f1_priority_threshold)
        & (a_clean[None, :] <= exposure_priority_threshold)
        & (V > 1e-12)
    )
    bad_sup_mask = (support_mask > 0.5) & (~good_mask)
    M_good = np.divide(
        good_mask.astype(np.float64) @ P_deploy.T,
        Z_sup,
        out=np.zeros_like(Z_sup),
        where=Z_sup > 1e-12,
    )
    has_good = M_good > 1e-9

    ci_cook = cz_ids.index(cook_cz_id)
    oi_cook = soc_codes.index(cook_origin_soc)
    prio_idx = [soc_codes.index(sc) for sc in cook_priority_socs]

    N_tot = float(N_1500k.sum())
    N_cook_tot = float(N_1500k[ci_cook].sum())
    N_cz_tot = N_1500k.sum(axis=1)

    rows = []
    base_nat_pct = None
    base_cook_pct = None
    base_bk_pct = None
    base_dest_pcts = None

    P_out = P_deploy.copy()
    np.fill_diagonal(P_out, 0.0)
    ord_o = np.argsort(-P_out, axis=1)
    A_top10_100 = np.zeros_like(A_base)
    for o in range(P_deploy.shape[0]):
        order_d = ord_o[o]
        g_sorted = good_mask[:, order_d]
        rk = np.cumsum(g_sorted, axis=1)
        pick = g_sorted & (rk <= 10)
        p_vals = P_out[o, order_d][None, :] * pick
        row_s = p_vals.sum(axis=1, keepdims=True)
        w_o = np.divide(p_vals, row_s, out=np.zeros_like(p_vals), where=row_s > 1e-12)
        has_g_o = row_s[:, 0] > 1e-12
        inv_order = np.argsort(order_d)
        p_cell = np.divide(
            P_deploy[o : o + 1, :] * support_mask,
            Z_sup[:, o : o + 1],
            out=np.zeros_like(support_mask),
            where=Z_sup[:, o : o + 1] > 1e-12,
        )
        bad_mass = np.where(~good_mask, p_cell, 0.0).sum(axis=1)
        good_part = np.where(good_mask, p_cell, 0.0)
        redir_part = np.where(
            has_g_o[:, None], good_part + bad_mass[:, None] * w_o[:, inv_order], p_cell
        )
        A_top10_100 += N_1500k[:, o : o + 1] * redir_part
    top10_mass_err = float(np.max(np.abs(A_top10_100.sum(axis=1) - N_cz_tot)))
    assert top10_mass_err < 1e-6, f"Top-10 redirection mass error {top10_mass_err}"

    for share in uptake_shares:
        alpha_good = np.where(
            has_good, (1.0 - share) + share / np.where(has_good, M_good, 1.0), 1.0
        )
        alpha_bad = np.where(has_good, 1.0 - share, 1.0)

        A_new = np.where(
            good_mask,
            (N_eff * alpha_good) @ P_deploy,
            np.where(bad_sup_mask, (N_eff * alpha_bad) @ P_deploy, 0.0),
        )
        mass_err = float(np.max(np.abs(A_new.sum(axis=1) - N_cz_tot)))
        assert mass_err < 1e-6, f"Redirection mass conservation error {mass_err}"

        crowd_new = np.divide(
            S0, S0 + tau * A_new, out=np.ones_like(S0), where=(S0 + tau * A_new) > 1e-12
        )
        th1_new = th0 * crowd_new
        h1_new_dest = mu_primary * _fast_pow(th1_new, 0.5)
        F1_new_dest = 1.0 - np.exp(-6.0 * h1_new_dest)

        A_top10_s = (1.0 - share) * A_base + share * A_top10_100
        crowd_top10 = np.divide(
            S0, S0 + tau * A_top10_s, out=np.ones_like(S0), where=(S0 + tau * A_top10_s) > 1e-12
        )
        F1_top10_dest = 1.0 - np.exp(-6.0 * mu_primary * _fast_pow(th0 * crowd_top10, 0.5))
        top10_drop_pp = (F1_top10_dest - F1_base_dest) * 100.0
        w_t10 = A_top10_s[good_mask]
        top10_mean_drop_pp = float(np.average(top10_drop_pp[good_mask], weights=w_t10))
        top10_cz_drop = np.where(good_mask, A_top10_s * top10_drop_pp, 0.0).sum(
            axis=1
        ) / np.maximum(np.where(good_mask, A_top10_s, 0.0).sum(axis=1), 1e-12)
        top10_cz_med_drop_pp = float(np.median(top10_cz_drop))
        top10_cz_p90_drop_pp = float(np.percentile(top10_cz_drop, 10))
        top10_share_stay_80_pct = float(w_t10[F1_top10_dest[good_mask] >= 0.80].sum() / w_t10.sum()) * 100.0

        H1_good = np.divide(
            np.where(good_mask, h1_new_dest, 0.0) @ P_deploy.T,
            Z_sup,
            out=np.zeros_like(Z_sup),
            where=Z_sup > 1e-12,
        )
        H1_bad = np.divide(
            np.where(bad_sup_mask, h1_new_dest, 0.0) @ P_deploy.T,
            Z_sup,
            out=np.zeros_like(Z_sup),
            where=Z_sup > 1e-12,
        )
        H1_new = alpha_good * H1_good + alpha_bad * H1_bad
        F1_6m = 1.0 - np.exp(-6.0 * H1_new)

        nat_pct = 100.0 * float(np.sum(N_1500k * F1_6m) / N_tot)
        cook_pct = 100.0 * float(np.sum(N_1500k[ci_cook] * F1_6m[ci_cook]) / N_cook_tot)
        bk_pct = 100.0 * float(F1_6m[ci_cook, oi_cook])
        dest_pcts = [100.0 * float(F1_new_dest[ci_cook, j]) for j in prio_idx]

        if base_nat_pct is None:
            base_nat_pct = nat_pct
            base_cook_pct = cook_pct
            base_bk_pct = bk_pct
            base_dest_pcts = dest_pcts

        row = {
            "uptake_share": float(share),
            "national_f1_6m_pct": nat_pct,
            "national_gain_vs_base_pp": nat_pct - base_nat_pct,
            "top10_nat_mean_dest_drop_pp": top10_mean_drop_pp,
            "top10_cz_median_dest_drop_pp": top10_cz_med_drop_pp,
            "top10_cz_p90_dest_drop_pp": top10_cz_p90_drop_pp,
            "top10_share_inflows_ge80_pct": top10_share_stay_80_pct,
            "cook_cz152_f1_6m_pct": cook_pct,
            "cook_cz152_gain_vs_base_pp": cook_pct - base_cook_pct,
            "cook_43_3031_f1_6m_pct": bk_pct,
            "cook_43_3031_gain_vs_base_pp": bk_pct - base_bk_pct,
        }
        for sc, dp, bp in zip(cook_priority_socs, dest_pcts, base_dest_pcts):
            tok = sc.replace("-", "_")
            row[f"cook_dest_{tok}_f1_6m_pct"] = dp
            row[f"cook_dest_{tok}_drop_vs_base_pp"] = dp - bp
        rows.append(row)

    df_m5 = pd.DataFrame(rows)
    df_m5.to_csv(OUT_DIR / "wioa_redirection_equilibrium.csv", index=False)
    print(df_m5.to_string(index=False))
    return {
        "n_cz": int(len(cz_ids)),
        "cook_cz_id": cook_cz_id,
        "cook_origin_soc": cook_origin_soc,
        "cook_priority_socs": list(cook_priority_socs),
        "priority_zone_f1_threshold": float(f1_priority_threshold),
        "priority_zone_exposure_threshold": float(exposure_priority_threshold),
        "cook_n_priority_zone_socs": int(good_mask[ci_cook].sum()),
        "national_mean_priority_zone_socs": float(good_mask.sum(axis=1).mean()),
        "wioa_redirection_equilibrium": df_m5.to_dict("records"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run referee robustness checks.")
    parser.add_argument(
        "--only-module5",
        action="store_true",
        help="Run only Module 5 and merge into existing referee_checks_receipt.json.",
    )
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    s1 = np.load(S1_DIR / "stage1_arrays.npz", allow_pickle=True)
    s2 = np.load(S2_DIR / "stage2_routes.npz", allow_pickle=True)
    s3 = np.load(S3_DIR / "stage3_cell_outputs.npz", allow_pickle=True)
    s3_rec = json.loads((S3_DIR / "stage3_receipt.json").read_text())

    cz_ids = [str(c) for c in s3["cz_ids"]]
    soc_codes = [str(s) for s in s3["soc_codes"]]
    E = s3["E"].astype(np.float64)
    U = s3["U"].astype(np.float64)
    V = s3["V"].astype(np.float64)
    V_cap1p5 = s3["V_cap1p5"].astype(np.float64)
    V_cap3p0 = s3["V_cap3p0"].astype(np.float64)
    U_blend_100_0 = s3["U_blend_100_0"].astype(np.float64)
    V_blend_100_0 = s3["V_blend_100_0"].astype(np.float64)
    U_blend_50_50 = s3["U_blend_50_50"].astype(np.float64)
    V_blend_50_50 = s3["V_blend_50_50"].astype(np.float64)
    K_net = s3["K_net"].astype(np.float64)
    u_rate_laus_cz = s3["u_rate_laus_cz"].astype(np.float64)
    u_soc_cps = s3["u_soc_cps"].astype(np.float64)
    N_1500k = s3["N_primary_1500k"].astype(np.float64)
    a_clean = s1["a_api_ee_clean"].astype(np.float64)
    P_deploy = s2["P_eb_deploy_2010_2025"].astype(np.float64)

    q0_assess = 1.0 - s3["F0_6m_assess"].astype(np.float64)
    q0_deploy = 1.0 - s3["F0_6m_deploy"].astype(np.float64)
    q_solo_1500k = 1.0 - s3["F_solo_6m_1500k"].astype(np.float64)
    q_joint_1500k = 1.0 - s3["F_joint_6m_1500k"].astype(np.float64)

    mu_primary = float(s3_rec["mu_calibrated"]["eb_deploy_alpha05"])
    tau = float(s3_rec["tau_steady_littles_law"])
    target_f = float(s3_rec["cps_meta"]["cps_monthly_ue_job_finding_rate"])

    receipt_path = OUT_DIR / "referee_checks_receipt.json"
    if args.only_module5:
        r5 = run_module5_wioa_redirection_equilibrium(
            cz_ids, soc_codes, U, V, N_1500k, a_clean, P_deploy, mu_primary, tau
        )
        receipt = json.loads(receipt_path.read_text()) if receipt_path.exists() else {
            "n_cz": int(len(cz_ids)),
            "n_soc": int(len(soc_codes)),
            "mu_primary": mu_primary,
            "tau": tau,
            "target_f": target_f,
        }
        receipt["module5"] = r5
        receipt_path.write_text(json.dumps(receipt, indent=2), encoding="ascii")
        print(f"\nModule 5 completed cleanly -> {OUT_DIR}")
        return

    r1 = run_module1_horserace_and_decomposition(
        cz_ids=cz_ids,
        soc_codes=soc_codes,
        E=E,
        U=U,
        V=V,
        u_rate_laus_cz=u_rate_laus_cz,
        u_soc_cps=u_soc_cps,
        N_1500k=N_1500k,
        q0_assess=q0_assess,
        q0_deploy=q0_deploy,
        q_solo_1500k=q_solo_1500k,
        q_joint_1500k=q_joint_1500k,
        a_clean=a_clean,
        P_deploy=P_deploy,
        mu_primary=mu_primary,
        tau=tau,
    )
    r2 = run_module2_table_a3_and_ppml_params(soc_codes)
    r3 = run_module3_table_a5_realization_sensitivity(E, U, V, K_net, a_clean, P_deploy, mu_primary, tau)
    r4 = run_module4_ge_brackets(
        soc_codes,
        E,
        U,
        V,
        V_cap1p5,
        V_cap3p0,
        U_blend_100_0,
        V_blend_100_0,
        U_blend_50_50,
        V_blend_50_50,
        N_1500k,
        a_clean,
        P_deploy,
        mu_primary,
        tau,
        target_f,
        s3_rec,
    )
    r5 = run_module5_wioa_redirection_equilibrium(
        cz_ids, soc_codes, U, V, N_1500k, a_clean, P_deploy, mu_primary, tau
    )

    receipt = {
        "n_cz": int(len(cz_ids)),
        "n_soc": int(len(soc_codes)),
        "mu_primary": mu_primary,
        "tau": tau,
        "target_f": target_f,
        "module1": r1,
        "module2": r2,
        "module3": r3,
        "module4": r4,
        "module5": r5,
    }
    receipt_path.write_text(json.dumps(receipt, indent=2), encoding="ascii")
    print(f"\nAll referee checks completed cleanly -> {OUT_DIR}")


if __name__ == "__main__":
    main()
