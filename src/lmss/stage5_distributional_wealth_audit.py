"""Stage 5: Distributional liquid-wealth audit and wealth-screened triage sensitivity.

Uses the exact same matched universe and exact proportional tie-breaking as
Stage 4 against Manning and Aguirre's official published occupation-level
adaptive-capacity results (raw_data/manning_aguirre/adaptive_capacity_results.csv),
which report SIPP person-level median net liquid wealth (total net worth minus
home, business, and vehicle equity, net of unsecured debt, retaining financial
and retirement account balances).

Outputs written under outputs/lmss/stage4/:
  - distributional_wealth_audit.csv
  - wealth_screened_top_occupations.csv
  - distributional_wealth_receipt.json
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.lmss.paths import OUT_ROOT, resolve_crosswalk, resolve_raw
from src.lmss.stage4_validation_and_manning import proportional_tie_top_weights

S3_DIR = OUT_ROOT / "stage3"
OUT_DIR = OUT_ROOT / "stage4"


def weighted_median(vals: np.ndarray, weights: np.ndarray) -> float:
    mask = weights > 0
    v = vals[mask]
    w = weights[mask]
    order = np.argsort(v, kind="mergesort")
    v_ord = v[order]
    w_ord = w[order]
    cdf = np.cumsum(w_ord) / float(w_ord.sum())
    idx = int(np.searchsorted(cdf, 0.5))
    return float(v_ord[min(idx, len(v_ord) - 1)])


def summarize_selection(
    panel: str,
    rule_name: str,
    scores: np.ndarray | None,
    weights: np.ndarray,
    wealth_usd: np.ndarray,
    log_wealth: np.ndarray,
    q_joint: np.ndarray,
    exposure: np.ndarray,
    budget_frac: float = 0.20,
) -> dict:
    if scores is None:
        sel = np.ones_like(weights, dtype=np.float64)
        corr = float("nan")
    else:
        sel = proportional_tie_top_weights(scores, weights, budget_frac)
        # Employment- or entrant-weighted Pearson correlation with log liquid wealth
        w_sum = float(weights.sum())
        mx = float(np.sum(weights * scores) / w_sum)
        my = float(np.sum(weights * log_wealth) / w_sum)
        cov = float(np.sum(weights * (scores - mx) * (log_wealth - my)) / w_sum)
        vx = float(np.sum(weights * (scores - mx) ** 2) / w_sum)
        vy = float(np.sum(weights * (log_wealth - my) ** 2) / w_sum)
        corr = cov / max(np.sqrt(vx * vy), 1e-12)

    sw = sel * weights
    sw_tot = float(sw.sum())
    w_med = weighted_median(wealth_usd, sw)
    w_mean = float(np.sum(sw * wealth_usd) / sw_tot)
    le15 = float(np.sum(sw[wealth_usd <= 15000.0]) / sw_tot)
    ge50 = float(np.sum(sw[wealth_usd >= 50000.0]) / sw_tot)
    avg_q = float(np.sum(sw * q_joint) / sw_tot)
    avg_e = float(np.sum(sw * exposure) / sw_tot)
    return {
        "panel": panel,
        "rule": rule_name,
        "budget_frac": 1.0 if scores is None else budget_frac,
        "selected_weight": sw_tot,
        "median_liquid_wealth_usd": w_med,
        "mean_liquid_wealth_usd": w_mean,
        "share_le_15k": le15,
        "share_ge_50k": ge50,
        "mean_q_joint_6m": avg_q,
        "mean_exposure": avg_e,
        "weighted_corr_log_wealth": corr,
    }


def main() -> None:
    man = pd.read_csv(resolve_raw("manning_aguirre/adaptive_capacity_results.csv"))
    man["msc"] = (
        man["msipp_code"].astype(str).str.replace("MSIPP-", "", regex=False).str.strip().str.zfill(4)
    )
    ac = pd.to_numeric(man["ac_gw-sw-imp-ewp_log-md-nlw_dens_age55_98w_z"], errors="coerce")
    exp = pd.to_numeric(man["share_e1_half_e2_human"], errors="coerce")
    man["vulnerability_score"] = np.sqrt(np.maximum(1.0 - ac, 0.0) * np.maximum(exp, 0.0))
    man["wealth_usd"] = pd.to_numeric(man["net_liquid_wealth_weighted_median"], errors="coerce")
    msc_to_man = man.set_index("msc")["vulnerability_score"].to_dict()
    msc_to_wealth = man.set_index("msc")["wealth_usd"].to_dict()

    bridge = pd.read_csv(resolve_crosswalk("occupation_bridge.csv"))
    bridge["msc"] = bridge["modified_sipp_code"].astype(str).str.zfill(4)
    soc_to_msc = bridge.drop_duplicates("oews_soc").set_index("oews_soc")["msc"].to_dict()

    z = np.load(S3_DIR / "stage3_cell_outputs.npz", allow_pickle=True)
    soc_df = pd.read_csv(S3_DIR / "soc_summary_primary.csv").set_index("soc_code")

    cz_ids = [str(c) for c in z["cz_ids"]]
    soc_codes = [str(s) for s in z["soc_codes"]]
    E = z["E"].astype(np.float64)
    N = z["N_primary_1500k"].astype(np.float64)
    Q = (1.0 - z["F_joint_6m_1500k"]).astype(np.float64)
    B = N * Q
    inc_risk = np.where(E > 0, (N / np.maximum(E, 1e-12)) * Q, 0.0)

    man_soc = np.full(len(soc_codes), np.nan, dtype=np.float64)
    wealth_soc = np.full(len(soc_codes), np.nan, dtype=np.float64)
    exp_soc = np.array([float(soc_df.loc[s, "a_api_ee_clean"]) for s in soc_codes], dtype=np.float64)

    for i, s in enumerate(soc_codes):
        m = soc_to_msc.get(s)
        if m in msc_to_man and m in msc_to_wealth:
            man_soc[i] = float(msc_to_man[m])
            wealth_soc[i] = float(msc_to_wealth[m])

    valid_soc = np.isfinite(man_soc) & np.isfinite(wealth_soc)
    valid_idx = np.where(valid_soc)[0]
    n_cz = E.shape[0]

    # Exact Stage 4 matched cell mask: valid_soc and E > 0
    Em_2d = E[:, valid_idx]
    Nm_2d = N[:, valid_idx]
    Qm_2d = Q[:, valid_idx]
    Bm_2d = B[:, valid_idx]
    Rm_2d = inc_risk[:, valid_idx]
    wealth_2d = np.broadcast_to(wealth_soc[valid_idx][None, :], Em_2d.shape)
    logw_2d = np.log(np.maximum(wealth_2d, 1.0))
    man_2d = np.broadcast_to(man_soc[valid_idx][None, :], Em_2d.shape)
    exp_2d = np.broadcast_to(exp_soc[valid_idx][None, :], Em_2d.shape)
    soc_2d = np.broadcast_to(np.array([soc_codes[i] for i in valid_idx])[None, :], Em_2d.shape)

    cell_mask = Em_2d > 0
    Em = Em_2d[cell_mask]
    Nm = Nm_2d[cell_mask]
    Qm = Qm_2d[cell_mask]
    Bm = Bm_2d[cell_mask]
    Rm = Rm_2d[cell_mask]
    LWm = logw_2d[cell_mask]
    Wm = wealth_2d[cell_mask]
    Mm = man_2d[cell_mask]
    Exm = exp_2d[cell_mask]
    Sm = soc_2d[cell_mask]

    n_matched_cells = int(cell_mask.sum())
    n_matched_socs = int(len(valid_idx))
    matched_emp = float(Em.sum())
    matched_entrants = float(Nm.sum())

    # Employment-weighted US median occupation liquid wealth
    us_med_wealth = weighted_median(Wm, Em)

    # Wealth-screened rules: restrict priority to occupations at or below US median liquid wealth
    Q_screened = np.where(Wm <= us_med_wealth + 1e-6, Qm, -1.0)
    B_screened = np.where(Wm <= us_med_wealth + 1e-6, Bm, 0.0)
    R_screened = np.where(Wm <= us_med_wealth + 1e-6, Rm, 0.0)

    rows = []
    # Panel A: Workforce-weighted top 20% across matched workers
    rows.append(summarize_selection("workforce_all", "All matched U.S. workers", None, Em, Wm, LWm, Qm, Exm))
    rows.append(summarize_selection("workforce_top20", "Conditional difficulty Q_joint(6)", Qm, Em, Wm, LWm, Qm, Exm))
    rows.append(summarize_selection("workforce_top20", "Wealth-screened Q_joint(6) (W <= median)", Q_screened, Em, Wm, LWm, Qm, Exm))
    rows.append(summarize_selection("workforce_top20", "Manning-Aguirre composite", Mm, Em, Wm, LWm, Qm, Exm))
    rows.append(summarize_selection("workforce_top20", "Total burden B = N * Q_joint(6)", Bm, Em, Wm, LWm, Qm, Exm))
    rows.append(summarize_selection("workforce_top20", "Incumbent risk (N/L) * Q_joint(6)", Rm, Em, Wm, LWm, Qm, Exm))
    rows.append(summarize_selection("workforce_top20", "Wealth-screened burden (W <= median)", B_screened, Em, Wm, LWm, Qm, Exm))
    rows.append(summarize_selection("workforce_top20", "Wealth-screened inc. risk (W <= median)", R_screened, Em, Wm, LWm, Qm, Exm))

    # Panel B: Entrant-weighted top 20% among AI-displaced entrants (N > 0)
    nmask = Nm > 0
    Nn, Qn, Bn, Wn, LWn, Mn, Exn = Nm[nmask], Qm[nmask], Bm[nmask], Wm[nmask], LWm[nmask], Mm[nmask], Exm[nmask]
    Qn_screened = np.where(Wn <= us_med_wealth + 1e-6, Qn, -1.0)
    rows.append(summarize_selection("entrants_all", "All matched AI-displaced entrants", None, Nn, Wn, LWn, Qn, Exn))
    rows.append(summarize_selection("entrants_top20", "Conditional difficulty Q_joint(6)", Qn, Nn, Wn, LWn, Qn, Exn))
    rows.append(summarize_selection("entrants_top20", "Wealth-screened Q_joint(6) (W <= median)", Qn_screened, Nn, Wn, LWn, Qn, Exn))
    rows.append(summarize_selection("entrants_top20", "Manning-Aguirre composite", Mn, Nn, Wn, LWn, Qn, Exn))
    rows.append(summarize_selection("entrants_top20", "Total burden B = N * Q_joint(6)", Bn, Nn, Wn, LWn, Qn, Exn))

    audit_df = pd.DataFrame(rows)
    audit_df.to_csv(OUT_DIR / "distributional_wealth_audit.csv", index=False)

    # Top occupations under unscreened vs wealth-screened burden
    df_occ = pd.DataFrame({
        "soc_code": Sm,
        "E": Em,
        "N": Nm,
        "B": Bm,
        "B_screened": B_screened,
        "Q": Qm,
        "wealth_usd": Wm,
        "exposure": Exm,
    })
    occ_agg = (
        df_occ.groupby("soc_code", as_index=False)
        .agg(
            E_total=("E", "sum"),
            N_1500k=("N", "sum"),
            burden_6m=("B", "sum"),
            burden_screened_6m=("B_screened", "sum"),
            median_liquid_wealth_usd=("wealth_usd", "first"),
            exposure=("exposure", "first"),
        )
    )
    occ_agg["title"] = occ_agg["soc_code"].map(soc_df["title"].to_dict())
    occ_agg["q_joint_6m"] = np.where(occ_agg["N_1500k"] > 0, occ_agg["burden_6m"] / occ_agg["N_1500k"], np.nan)
    occ_agg.sort_values("burden_screened_6m", ascending=False).head(15).to_csv(
        OUT_DIR / "wealth_screened_top_occupations.csv", index=False
    )

    receipt = {
        "n_matched_cells": n_matched_cells,
        "n_matched_socs": n_matched_socs,
        "matched_employment": matched_emp,
        "matched_entrants_1500k": matched_entrants,
        "us_emp_weighted_median_liquid_wealth_usd": us_med_wealth,
        "top6_unscreened_wealth_usd": {
            s: float(wealth_soc[soc_codes.index(s)])
            for s in ["43-4051", "15-1252", "43-9061", "43-4171", "41-3091", "43-3031"]
            if np.isfinite(wealth_soc[soc_codes.index(s)])
        },
        "top10_unscreened_occupations": occ_agg.sort_values("burden_6m", ascending=False)
        .head(10)[["soc_code", "title", "median_liquid_wealth_usd", "N_1500k", "q_joint_6m", "burden_6m"]]
        .to_dict("records"),
        "summary_rows": rows,
    }
    with open(OUT_DIR / "distributional_wealth_receipt.json", "w", encoding="ascii") as f:
        json.dump(receipt, f, indent=2)

    print(f"Matched universe: {n_matched_cells:,} cells | {n_matched_socs} SOCs | {matched_emp:,.0f} workers | {matched_entrants:,.0f} entrants")
    print(f"US emp-weighted median liquid wealth: ${us_med_wealth:,.2f}\n")
    print(audit_df[["panel", "rule", "median_liquid_wealth_usd", "share_le_15k", "share_ge_50k", "mean_q_joint_6m"]].to_string(index=False))
    print("\nTop 8 wealth-screened occupations:")
    top8 = occ_agg.sort_values("burden_screened_6m", ascending=False).head(8)
    print(top8[["soc_code", "title", "median_liquid_wealth_usd", "N_1500k", "q_joint_6m", "burden_screened_6m"]].to_string(index=False))


if __name__ == "__main__":
    main()
