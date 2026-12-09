"""Run arbitrary displacement shock sizes (target_X, beta, eta) on built LMSS Stage 1-3 outputs.

Inputs:
    outputs/lmss/stage1/stage1_arrays.npz
    outputs/lmss/stage2/stage2_routes.npz
    outputs/lmss/stage3/stage3_cell_outputs.npz
    outputs/lmss/stage3/stage3_receipt.json
Outputs:
    outputs/lmss/custom_scenarios/scenario_<tag>_summary.json
    outputs/lmss/custom_scenarios/scenario_<tag>_cz_summary.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.lmss.paths import OUT_ROOT
from src.lmss.stage1_displacement import solve_logistic_alpha
from src.lmss.stage3_absorption import calibrate_dmp_mu, evaluate_dmp_shock


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate a custom LMSS displacement scenario (arbitrary target_X, beta, eta)."
    )
    parser.add_argument("--target-x", type=float, required=True, help="Total annual displaced workers (e.g., 2000000).")
    parser.add_argument("--beta", type=float, default=4.0, help="Logistic exposure-concentration curvature (default: 4.0).")
    parser.add_argument("--eta", type=float, default=0.5, help="Matching elasticity on unemployment (default: 0.5).")
    parser.add_argument(
        "--exposure-key",
        type=str,
        default="a_api_ee_clean",
        help="Exposure array key in stage1_arrays.npz (default: a_api_ee_clean).",
    )
    parser.add_argument(
        "--vac-contraction",
        type=float,
        default=0.0,
        help="Exposed-role vacancy contraction factor c in V_post = V * (1 - c * E_d) (default: 0.0).",
    )
    args = parser.parse_args()

    s1 = np.load(OUT_ROOT / "stage1" / "stage1_arrays.npz", allow_pickle=True)
    s2 = np.load(OUT_ROOT / "stage2" / "stage2_routes.npz", allow_pickle=True)
    s3 = np.load(OUT_ROOT / "stage3" / "stage3_cell_outputs.npz", allow_pickle=True)
    s3_meta = json.loads((OUT_ROOT / "stage3" / "stage3_receipt.json").read_text(encoding="utf-8"))

    E = s3["E"].astype(np.float64)
    U = s3["U"].astype(np.float64)
    V = s3["V"].astype(np.float64)
    P = s2["P_eb_deploy_2010_2025"].astype(np.float64)
    cz_ids = [str(x) for x in s3["cz_ids"]]
    exposure = s1[args.exposure_key].astype(np.float64)

    D_cell = E * exposure[None, :]
    D_soc = D_cell.sum(axis=0)
    D_total = float(D_soc.sum())
    if not (0.0 < args.target_x < 0.99 * D_total):
        raise ValueError(f"target_x={args.target_x:,.0f} must lie strictly in (0, {0.99 * D_total:,.0f}).")

    alpha_logit, r_soc = solve_logistic_alpha(D_soc, exposure, args.beta, args.target_x)
    N = D_cell * r_soc[None, :]

    target_f = float(s3_meta["cps_meta"]["cps_monthly_ue_job_finding_rate"])
    tau = float(s3_meta["tau_steady_littles_law"])
    mu, _ = calibrate_dmp_mu(U, V, P, alpha=args.eta, target_f=target_f, cap=10.0)
    vac_mult = np.clip(1.0 - args.vac_contraction * exposure, 0.0, 1.0)
    res = evaluate_dmp_shock(
        U=U,
        V=V,
        N=N,
        P=P,
        alpha=args.eta,
        mu=mu,
        tau=tau,
        cap=10.0,
        vac_multiplier_dest=vac_mult,
        compute_solo=True,
    )

    N_tot = float(N.sum())
    F0 = float(np.sum(N * res["F0_6m"]) / N_tot)
    F_solo = float(np.sum(N * res["F_solo_6m"]) / N_tot)
    F_joint = float(np.sum(N * res["F_joint_6m"]) / N_tot)
    total_drop_pp = (F_joint - F0) * 100.0
    shared_drop_pp = (F_joint - F_solo) * 100.0
    shared_share_pct = (shared_drop_pp / total_drop_pp * 100.0) if abs(total_drop_pp) > 1e-12 else 0.0
    unabsorbed_6m = float(np.sum(N * (1.0 - res["F_joint_6m"])))

    out_dir = OUT_ROOT / "custom_scenarios"
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"X{int(round(args.target_x / 1000.0))}k_b{args.beta:g}_eta{args.eta:g}".replace(".", "p")
    if args.vac_contraction > 0.0:
        tag += f"_vc{args.vac_contraction:g}".replace(".", "p")

    summary = {
        "scenario_tag": tag,
        "exposure_key": args.exposure_key,
        "target_X": float(args.target_x),
        "actual_N_total": N_tot,
        "beta": float(args.beta),
        "logistic_alpha": float(alpha_logit),
        "eta": float(args.eta),
        "mu_calibrated": float(mu),
        "vac_contraction": float(args.vac_contraction),
        "F0_6m_pct": F0 * 100.0,
        "F_solo_6m_pct": F_solo * 100.0,
        "F_joint_6m_pct": F_joint * 100.0,
        "total_drop_pp": total_drop_pp,
        "shared_drop_pp": shared_drop_pp,
        "shared_share_pct": shared_share_pct,
        "unabsorbed_6m_workers": unabsorbed_6m,
    }
    (out_dir / f"scenario_{tag}_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    N_cz = N.sum(axis=1)
    q0_cz = np.divide(np.sum(N * (1.0 - res["F0_6m"]), axis=1), N_cz, out=np.zeros(len(cz_ids)), where=N_cz > 0)
    q1_cz = np.divide(np.sum(N * (1.0 - res["F_joint_6m"]), axis=1), N_cz, out=np.zeros(len(cz_ids)), where=N_cz > 0)
    cz_df = pd.DataFrame(
        {
            "cz_id": cz_ids,
            "E_total": E.sum(axis=1),
            "N_displaced": N_cz,
            "q0_6m_n_weighted": q0_cz,
            "q_joint_6m_n_weighted": q1_cz,
            "burden_6m_workers": np.sum(N * (1.0 - res["F_joint_6m"]), axis=1),
        }
    )
    cz_df.to_csv(out_dir / f"scenario_{tag}_cz_summary.csv", index=False)

    print(
        f"[CUSTOM SCENARIO {tag}] N={N_tot:,.0f} | F0={F0*100:.2f}% -> F_joint={F_joint*100:.2f}% "
        f"(drop={total_drop_pp:.2f} pp, shared={shared_share_pct:.1f}%) | unabsorbed_6m={unabsorbed_6m:,.0f}"
    )


if __name__ == "__main__":
    main()
