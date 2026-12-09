"""Stage 2: Lightcast Empirical-Bayes + Four-Domain Economic PPML transition
calibration on the exact 782 detailed SOC grid.

Strictly chronological splits:
  - 2010-2022 counts + candidate_ppml_four_domains_economic_fe.npz (2010-2022)
  - 2023 tuning split selects EB prior strength kappa over {50, 100, 200, 300, 500, 1000}
  - 2024 & 2025 strictly held-out evaluation splits for 2010-2022 models
  - 2025-only strictly held-out evaluation for gap_return_eb_ppml_pre2025
    (trained on 2022-2023 endings with outcomes through 2024-12-31)
  - 2010-2025 deployment counts + national_route.npz (2010-2025) at selected kappa
  - Same-source 1-to-many bridge moves (25-1099 -> 25-1099) stay on the
    diagonal (oi, oi) with weight flow * ow to preserve within-discipline retention

Inputs:
  - outputs/stress_test/cohort/cohort_2025_v4_collision/routes/candidate_ppml_four_domains_economic_fe.npz
  - outputs/stress_test/cohort/cohort_2025_v4_collision/routes/national_route.npz
  - outputs/stress_test/cohort/reviews/temporal_recovery_20261003/gap_routes/gap_empirical_economic_pre2025_assessment.npz
  - outputs/stress_test/cohort/reviews/temporal_recovery_20261003/gap_routes/gap_empirical_economic_2026_deployment.npz
  - outputs/stress_test/cohort/cohort_2025_v4_collision/routes/licensed_soc_bridge.csv
  - raw_data/lightcast/releases/cohort_20261002_v1/transition_monthly.parquet
  - outputs/lmss/stage1/soc_exposure_and_attrition.csv

Outputs:
  - outputs/lmss/stage2/transition_validation_metrics.csv
  - outputs/lmss/stage2/stage2_routes.npz
  - outputs/lmss/stage2/stage2_receipt.json
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.lmss.paths import (
    OUT_ROOT,
    resolve_crosswalk,
    resolve_lightcast_parquet,
    resolve_route_file,
)

OUT_DIR = OUT_ROOT / "stage2"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_bridge_matrix(soc_codes: list[str]) -> tuple[dict[str, int], np.ndarray]:
    """Map source_soc strings to target 782-SOC sparse weights."""
    br = pd.read_csv(resolve_crosswalk("licensed_soc_bridge.csv"))
    soc_to_idx = {s: i for i, s in enumerate(soc_codes)}
    br = br[br["soc_code"].isin(soc_to_idx)].copy()
    # Keep 1:1 exact or primary mappings; for multi-target source SOCs keep full weight list
    src_map: dict[str, list[tuple[int, float]]] = {}
    for row in br.itertuples(index=False):
        src_map.setdefault(str(row.source_soc), []).append((soc_to_idx[str(row.soc_code)], float(row.weight)))
    # Normalize weights per source_soc
    for k, lst in src_map.items():
        tot = sum(w for _, w in lst)
        if tot > 0:
            src_map[k] = [(idx, w / tot) for idx, w in lst]
    return src_map


def accumulate_transition_counts(soc_codes: list[str]) -> dict[str, np.ndarray]:
    """Stream transition_monthly.parquet once and accumulate exact 782x782
    origin->destination count matrices for 2010-2022, 2023, 2024, and 2025."""
    n_soc = len(soc_codes)
    soc_to_idx = {s: i for i, s in enumerate(soc_codes)}
    src_map = build_bridge_matrix(soc_codes)

    # Separate exact 1:1 sources for ultra-fast vectorized accumulation vs multi-target sources
    direct_map = {k: v[0][0] for k, v in src_map.items() if len(v) == 1 and abs(v[0][1] - 1.0) < 1e-12}
    multi_map = {k: v for k, v in src_map.items() if k not in direct_map}

    counts = {
        "2010_2022": np.zeros((n_soc, n_soc), dtype=np.float64),
        "2023": np.zeros((n_soc, n_soc), dtype=np.float64),
        "2024": np.zeros((n_soc, n_soc), dtype=np.float64),
        "2025": np.zeros((n_soc, n_soc), dtype=np.float64),
    }

    pf = pq.ParquetFile(resolve_lightcast_parquet("cohort_20261002_v1/transition_monthly.parquet"))
    total_mapped = 0.0
    total_raw = 0.0
    for batch in pf.iter_batches(
        batch_size=1_000_000,
        columns=["transition_month", "origin_soc", "destination_soc", "flow_count"],
    ):
        df = batch.to_pandas()
        total_raw += float(df["flow_count"].sum())
        yr = pd.to_datetime(df["transition_month"]).dt.year.values

        # Assign split bucket
        buckets = np.full(len(df), "", dtype="<U9")
        buckets[(yr >= 2010) & (yr <= 2022)] = "2010_2022"
        buckets[yr == 2023] = "2023"
        buckets[yr == 2024] = "2024"
        buckets[yr == 2025] = "2025"
        valid_b = buckets != ""
        if not np.any(valid_b):
            continue

        o_arr = df["origin_soc"].astype(str).values[valid_b]
        d_arr = df["destination_soc"].astype(str).values[valid_b]
        w_arr = df["flow_count"].values.astype(np.float64)[valid_b]
        b_arr = buckets[valid_b]

        # Fast path: both direct
        o_idx = np.array([direct_map.get(s, -1) for s in o_arr], dtype=np.int32)
        d_idx = np.array([direct_map.get(s, -1) for s in d_arr], dtype=np.int32)
        both_direct = (o_idx >= 0) & (d_idx >= 0)

        for bname in ["2010_2022", "2023", "2024", "2025"]:
            m = both_direct & (b_arr == bname)
            if np.any(m):
                np.add.at(counts[bname], (o_idx[m], d_idx[m]), w_arr[m])
                total_mapped += float(w_arr[m].sum())

        # Slow path: any row involving a multi-mapped bridge code (rare)
        rem = ~both_direct
        if np.any(rem):
            for o_s, d_s, w_v, bname in zip(o_arr[rem], d_arr[rem], w_arr[rem], b_arr[rem]):
                o_list = src_map.get(o_s)
                d_list = src_map.get(d_s)
                if o_list is None or d_list is None:
                    continue
                if o_s == d_s and len(o_list) > 1:
                    # Preserve within-discipline retention on the diagonal for 1-to-many
                    # source codes (e.g., 25-1099 -> 25-1099) rather than manufacturing
                    # artificial cross-discipline switches via outer-product ow * dw.
                    for oi, ow in o_list:
                        counts[bname][oi, oi] += w_v * ow
                else:
                    for oi, ow in o_list:
                        for di, dw in d_list:
                            counts[bname][oi, di] += w_v * ow * dw
                total_mapped += w_v

    counts["2010_2025"] = counts["2010_2022"] + counts["2023"] + counts["2024"] + counts["2025"]
    print(f"Streamed transition_monthly.parquet: raw={total_raw:,.0f}, mapped_782={total_mapped:,.0f}")
    for k, mat in counts.items():
        print(f"  {k:10s}: {mat.sum():14,.1f} moves, active_origins={(mat.sum(axis=1)>0).sum()}/{n_soc}")
    return counts


def eb_shrink(counts: np.ndarray, prior: np.ndarray, kappa: float) -> np.ndarray:
    """Empirical-Bayes posterior row transition matrix: (n_ij + kappa * prior_ij) / (n_i + kappa)."""
    row_totals = counts.sum(axis=1, keepdims=True)
    P = (counts + kappa * prior) / (row_totals + kappa)
    # Enforce exact unit row sums
    P = P / P.sum(axis=1, keepdims=True)
    return P


def score_transition_matrix(P: np.ndarray, eval_counts: np.ndarray) -> dict[str, float]:
    """Compute held-out log-loss, mean log-prob, Brier score, Top-5, Top-10, and Cross-SOC Top-5."""
    total_w = float(eval_counts.sum())
    P_safe = np.clip(P, 1e-15, 1.0)
    mean_log_prob = float(np.sum(eval_counts * np.log(P_safe)) / total_w)
    log_loss = -mean_log_prob

    # Brier score: E[sum_j (1{y=j} - P_ij)^2] = 1 - 2 * E[P_{i,y}] + E[sum_j P_ij^2]
    row_w = eval_counts.sum(axis=1)
    row_sq = np.sum(P**2, axis=1)
    brier = 1.0 - 2.0 * float(np.sum(eval_counts * P) / total_w) + float(np.sum(row_w * row_sq) / total_w)

    # Top-5 and Top-10 coverage (overall and cross-SOC)
    top5_hit = 0.0
    top10_hit = 0.0
    cross_top5_hit = 0.0
    cross_top10_hit = 0.0
    cross_total = 0.0
    n_soc = P.shape[0]
    for i in range(n_soc):
        rw = eval_counts[i]
        if rw.sum() == 0:
            continue
        order = np.argsort(P[i])[::-1]
        top5_hit += float(rw[order[:5]].sum())
        top10_hit += float(rw[order[:10]].sum())

        # Cross-SOC only (exclude i == j)
        cross_w = rw.copy()
        cross_w[i] = 0.0
        cw_sum = float(cross_w.sum())
        if cw_sum > 0:
            cross_total += cw_sum
            order_c = [j for j in order if j != i]
            cross_top5_hit += float(cross_w[order_c[:5]].sum())
            cross_top10_hit += float(cross_w[order_c[:10]].sum())

    return {
        "n_eval_moves": total_w,
        "mean_log_prob": mean_log_prob,
        "log_loss": log_loss,
        "brier": brier,
        "top5_coverage": top5_hit / total_w,
        "top10_coverage": top10_hit / total_w,
        "cross_soc_top5_coverage": cross_top5_hit / cross_total if cross_total > 0 else np.nan,
        "cross_soc_top10_coverage": cross_top10_hit / cross_total if cross_total > 0 else np.nan,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    ppml_assess_path = resolve_route_file("candidate_ppml_four_domains_economic_fe.npz")
    ppml_deploy_path = resolve_route_file("national_route.npz")
    gap_assess_path = resolve_route_file("gap_empirical_economic_pre2025_assessment.npz")
    gap_deploy_path = resolve_route_file("gap_empirical_economic_2026_deployment.npz")

    ppml_a = np.load(ppml_assess_path, allow_pickle=True)
    ppml_d = np.load(ppml_deploy_path, allow_pickle=True)
    gap_a = np.load(gap_assess_path, allow_pickle=True)
    gap_d = np.load(gap_deploy_path, allow_pickle=True)

    soc_codes = [str(s) for s in ppml_a["soc_codes"]]
    assert np.array_equal(ppml_a["soc_codes"], ppml_d["soc_codes"])
    assert np.array_equal(ppml_a["soc_codes"], gap_a["soc_codes"])
    assert np.array_equal(ppml_a["soc_codes"], gap_d["soc_codes"])

    P_ppml_assess = ppml_a["national_matrix"].astype(np.float64)
    P_ppml_deploy = ppml_d["national_matrix"].astype(np.float64)
    P_gap_assess = gap_a["national_matrix"].astype(np.float64)
    P_gap_deploy = gap_d["national_matrix"].astype(np.float64)

    counts = accumulate_transition_counts(soc_codes)

    # Select kappa strictly on 2023 tuning split using 2010-2022 counts + 2010-2022 PPML prior
    kappas = [50.0, 100.0, 200.0, 300.0, 500.0, 1000.0]
    val_rows = []
    best_kappa = None
    best_ll_2023 = float("inf")

    train_2010_2022_token = "2010_2022"
    train_2010_2022_note = "2010-2022 Lightcast transitions (strictly pre-2023)"
    train_gap_pre2025_token = "2022_2023_endings_outcomes_through_2024_12_31"
    train_gap_pre2025_note = (
        "2022-2023 endings, outcomes through 2024-12-31 "
        "(evaluated strictly on held-out 2025 only; 2-year fresher window than 2010-2022 EB-PPML)"
    )

    # Baseline pure PPML (2010-2022)
    for split in ["2023", "2024", "2025"]:
        sc = score_transition_matrix(P_ppml_assess, counts[split])
        val_rows.append(
            {
                "model": "economic_ppml_2010_2022",
                "train_window": train_2010_2022_token,
                "train_window_note": train_2010_2022_note,
                "kappa": np.inf,
                "eval_split": split,
                **sc,
            }
        )

    # EB-PPML candidates
    for kap in kappas:
        P_cand = eb_shrink(counts["2010_2022"], P_ppml_assess, kap)
        sc23 = score_transition_matrix(P_cand, counts["2023"])
        val_rows.append(
            {
                "model": f"eb_ppml_k{int(kap)}",
                "train_window": train_2010_2022_token,
                "train_window_note": train_2010_2022_note,
                "kappa": kap,
                "eval_split": "2023",
                **sc23,
            }
        )
        if sc23["log_loss"] < best_ll_2023:
            best_ll_2023 = sc23["log_loss"]
            best_kappa = kap

    assert best_kappa is not None
    P_eb_assess = eb_shrink(counts["2010_2022"], P_ppml_assess, best_kappa)
    P_eb_deploy = eb_shrink(counts["2010_2025"], P_ppml_deploy, best_kappa)

    # Evaluate selected 2010-2022 EB-PPML strictly on held-out 2024 and 2025
    for split in ["2024", "2025"]:
        sc_eb = score_transition_matrix(P_eb_assess, counts[split])
        val_rows.append(
            {
                "model": f"eb_ppml_selected_k{int(best_kappa)}",
                "train_window": train_2010_2022_token,
                "train_window_note": train_2010_2022_note,
                "kappa": best_kappa,
                "eval_split": split,
                **sc_eb,
            }
        )

    # Evaluate gap-return EB-PPML strictly on held-out 2025 ONLY (NOT 2024):
    # gap_empirical_economic_pre2025_assessment.npz was trained on 2022-2023 endings
    # with outcomes through 2024-12-31, so scoring on 2024 would be in-sample leakage.
    sc_gap_2025 = score_transition_matrix(P_gap_assess, counts["2025"])
    val_rows.append(
        {
            "model": "gap_return_eb_ppml_pre2025",
            "train_window": train_gap_pre2025_token,
            "train_window_note": train_gap_pre2025_note,
            "kappa": 500.0,
            "eval_split": "2025",
            **sc_gap_2025,
        }
    )

    # Verify exact row-sum conservation, non-negativity, and zero NaNs
    matrix_integrity = {}
    for name, mat in [
        ("P_eb_assess", P_eb_assess),
        ("P_eb_deploy", P_eb_deploy),
        ("P_ppml_assess", P_ppml_assess),
        ("P_ppml_deploy", P_ppml_deploy),
        ("P_gap_assess", P_gap_assess),
        ("P_gap_deploy", P_gap_deploy),
    ]:
        nan_count = int(np.isnan(mat).sum())
        max_row_err = float(np.max(np.abs(mat.sum(axis=1) - 1.0)))
        min_val = float(mat.min())
        assert nan_count == 0, f"{name} has {nan_count} NaNs"
        assert max_row_err < 1e-12, f"{name} row sum err={max_row_err}"
        assert min_val >= 0.0, f"{name} min val={min_val}"
        matrix_integrity[name] = {
            "nan_count": nan_count,
            "max_row_sum_err": max_row_err,
            "min_val": min_val,
        }

    # Verify diagonal retention for 25-1xxx postsecondary teachers vs non-25-1xxx SOCs
    is_251 = np.array([s.startswith("25-1") for s in soc_codes], dtype=bool)
    diag_check = {
        "n_25_1xxx": int(is_251.sum()),
        "n_non_25_1xxx": int((~is_251).sum()),
        "same_source_multi_target_rule": "diagonal_preserve_flow_times_ow",
        "matrices": {},
    }
    for name, mat in [
        ("P_eb_assess_2010_2022", P_eb_assess),
        ("P_eb_deploy_2010_2025", P_eb_deploy),
        ("P_ppml_assess_2010_2022", P_ppml_assess),
        ("P_ppml_deploy_2010_2025", P_ppml_deploy),
        ("P_gap_assess_pre2025", P_gap_assess),
    ]:
        dvec = np.diag(mat)
        diag_check["matrices"][name] = {
            "median_diag_25_1xxx": float(np.median(dvec[is_251])),
            "mean_diag_25_1xxx": float(np.mean(dvec[is_251])),
            "min_diag_25_1xxx": float(np.min(dvec[is_251])),
            "max_diag_25_1xxx": float(np.max(dvec[is_251])),
            "median_diag_non_25_1xxx": float(np.median(dvec[~is_251])),
            "mean_diag_non_25_1xxx": float(np.mean(dvec[~is_251])),
        }

    val_df = pd.DataFrame(val_rows)
    val_df.to_csv(OUT_DIR / "transition_validation_metrics.csv", index=False)

    np.savez_compressed(
        OUT_DIR / "stage2_routes.npz",
        soc_codes=np.array(soc_codes, dtype="<U10"),
        P_eb_assess_2010_2022=P_eb_assess,
        P_eb_deploy_2010_2025=P_eb_deploy,
        P_ppml_assess_2010_2022=P_ppml_assess,
        P_ppml_deploy_2010_2025=P_ppml_deploy,
        P_gap_assess_pre2025=P_gap_assess,
        P_gap_deploy_2026=P_gap_deploy,
    )

    # Inspect Bookkeeping Clerks (43-3031) & Software Developers (15-1252) top destinations
    s1_soc = pd.read_csv(OUT_ROOT / "stage1/soc_exposure_and_attrition.csv")
    tmap = s1_soc.set_index("soc_code")["title"].to_dict()
    examples = {}
    for code in ["43-3031", "15-1252", "43-9061", "11-9021"]:
        idx = soc_codes.index(code)
        top_eb = np.argsort(P_eb_deploy[idx])[::-1][:5]
        examples[code] = [
            {"dest_soc": soc_codes[j], "dest_title": tmap.get(soc_codes[j], soc_codes[j]), "prob": float(P_eb_deploy[idx, j])}
            for j in top_eb
        ]

    receipt = {
        "n_socs": len(soc_codes),
        "selected_kappa_2023_tune": float(best_kappa),
        "ppml_assess_sha256": sha256_file(ppml_assess_path),
        "ppml_deploy_sha256": sha256_file(ppml_deploy_path),
        "gap_assess_sha256": sha256_file(gap_assess_path),
        "gap_deploy_sha256": sha256_file(gap_deploy_path),
        "counts_totals": {k: float(v.sum()) for k, v in counts.items()},
        "matrix_integrity": matrix_integrity,
        "postsecondary_25_1xxx_diagonal_check": diag_check,
        "model_training_windows": {
            "economic_ppml_2010_2022": {
                "train_window": train_2010_2022_token,
                "held_out_eval_splits": ["2023", "2024", "2025"],
                "train_window_note": train_2010_2022_note,
            },
            f"eb_ppml_selected_k{int(best_kappa)}": {
                "train_window": train_2010_2022_token,
                "tune_split": "2023",
                "held_out_eval_splits": ["2024", "2025"],
                "train_window_note": train_2010_2022_note,
            },
            "gap_return_eb_ppml_pre2025": {
                "train_window": train_gap_pre2025_token,
                "outcome_cutoff": "2024-12-31",
                "held_out_eval_splits": ["2025"],
                "evaluated_on_2024": False,
                "train_window_note": train_gap_pre2025_note,
            },
        },
        "validation_summary_2024": val_df[val_df["eval_split"] == "2024"].to_dict("records"),
        "validation_summary_2025": val_df[val_df["eval_split"] == "2025"].to_dict("records"),
        "example_top_destinations": examples,
    }
    (OUT_DIR / "stage2_receipt.json").write_text(json.dumps(receipt, indent=2))
    print(f"\nStage 2 complete! Selected kappa={best_kappa}")
    print(val_df[val_df["eval_split"].isin(["2023", "2024", "2025"])].to_string(index=False))
    print("\n25-1xxx vs non-25-1xxx diagonal check:")
    for name, stats in diag_check["matrices"].items():
        print(
            f"  {name:24s}: 25-1xxx median={stats['median_diag_25_1xxx']:.4f} "
            f"(mean={stats['mean_diag_25_1xxx']:.4f}), "
            f"non-25-1xxx median={stats['median_diag_non_25_1xxx']:.4f}"
        )
    print("\nExample top destinations (Bookkeeping Clerks 43-3031):")
    for r in examples["43-3031"]:
        print(f"  {r['dest_soc']} {r['dest_title'][:38]:38s}: {r['prob']:.4f}")


if __name__ == "__main__":
    main()
