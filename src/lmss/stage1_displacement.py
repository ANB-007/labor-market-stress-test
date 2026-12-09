"""Stage 1: Cleaned workplace-qualified AI exposure and attrition-disciplined
logistic realization probability layer on the 782-SOC x 584-CZ grid.

Outputs written under outputs/lmss/stage1/:
  - soc_exposure_and_attrition.csv   (782 SOCs: clean vs raw exposure, bounds, attrition, DWS ceiling)
  - logistic_scenarios_summary.csv   (all X x beta x lambda x exposure_variant scenarios)
  - top_occupations_by_scenario.csv  (top-10 implied incumbent loss rates vs CPS DWS benchmark)
  - lightcast_posting_curvature.json (empirical 2024-2025 vs 2022-2023 new-posting curvature in cleaned a_i)
  - stage1_arrays.npz                (782 SOC x 584 CZ E, cleaned a, attrition, scenario N matrices)
  - stage1_receipt.json              (audit tolerances, artifact checks, provenance)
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
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.lmss.paths import (
    OUT_ROOT,
    is_public_smoke_mode,
    resolve_crosswalk,
    resolve_lightcast_parquet,
    resolve_raw,
)

OUT_DIR = OUT_ROOT / "stage1"


def sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def load_aei_task_work_automation(csv_path: Path, prefix: str) -> pd.DataFrame:
    """Aggregate AEI GLOBAL level-0 tasks over available dates and compute exact
    Frechet bounds on P(automation and work) = J in [max(0, q+W-1), min(q, W)]."""
    df = pd.read_csv(
        csv_path,
        usecols=[
            "date_start",
            "geo_id",
            "category_name",
            "hierarchy_level",
            "metric_id",
            "value",
            "node_external_id",
        ],
    )
    sub = df[
        (df["geo_id"] == "GLOBAL")
        & (df["category_name"] == "onet")
        & (df["hierarchy_level"] == 0)
        & (
            df["metric_id"].isin(
                [
                    "collaboration_bucket_automation_pct",
                    "collaboration_bucket_augmentation_pct",
                    "use_case_work_pct",
                    "use_case_personal_pct",
                    "pct",
                ]
            )
        )
    ].copy()
    sub["task_id"] = pd.to_numeric(sub["node_external_id"], errors="coerce")
    sub = sub.dropna(subset=["task_id"])
    sub["task_id"] = sub["task_id"].astype(int)

    piv = (
        sub.groupby(["task_id", "metric_id"], as_index=False)["value"]
        .mean()
        .pivot(index="task_id", columns="metric_id", values="value")
        .reset_index()
    )
    q = piv.get("collaboration_bucket_automation_pct", pd.Series(0.0, index=piv.index)).fillna(0.0) / 100.0
    w = piv.get("use_case_work_pct", pd.Series(np.nan, index=piv.index)) / 100.0
    # When use_case_work_pct is missing on a tiny task, conservatively default work share to 0.0
    w_fill = w.fillna(0.0)
    j_min = np.maximum(0.0, q + w_fill - 1.0)
    j_max = np.minimum(q, w_fill)
    j_mid = 0.5 * (j_min + j_max)

    out = pd.DataFrame(
        {
            "task_id": piv["task_id"],
            f"{prefix}_auto_raw": q.values,
            f"{prefix}_work_share": w_fill.values,
            f"{prefix}_j_min": j_min.values,
            f"{prefix}_j_mid": j_mid.values,
            f"{prefix}_j_max": j_max.values,
            f"{prefix}_observed": 1,
        }
    )
    return out


def build_clean_soc_exposure(target_socs: list[str], soc_emp: pd.Series) -> tuple[pd.DataFrame, dict]:
    """Build workplace-qualified, non-imputed task-time-weighted AI exposure for
    the 782 target SOCs, keeping raw August and automation-only Frechet exposure
    side-by-side for audit.
    Primary measure (a_api_ee_clean) multiplies AEI 1P API workplace share
    (p_work) by verified 6-trial relevant-only EconEvals time-savings medians."""
    api_t = load_aei_task_work_automation(resolve_raw("aei/aei_1p_api_2026-06-26.csv"), "api")
    cl_t = load_aei_task_work_automation(resolve_raw("aei/aei_claude_ai_2026-06-26.csv"), "cl")
    aei = pd.merge(api_t, cl_t, on="task_id", how="outer", validate="1:1")
    for c in aei.columns:
        if c != "task_id":
            aei[c] = aei[c].fillna(0.0)

    # Task-time workday shares (O*NET 30.2, 876 occupations, non-imputed daily hours)
    tt = pd.read_excel(resolve_raw("task_time/task_time_share_estimates.xlsx"), sheet_name="Sheet1")
    tt = tt.rename(
        columns={
            "Task ID": "task_id",
            "Occupation ID": "onet_soc",
            "Time spent per day estimate (w(t,o) \u00b7 E[f(t,o)])": "daily_hours",
        }
    )
    # Robustly grab daily hours column if unicode dot differs
    if "daily_hours" not in tt.columns:
        hr_col = [c for c in tt.columns if "Time spent per day" in str(c)][0]
        tt = tt.rename(columns={hr_col: "daily_hours"})
    tt["task_id"] = pd.to_numeric(tt["task_id"], errors="coerce")
    tt["daily_hours"] = pd.to_numeric(tt["daily_hours"], errors="coerce")
    tt = tt.dropna(subset=["task_id", "daily_hours"])
    tt = tt[tt["daily_hours"] > 0].copy()
    tt["task_id"] = tt["task_id"].astype(int)
    tt["soc6"] = tt["onet_soc"].astype(str).str.slice(0, 7)

    # Normalize within each O*NET occupation so every occupation sums to 1.0 of rated workday
    tt_occ_sum = tt.groupby("onet_soc")["daily_hours"].transform("sum")
    tt["task_weight"] = tt["daily_hours"] / tt_occ_sum
    tt_counts = tt.groupby("onet_soc")["task_id"].transform("nunique")
    tt["n_tasks_onet"] = tt_counts

    # O*NET 31.0 non-imputed IM x E[f] fallback (Hosseini Maasoum & Lichtinger 2026)
    # using Hatgis-Kessell et al. (2026) FREQ_TO_TIME_PER_DAY constants and RT-adjusted
    # Category 0 ("Never") imputation for any O*NET code absent from task_time_share_estimates.
    FREQ_TO_TIME_PER_DAY = {
        1: 1.0 / 520.0,
        2: 1.0 / 260.0,
        3: 1.0 / 20.0,
        4: 1.0 / 5.0,
        5: 1.0,
        6: 2.0,
        7: 7.0,
    }
    onet_tr_path = resolve_raw("onet/db_31_0_excel/Task Ratings.xlsx")
    onet_tr = pd.read_excel(
        onet_tr_path,
        usecols=["O*NET-SOC Code", "Task ID", "Scale ID", "Category", "Data Value"],
    )
    onet_tr["Data Value"] = pd.to_numeric(onet_tr["Data Value"], errors="coerce")

    onet_im_rt = (
        onet_tr[onet_tr["Scale ID"].isin(["IM", "RT"])]
        .pivot_table(
            index=["O*NET-SOC Code", "Task ID"],
            columns="Scale ID",
            values="Data Value",
            aggfunc="mean",
        )
        .reset_index()
        .dropna(subset=["IM", "RT"])
    )

    onet_ft = onet_tr[onet_tr["Scale ID"] == "FT"].copy()
    onet_ft["cat_int"] = pd.to_numeric(onet_ft["Category"], errors="coerce")
    onet_ft = onet_ft.dropna(subset=["cat_int", "Data Value"])
    onet_ft["cat_int"] = onet_ft["cat_int"].astype(int)
    onet_ft["freq_val"] = onet_ft["cat_int"].map(FREQ_TO_TIME_PER_DAY)
    onet_ft = onet_ft.dropna(subset=["freq_val"])
    onet_ft["ft_weighted"] = onet_ft["Data Value"] * onet_ft["freq_val"]
    onet_ft_agg = (
        onet_ft.groupby(["O*NET-SOC Code", "Task ID"], as_index=False)
        .agg(
            ft_raw_sum=("Data Value", "sum"),
            ft_weighted_sum=("ft_weighted", "sum"),
        )
    )

    onet_piv = onet_im_rt.merge(onet_ft_agg, on=["O*NET-SOC Code", "Task ID"], how="inner", validate="1:1")
    never_wt = np.maximum(0.0, 100.0 - onet_piv["RT"].values)
    ft_denom = onet_piv["ft_raw_sum"].values + never_wt
    onet_piv["E_f"] = np.where(ft_denom > 0.0, onet_piv["ft_weighted_sum"].values / ft_denom, 0.0)
    onet_piv = onet_piv[(onet_piv["IM"] > 0.0) & (onet_piv["E_f"] > 0.0)].copy()
    onet_piv["raw_w"] = onet_piv["IM"] * onet_piv["E_f"]
    onet_piv["onet_soc"] = onet_piv["O*NET-SOC Code"].astype(str)
    onet_piv["soc6"] = onet_piv["onet_soc"].str.slice(0, 7)
    onet_piv["task_id"] = onet_piv["Task ID"].astype(int)
    onet_piv["task_weight"] = onet_piv["raw_w"] / onet_piv.groupby("onet_soc")["raw_w"].transform("sum")
    onet_piv["n_tasks_onet"] = onet_piv.groupby("onet_soc")["task_id"].transform("nunique")

    # Load official O*NET-SOC -> 6-digit OEWS SOC crosswalk early for both D4 and D3
    bridge = pd.read_csv(resolve_crosswalk("occupation_bridge.csv"))
    w_map = (
        bridge[["onet_soc", "oews_soc", "onet_within_oews_weight"]]
        .drop_duplicates(subset=["onet_soc", "oews_soc"])
        .rename(columns={"oews_soc": "oews_soc_bridge"})
    )
    bridged_onets = set(w_map["onet_soc"].unique())

    # Use task_time as primary; supplement O*NET codes absent from task_time via Task Ratings IM x E[f],
    # and finally supplement unrated bridged O*NET-SOCs present in O*NET 31.0 Task Statements with >= 5 tasks
    # using uniform task weights (1 / n_tasks).
    tt_onets = set(tt["onet_soc"].unique())
    fb = onet_piv[~onet_piv["onet_soc"].isin(tt_onets)][
        ["onet_soc", "soc6", "task_id", "task_weight", "n_tasks_onet"]
    ].copy()
    fb["weight_source"] = "onet_im_ft_hosseini2026"
    rated_onets = tt_onets | set(fb["onet_soc"].unique())

    onet_ts = pd.read_excel(
        resolve_raw("onet/db_31_0_excel/Task Statements.xlsx"),
        usecols=["O*NET-SOC Code", "Task ID"],
    )
    onet_ts["onet_soc"] = onet_ts["O*NET-SOC Code"].astype(str)
    onet_ts["task_id"] = pd.to_numeric(onet_ts["Task ID"], errors="coerce")
    onet_ts = onet_ts.dropna(subset=["task_id"]).drop_duplicates(subset=["onet_soc", "task_id"]).copy()
    onet_ts["task_id"] = onet_ts["task_id"].astype(int)
    onet_ts["soc6"] = onet_ts["onet_soc"].str.slice(0, 7)
    onet_ts["n_tasks_onet"] = onet_ts.groupby("onet_soc")["task_id"].transform("nunique")
    ts_fb = onet_ts[
        onet_ts["onet_soc"].isin(bridged_onets)
        & (~onet_ts["onet_soc"].isin(rated_onets))
        & (onet_ts["n_tasks_onet"] >= 5)
    ][["onet_soc", "soc6", "task_id", "n_tasks_onet"]].copy()
    ts_fb["task_weight"] = 1.0 / ts_fb["n_tasks_onet"]
    ts_fb["weight_source"] = "onet_task_statements_uniform"

    tt_core = tt[["onet_soc", "soc6", "task_id", "task_weight", "n_tasks_onet"]].copy()
    tt_core["weight_source"] = "task_time_hours"
    tasks = pd.concat([tt_core, fb, ts_fb], ignore_index=True)
    assert "25-2055.00" in set(fb["onet_soc"].unique()) and {"25-2055.00", "25-2056.00"}.issubset(
        set(tasks["onet_soc"].unique())
    ), "Expected 25-2055.00 (fallback) and 25-2056.00 (task_time) for 25-2052"
    assert {"13-2051.00", "13-2054.00", "29-2042.00", "29-9021.00"}.issubset(
        set(ts_fb["onet_soc"].unique())
    ), "Expected unrated O*NET 31.0 Task Statements fallback SOCs"

    # Merge AEI task signals
    tasks = tasks.merge(aei, on="task_id", how="left", validate="m:1")
    for c in [
        "api_auto_raw",
        "api_work_share",
        "api_j_min",
        "api_j_mid",
        "api_j_max",
        "api_observed",
        "cl_auto_raw",
        "cl_work_share",
        "cl_j_min",
        "cl_j_mid",
        "cl_j_max",
        "cl_observed",
    ]:
        tasks[c] = tasks[c].fillna(0.0)

    # Merge verified 6-trial relevant-only EconEvals time-savings medians
    ee = pd.read_csv(
        resolve_crosswalk("task_savings_inputs.csv"),
        usecols=["task_id", "savings_fraction", "signal_status", "n_source_trials"],
    ).drop_duplicates(subset=["task_id"])
    ee["task_id"] = pd.to_numeric(ee["task_id"], errors="raise").astype(int)
    n_ee_source_valid = int(ee["savings_fraction"].notna().sum())
    assert n_ee_source_valid == 18290, f"Expected 18290 valid EconEvals rows, got {n_ee_source_valid}"

    tasks = tasks.merge(ee, on="task_id", how="left", validate="m:1")
    occ_ee_mean = tasks.groupby("onet_soc")["savings_fraction"].transform("mean")
    ee_saved_raw = tasks["savings_fraction"].fillna(occ_ee_mean)

    api_obs_mask = tasks["api_observed"] == 1
    api_ee_miss_mask = api_obs_mask & tasks["savings_fraction"].isna()
    n_api_task_rows = int(api_obs_mask.sum())
    n_api_ee_direct = int((api_obs_mask & tasks["savings_fraction"].notna()).sum())
    n_api_ee_occ_fallback = int((api_ee_miss_mask & occ_ee_mean.notna()).sum())
    n_api_ee_residual_nan = int((api_obs_mask & ee_saved_raw.isna()).sum())
    n_api_ee_omitted_upstream = int((api_ee_miss_mask & (tasks["n_source_trials"].fillna(0) == 0)).sum())
    n_api_ee_unparsed_time = int((api_ee_miss_mask & (tasks["n_source_trials"].fillna(0) > 0)).sum())
    assert n_api_ee_omitted_upstream + n_api_ee_unparsed_time == int(api_ee_miss_mask.sum()), (
        "Missing EconEvals API breakdown must partition all missing API-observed rows"
    )
    tasks["ee_saved_pre_zero"] = ee_saved_raw
    tasks["ee_saved"] = ee_saved_raw.fillna(0.0)

    # Exact Frechet bounds multiplied by verified EconEvals time-savings share
    tasks["api_ee_j_min"] = tasks["api_j_min"] * tasks["ee_saved"]
    tasks["api_ee_j_mid"] = tasks["api_j_mid"] * tasks["ee_saved"]
    tasks["api_ee_j_max"] = tasks["api_j_max"] * tasks["ee_saved"]
    tasks["api_work_ee"] = tasks["api_work_share"] * tasks["ee_saved"]

    # Combined enterprise + work-qualified consumer signal at task level (equal blend when both observed,
    # else available workplace-qualified source, or explicit 0.5*(api + cl) conservatively)
    tasks["comb_j_mid"] = 0.5 * (tasks["api_j_mid"] + tasks["cl_j_mid"])
    tasks["comb_j_min"] = 0.5 * (tasks["api_j_min"] + tasks["cl_j_min"])
    tasks["comb_j_max"] = 0.5 * (tasks["api_j_max"] + tasks["cl_j_max"])
    # Also compute workplace-qualified upper-envelope signal: max(api_j_mid, cl_j_mid)
    tasks["max_work_j_mid"] = np.maximum(tasks["api_j_mid"], tasks["cl_j_mid"])

    # Aggregate to O*NET-SOC level first
    agg_cols = [
        "api_auto_raw",
        "api_work_share",
        "api_j_min",
        "api_j_mid",
        "api_j_max",
        "api_ee_j_min",
        "api_ee_j_mid",
        "api_ee_j_max",
        "api_work_ee",
        "ee_saved",
        "api_observed",
        "cl_auto_raw",
        "cl_j_min",
        "cl_j_mid",
        "cl_j_max",
        "cl_observed",
        "comb_j_mid",
        "comb_j_min",
        "comb_j_max",
        "max_work_j_mid",
    ]
    for c in agg_cols:
        tasks[f"w_{c}"] = tasks["task_weight"] * tasks[c]

    onet_agg = (
        tasks.groupby(["onet_soc", "soc6", "weight_source"], as_index=False)
        .agg(
            n_tasks=("task_id", "nunique"),
            n_api_reached=("api_observed", "sum"),
            n_cl_reached=("cl_observed", "sum"),
            **{c: (f"w_{c}", "sum") for c in agg_cols},
        )
    )

    # Collapse O*NET-SOC -> 6-digit OEWS SOC via occupation_bridge on onet_soc alone.
    # For any soc6_target with at least one official bridged O*NET-SOC row, restrict aggregation
    # strictly to official bridged row(s) with exact onet_within_oews_weight so unbridged .01/.02
    # niche specialty codes never dilute the bridged occupation. Fall back to unbridged specialty
    # codes only when a soc6_target has zero bridged rows in onet_agg (residual All Other SOCs).
    onet_agg = onet_agg.merge(w_map, on="onet_soc", how="left", validate="m:m")
    onet_agg["is_bridged"] = onet_agg["oews_soc_bridge"].notna()
    onet_agg["soc6_target"] = onet_agg["oews_soc_bridge"].fillna(onet_agg["soc6"])
    has_bridged = onet_agg.groupby("soc6_target")["is_bridged"].transform("any")
    target_soc_set = set(target_socs)
    dropped_unbridged = onet_agg[has_bridged & (~onet_agg["is_bridged"])].copy()
    dropped_unbridged_target = dropped_unbridged[dropped_unbridged["soc6_target"].isin(target_soc_set)]
    onet_agg = onet_agg[~(has_bridged & (~onet_agg["is_bridged"]))].copy()
    unbridged_fallback_target_socs = sorted(
        onet_agg.loc[
            (~onet_agg["is_bridged"]) & onet_agg["soc6_target"].isin(target_soc_set),
            "soc6_target",
        ].unique()
    )
    onet_agg["w_occ"] = onet_agg["onet_within_oews_weight"].fillna(1.0)
    onet_agg["w_occ_norm"] = onet_agg["w_occ"] / onet_agg.groupby("soc6_target")["w_occ"].transform("sum")

    for c in agg_cols + ["n_tasks", "n_api_reached", "n_cl_reached"]:
        onet_agg[f"s_{c}"] = onet_agg["w_occ_norm"] * onet_agg[c]

    soc_agg = onet_agg.groupby("soc6_target", as_index=False).agg(
        weight_source=("weight_source", "first"),
        n_tasks=("s_n_tasks", "sum"),
        n_api_reached=("s_n_api_reached", "sum"),
        n_cl_reached=("s_n_cl_reached", "sum"),
        **{c: (f"s_{c}", "sum") for c in agg_cols},
    ).rename(columns={"soc6_target": "soc6"})

    # Merge raw August propensity for direct comparison / landmine audit
    aug_prop = pd.read_csv(resolve_crosswalk("occupation_propensity.csv"))
    aug_prop = aug_prop.rename(
        columns={
            "soc6": "soc6",
            "title": "title_aug",
            "automation_exposure": "a_august_raw",
            "imputed_weight_share": "aug_imputed_weight_share",
            "n_tasks": "aug_n_tasks",
        }
    )[["soc6", "title_aug", "a_august_raw", "aug_imputed_weight_share", "aug_n_tasks"]]

    # Assemble exact 782-SOC frame
    base = pd.DataFrame({"soc_code": target_socs})
    base["employment_grid"] = base["soc_code"].map(soc_emp).fillna(0.0)
    base = base.merge(soc_agg, left_on="soc_code", right_on="soc6", how="left", validate="1:1")
    base = base.merge(aug_prop, left_on="soc_code", right_on="soc6", how="left", suffixes=("", "_y"), validate="1:1")
    base = base.drop(columns=[c for c in base.columns if c.startswith("soc6")])

    # Support hygiene: require >= 5 non-imputed rated tasks for primary clean exposure;
    # low-support occupations are explicitly flagged and set to 0.0 in clean exposure
    # (preventing 1-to-4-task anomalies from dominating upper tails)
    base["n_tasks"] = base["n_tasks"].fillna(0.0)
    base["clean_task_support_ok"] = base["n_tasks"] >= 5.0

    for c in agg_cols:
        base[c] = base[c].fillna(0.0)
    base["a_august_raw"] = base["a_august_raw"].fillna(0.0)
    base["aug_imputed_weight_share"] = base["aug_imputed_weight_share"].fillna(0.0)

    # Primary clean workplace AI time-savings exposure: AEI 1P API workplace share x EconEvals time savings
    # Retained robustness comparators:
    #   a_api_auto_ee_clean: automation-only AEI 1P API Frechet midpoint x EconEvals time savings
    #   a_api_work_clean: unscaled AEI 1P API workplace share (no EconEvals)
    base["a_api_ee_clean"] = np.where(base["clean_task_support_ok"], base["api_work_ee"], 0.0)
    base["a_api_auto_ee_clean"] = np.where(base["clean_task_support_ok"], base["api_ee_j_mid"], 0.0)
    base["a_api_ee_min"] = np.where(base["clean_task_support_ok"], base["api_ee_j_min"], 0.0)
    base["a_api_ee_max"] = np.where(base["clean_task_support_ok"], base["api_ee_j_max"], 0.0)
    base["a_api_work_clean"] = np.where(base["clean_task_support_ok"], base["api_work_share"], 0.0)
    base["a_api_work_min"] = np.where(base["clean_task_support_ok"], base["api_j_min"], 0.0)
    base["a_api_work_max"] = np.where(base["clean_task_support_ok"], base["api_j_max"], 0.0)
    base["a_claude_work_clean"] = np.where(base["clean_task_support_ok"], base["cl_j_mid"], 0.0)
    base["a_combined_work_clean"] = np.where(base["clean_task_support_ok"], base["comb_j_mid"], 0.0)
    base["a_max_work_clean"] = np.where(base["clean_task_support_ok"], base["max_work_j_mid"], 0.0)

    # Assert all 27 IM x E[f] fallback SOCs (including 25-2052) and 12 Task Statements uniform SOCs are covered
    fb_socs = set(base.loc[base["weight_source"] == "onet_im_ft_hosseini2026", "soc_code"])
    assert len(fb_socs) == 27, f"Expected 27 O*NET IM x E[f] fallback SOCs, got {len(fb_socs)}"
    assert "25-2052" in fb_socs, "Expected 25-2052 among the 27 fallback SOCs"
    assert int((base["weight_source"] == "task_time_hours").sum()) == 724, (
        f"Expected 724 task_time_hours SOCs, got {int((base['weight_source'] == 'task_time_hours').sum())}"
    )
    ts_uniform_socs = set(base.loc[base["weight_source"] == "onet_task_statements_uniform", "soc_code"])
    assert len(ts_uniform_socs) == 12, (
        f"Expected 12 O*NET Task Statements uniform fallback SOCs, got {len(ts_uniform_socs)}"
    )
    assert {"13-2051", "13-2054", "29-2042", "29-9021"}.issubset(ts_uniform_socs), (
        "Expected 13-2051, 13-2054, 29-2042, 29-9021 among Task Statements uniform fallback SOCs"
    )

    # Assert 0 residual NaNs among api_observed == 1 rows in clean_task_support_ok SOCs
    clean_socs = set(base.loc[base["clean_task_support_ok"], "soc_code"])
    onet_to_target = onet_agg.set_index("onet_soc")["soc6_target"].to_dict()
    tasks_in_clean = tasks["onet_soc"].map(onet_to_target).isin(clean_socs)
    n_api_clean_nan = int((api_obs_mask & tasks_in_clean & tasks["ee_saved_pre_zero"].isna()).sum())
    assert n_api_clean_nan == 0, f"Found {n_api_clean_nan} NaN EconEvals rows among API tasks in clean SOCs"

    ee_merge_stats = {
        "econevals_source_valid_rows": n_ee_source_valid,
        "total_task_rows": int(len(tasks)),
        "task_time_hours_rows": int((tasks["weight_source"] == "task_time_hours").sum()),
        "onet_im_ft_fallback_rows": int((tasks["weight_source"] == "onet_im_ft_hosseini2026").sum()),
        "onet_im_ft_fallback_socs": int(len(fb_socs)),
        "onet_im_ft_fallback_employment": float(
            base.loc[base["weight_source"] == "onet_im_ft_hosseini2026", "employment_grid"].sum()
        ),
        "onet_task_statements_uniform_rows": int((tasks["weight_source"] == "onet_task_statements_uniform").sum()),
        "onet_task_statements_uniform_socs": int(len(ts_uniform_socs)),
        "onet_task_statements_uniform_employment": float(
            base.loc[base["weight_source"] == "onet_task_statements_uniform", "employment_grid"].sum()
        ),
        "d3_unbridged_specialty_rows_dropped_all": int(len(dropped_unbridged)),
        "d3_unbridged_specialty_rows_dropped_target": int(len(dropped_unbridged_target)),
        "d3_target_socs_with_unbridged_specialties_dropped": int(dropped_unbridged_target["soc6_target"].nunique()),
        "d3_target_socs_using_unbridged_fallback": int(len(unbridged_fallback_target_socs)),
        "d3_target_socs_using_unbridged_fallback_codes": unbridged_fallback_target_socs,
        "total_api_observed_task_rows": n_api_task_rows,
        "api_direct_econevals_matched_rows": n_api_ee_direct,
        "api_within_occ_mean_fallback_rows": n_api_ee_occ_fallback,
        "api_missing_econevals_omitted_upstream_rows": n_api_ee_omitted_upstream,
        "api_missing_econevals_unparsed_time_rows": n_api_ee_unparsed_time,
        "api_residual_nan_rows": n_api_ee_residual_nan,
        "api_clean_soc_residual_nan_rows": n_api_clean_nan,
        "all_tasks_direct_econevals_matched_rows": int(tasks["savings_fraction"].notna().sum()),
        "all_tasks_within_occ_mean_fallback_rows": int((tasks["savings_fraction"].isna() & occ_ee_mean.notna()).sum()),
        "all_tasks_residual_nan_rows": int(tasks["ee_saved_pre_zero"].isna().sum()),
    }

    return base, ee_merge_stats


def load_bls_attrition_and_titles(target_socs: list[str]) -> pd.DataFrame:
    """Extract annual ordinary attrition rate (BLS 2025-35 total separations rate =
    labor-force exits + occupational transfers) and occupation titles from BLS Table 1.10."""
    t10 = pd.read_excel(
        resolve_raw("employment_projections/2025_35/occupation.xlsx"),
        sheet_name="Table 1.10",
        skiprows=1,
    )
    t10 = t10[t10["Occupation type"] == "Line item"].copy()
    t10["soc_code"] = t10["2025 National Employment Matrix code"].astype(str).str.strip()
    t10["title"] = t10["2025 National Employment Matrix title"].astype(str).str.strip()
    for col, new_col in [
        ("Labor force exit rate, 2025\u201335 annual average", "bls_exit_rate"),
        ("Occupational transfer rate, 2025\u201335 annual average", "bls_transfer_rate"),
        ("Total occupational separations rate, 2025\u201335 annual average", "bls_sep_rate"),
        ("Labor force exits, 2025\u201335 annual average", "bls_exits_k"),
        ("Occupational transfers, 2025\u201335 annual average", "bls_transfers_k"),
        ("Occupational openings, 2025\u201335 annual average", "bls_gross_openings_k"),
        ("Employment change, numeric, 2025\u201335", "bls_emp_change_10yr_k"),
    ]:
        # Robust lookup for en-dash vs hyphen
        if col not in t10.columns:
            col_alt = col.replace("\u2013", "-")
            col = col_alt if col_alt in t10.columns else [c for c in t10.columns if c.startswith(col[:20])][0]
        t10[new_col] = pd.to_numeric(t10[col], errors="coerce")

    t10["q_attr_annual"] = t10["bls_sep_rate"] / 100.0
    t10["q_exit_annual"] = t10["bls_exit_rate"] / 100.0
    t10["bls_net_openings_annual"] = (t10["bls_exits_k"] + t10["bls_emp_change_10yr_k"] / 10.0) * 1000.0
    t10["bls_net_openings_annual"] = t10["bls_net_openings_annual"].clip(lower=0.0)
    t10["bls_gross_openings_annual"] = t10["bls_gross_openings_k"] * 1000.0

    # Also fallback titles from occupation_bridge for any SOC missing in BLS 2025-35
    bridge = pd.read_csv(resolve_crosswalk("occupation_bridge.csv"))
    br_titles = bridge.drop_duplicates("oews_soc").set_index("oews_soc")["oews_title"].to_dict()

    out = pd.DataFrame({"soc_code": target_socs}).merge(
        t10[
            [
                "soc_code",
                "title",
                "q_attr_annual",
                "q_exit_annual",
                "bls_net_openings_annual",
                "bls_gross_openings_annual",
            ]
        ],
        on="soc_code",
        how="left",
        validate="1:1",
    )
    out["title"] = out["title"].fillna(out["soc_code"].map(br_titles)).fillna(out["soc_code"])
    # Fill any missing attrition with median across observed SOCs
    med_attr = float(out["q_attr_annual"].median())
    out["q_attr_missing"] = out["q_attr_annual"].isna()
    out["q_attr_annual"] = out["q_attr_annual"].fillna(med_attr)
    out["q_exit_annual"] = out["q_exit_annual"].fillna(float(out["q_exit_annual"].median()))
    return out


def compute_dws_historical_displacement_benchmark() -> dict:
    """Compute historical occupation-level annual involuntary displacement rates
    from CPS DWS (2010-2024 IPUMS + Jan 2026 Census public microdata) as an
    empirical plausibility ceiling for implied Stage 1 incumbent loss rates."""
    # Use Jan 2026 CPS DWS public microdata (covers 2023-2025 3-year displacement window)
    j26 = pd.read_csv(
        ROOT / "jan26pub.csv",
        usecols=["PRDISPWK", "PES1OCD", "PTIO1OCD", "PEMLR", "PRTAGE", "PWSUPWGT"],
    )
    # PWSUPWGT has 4 implied decimals in Census public CPS files
    j26["w"] = pd.to_numeric(j26["PWSUPWGT"], errors="coerce").fillna(0.0) / 10000.0
    adults = j26[(j26["PRTAGE"] >= 20) & (j26["w"] > 0)].copy()

    # Employed population by current Census occupation code (denominator)
    emp = adults[adults["PEMLR"].isin([1, 2]) & (adults["PTIO1OCD"] > 0)]
    emp_occ = emp.groupby("PTIO1OCD")["w"].sum()

    # Displaced workers (PRDISPWK == 1 covers displaced in prior 3 calendar years 2023-2025)
    disp = adults[(adults["PRDISPWK"] == 1) & (adults["PES1OCD"] > 0)]
    disp_occ = disp.groupby("PES1OCD")["w"].sum()

    occ_df = pd.DataFrame({"emp": emp_occ, "disp_3yr": disp_occ}).fillna(0.0)
    # Require >= 50k employment for stable occupation rate
    occ_df = occ_df[occ_df["emp"] >= 50000.0].copy()
    occ_df["annual_disp_rate"] = (occ_df["disp_3yr"] / 3.0) / occ_df["emp"]

    # Also check historical 2010-2024 CPS DWS (includes Great Recession 2010 wave = mass-layoff stress)
    dws_hist = pd.read_csv(
        ROOT / "raw_data/cps_dws/cps_dws_extract.csv",
        usecols=["YEAR", "AGE", "EMPSTAT", "OCC", "DWSTAT", "DWOCC", "DWSUPPWT"],
    )
    dws_hist = dws_hist[(dws_hist["AGE"] >= 20) & (dws_hist["DWSUPPWT"] > 0)].copy()
    # Compute 2010 (Great Recession 2007-2009) and 2012-2024 occupation annual displacement rates
    rates_gr = []
    for yr in sorted(dws_hist["YEAR"].unique()):
        sub = dws_hist[dws_hist["YEAR"] == yr]
        e_y = sub[sub["EMPSTAT"].isin([10, 12]) & (sub["OCC"] > 0)].groupby("OCC")["DWSUPPWT"].sum()
        d_y = sub[(sub["DWSTAT"] == 1) & (sub["DWOCC"] > 0)].groupby("DWOCC")["DWSUPPWT"].sum()
        df_y = pd.DataFrame({"emp": e_y, "disp_3yr": d_y}).fillna(0.0)
        df_y = df_y[df_y["emp"] >= 50000.0]
        if len(df_y) > 0:
            r_y = (df_y["disp_3yr"] / 3.0) / df_y["emp"]
            rates_gr.append(
                {
                    "year": int(yr),
                    "n_occs": int(len(r_y)),
                    "p50": float(r_y.quantile(0.50)),
                    "p90": float(r_y.quantile(0.90)),
                    "p95": float(r_y.quantile(0.95)),
                    "p99": float(r_y.quantile(0.99)),
                    "max": float(r_y.max()),
                }
            )

    return {
        "jan2026_dws_2023_2025": {
            "n_displaced_raw": int(len(disp)),
            "weighted_displaced_3yr": float(disp["w"].sum()),
            "n_occs_ge_50k": int(len(occ_df)),
            "p50_annual_rate": float(occ_df["annual_disp_rate"].quantile(0.50)),
            "p90_annual_rate": float(occ_df["annual_disp_rate"].quantile(0.90)),
            "p95_annual_rate": float(occ_df["annual_disp_rate"].quantile(0.95)),
            "p99_annual_rate": float(occ_df["annual_disp_rate"].quantile(0.99)),
            "max_annual_rate": float(occ_df["annual_disp_rate"].max()),
        },
        "historical_waves_2010_2024": rates_gr,
    }


def solve_logistic_alpha(D_soc: np.ndarray, z_soc: np.ndarray, beta: float, target_X: float) -> tuple[float, np.ndarray]:
    """Solve sum_i D_i * sigmoid(alpha + beta * z_i) = target_X via Brent root-finding."""
    total_D = float(D_soc.sum())
    if target_X <= 0.0 or target_X >= total_D:
        raise ValueError(f"target_X={target_X} must lie strictly inside (0, {total_D})")
    if beta == 0.0:
        r0 = target_X / total_D
        alpha = float(np.log(r0 / (1.0 - r0)))
        return alpha, np.full_like(D_soc, r0, dtype=float)

    def f(alpha: float) -> float:
        return float(np.dot(D_soc, sigmoid(alpha + beta * z_soc)) - target_X)

    lo, hi = -40.0, 40.0
    while f(lo) > 0:
        lo -= 20.0
    while f(hi) < 0:
        hi += 20.0
    alpha = float(brentq(f, lo, hi, xtol=1e-13, rtol=1e-13, maxiter=200))
    r_soc = sigmoid(alpha + beta * z_soc)
    return alpha, r_soc


def run_lightcast_posting_curvature_check(soc_df: pd.DataFrame) -> dict:
    """Empirical demand-side diagnostic: test whether 2024-2025 (vs 2022-2023)
    Lightcast national new-ad growth exhibits linear vs convex curvature in cleaned a_i.
    Maps postings destination_soc through licensed_soc_bridge.csv and reports the clean
    non-duplicated primary specification (exact + 7 OEWS composites + 1 collapsed 25-1099
    postsecondary aggregate) alongside full bridge sensitivity variants.
    Explicitly reported as hiring-demand shape evidence, distinct from causal layoffs."""
    p = pq.read_table(
        resolve_lightcast_parquet("20261002T153532Z/postings_monthly_national.parquet"),
        columns=["month", "destination_soc", "new_ads", "active_ads"],
    ).to_pandas()
    p["year"] = pd.to_datetime(p["month"]).dt.year
    pre_src = p[p["year"].isin([2022, 2023])].groupby("destination_soc")["new_ads"].sum()
    post_src = p[p["year"].isin([2024, 2025])].groupby("destination_soc")["new_ads"].sum()

    lbr = pd.read_csv(resolve_crosswalk("licensed_soc_bridge.csv"))
    lbr_valid = lbr[lbr["soc_code"].notna()].copy()

    exp_cols = ["a_api_ee_clean", "a_api_auto_ee_clean", "a_api_work_clean", "a_claude_work_clean"]
    base_cols = ["soc_code", "employment_grid", *exp_cols, "clean_task_support_ok"]
    total_grid_emp = float(soc_df["employment_grid"].sum())

    def evaluate_frame(frame: pd.DataFrame) -> dict:
        sub = frame[(frame["pre_ads"] >= 500) & (frame["post_ads"] >= 500) & (frame["employment_grid"] > 0)].copy()
        sub["dlog_ads"] = np.log(sub["post_ads"] / sub["pre_ads"])
        emp_cov = float(sub["employment_grid"].sum())
        w = sub["employment_grid"].values.astype(np.float64)
        w = w / w.sum()
        y = sub["dlog_ads"].values.astype(np.float64)
        n = len(y)

        def fit_reg(X_m: np.ndarray, y_v: np.ndarray, w_v: np.ndarray | None = None) -> dict:
            k = X_m.shape[1]
            if w_v is None:
                wt = np.full(n, 1.0 / n, dtype=np.float64)
            else:
                wt = w_v / w_v.sum()
            sw = np.sqrt(wt)
            Xw = X_m * sw[:, None]
            yw = y_v * sw
            XtX_inv = np.linalg.pinv(Xw.T @ Xw)
            beta = XtX_inv @ (Xw.T @ yw)
            resid = y_v - X_m @ beta
            y_bar = float(np.sum(wt * y_v))
            r2 = 1.0 - float(np.sum(wt * resid**2) / np.sum(wt * (y_v - y_bar) ** 2))
            if w_v is None:
                s2 = float(np.sum(resid**2) / max(n - k, 1))
                XtX_raw_inv = np.linalg.pinv(X_m.T @ X_m)
                se_class = np.sqrt(np.maximum(np.diag(s2 * XtX_raw_inv), 1e-18))
                meat = (X_m * (resid**2)[:, None]).T @ X_m
                se_hc1 = np.sqrt(np.maximum(np.diag((n / max(n - k, 1)) * (XtX_raw_inv @ meat @ XtX_raw_inv)), 1e-18))
            else:
                s2_w = float(np.sum(wt * resid**2) * (n / max(n - k, 1)))
                se_class = np.sqrt(np.maximum(np.diag((s2_w / n) * XtX_inv), 1e-18))
                wx_e = (wt * resid)[:, None] * X_m
                meat = wx_e.T @ wx_e
                se_hc1 = np.sqrt(np.maximum(np.diag((n / max(n - k, 1)) * (XtX_inv @ meat @ XtX_inv)), 1e-18))
            t_class = beta / se_class
            p_class = 2.0 * (1.0 - stats.t.cdf(np.abs(t_class), df=max(n - k, 1)))
            t_hc1 = beta / se_hc1
            p_hc1 = 2.0 * (1.0 - stats.t.cdf(np.abs(t_hc1), df=max(n - k, 1)))
            return {
                "beta": beta,
                "r2": r2,
                "se_class": se_class,
                "p_class": p_class,
                "se_hc1": se_hc1,
                "p_hc1": p_hc1,
            }

        spec_res = {}
        for col in exp_cols:
            x = sub[col].values.astype(np.float64)
            x_w_mean = float(np.sum(w * x))
            x_w_sd = float(np.sqrt(np.sum(w * (x - x_w_mean) ** 2)))
            x_ols_sd = float(np.std(x, ddof=1))

            X1 = np.column_stack([np.ones_like(x), x])
            X2 = np.column_stack([np.ones_like(x), x, x**2])

            wls1 = fit_reg(X1, y, w)
            wls2 = fit_reg(X2, y, w)
            ols1 = fit_reg(X1, y, None)
            ols2 = fit_reg(X2, y, None)

            pos = sub[sub[col] > 0].copy()
            pos["q_bin"] = pd.qcut(pos[col], q=4, labels=["Q1_low", "Q2", "Q3", "Q4_high"])
            q_means = {}
            for qb, g in pos.groupby("q_bin", observed=False):
                q_means[str(qb)] = {
                    "n_socs": int(len(g)),
                    "mean_a": float(np.average(g[col], weights=g["employment_grid"])),
                    "mean_dlog_ads": float(np.average(g["dlog_ads"], weights=g["employment_grid"])),
                }
            zero_g = sub[sub[col] == 0]
            q_means["zero_exposure"] = {
                "n_socs": int(len(zero_g)),
                "mean_a": 0.0,
                "mean_dlog_ads": float(np.average(zero_g["dlog_ads"], weights=zero_g["employment_grid"]))
                if len(zero_g) > 0
                else np.nan,
            }
            spec_res[col] = {
                "n_socs": int(len(sub)),
                "emp_covered": emp_cov,
                "emp_coverage_share": emp_cov / total_grid_emp if total_grid_emp > 0 else 0.0,
                "x_w_mean": x_w_mean,
                "x_w_sd": x_w_sd,
                "x_ols_sd": x_ols_sd,
                "linear_slope": float(wls1["beta"][1]),
                "linear_slope_per_1sd": float(wls1["beta"][1] * x_w_sd),
                "linear_se_class": float(wls1["se_class"][1]),
                "linear_p_class": float(wls1["p_class"][1]),
                "linear_se_hc1": float(wls1["se_hc1"][1]),
                "linear_p_hc1": float(wls1["p_hc1"][1]),
                "linear_r2": float(wls1["r2"]),
                "quad_linear_term": float(wls2["beta"][1]),
                "quad_sq_term": float(wls2["beta"][2]),
                "quad_sq_se_class": float(wls2["se_class"][2]),
                "quad_sq_p_class": float(wls2["p_class"][2]),
                "quad_sq_se_hc1": float(wls2["se_hc1"][2]),
                "quad_sq_p_hc1": float(wls2["p_hc1"][2]),
                "quad_r2": float(wls2["r2"]),
                "ols_linear_slope": float(ols1["beta"][1]),
                "ols_linear_slope_per_1sd": float(ols1["beta"][1] * x_ols_sd),
                "ols_linear_se_class": float(ols1["se_class"][1]),
                "ols_linear_p_class": float(ols1["p_class"][1]),
                "ols_linear_se_hc1": float(ols1["se_hc1"][1]),
                "ols_linear_p_hc1": float(ols1["p_hc1"][1]),
                "ols_linear_r2": float(ols1["r2"]),
                "ols_quad_linear_term": float(ols2["beta"][1]),
                "ols_quad_sq_term": float(ols2["beta"][2]),
                "ols_quad_sq_p_class": float(ols2["p_class"][2]),
                "ols_quad_sq_p_hc1": float(ols2["p_hc1"][2]),
                "ols_quad_r2": float(ols2["r2"]),
                "bin_means": q_means,
            }
        return spec_res

    clean_df = soc_df.loc[soc_df["clean_task_support_ok"], base_cols].copy()

    # Spec A: exact 2018 SOCs + 7 documented 1:1 OEWS composites (excludes 25-1099)
    lbr_1to1 = lbr_valid[
        lbr_valid["mapping_status"].isin(["exact_2018_soc", "documented_soc_to_oews_composite"])
    ].copy()
    lbr_1to1["pre_w"] = lbr_1to1["source_soc"].map(pre_src).fillna(0.0) * lbr_1to1["weight"]
    lbr_1to1["post_w"] = lbr_1to1["source_soc"].map(post_src).fillna(0.0) * lbr_1to1["weight"]
    df_exact_7 = clean_df.copy()
    df_exact_7["pre_ads"] = df_exact_7["soc_code"].map(lbr_1to1.groupby("soc_code")["pre_w"].sum()).fillna(0.0)
    df_exact_7["post_ads"] = df_exact_7["soc_code"].map(lbr_1to1.groupby("soc_code")["post_w"].sum()).fillna(0.0)

    # Spec B (PRIMARY): exact + 7 composites + 25-1099 collapsed into 1 employment-weighted observation
    ps_socs = set(
        lbr_valid.loc[lbr_valid["mapping_status"] == "employment_weighted_postsecondary_aggregate", "soc_code"]
    )
    ps_sub = clean_df[clean_df["soc_code"].isin(ps_socs) & (clean_df["employment_grid"] > 0)].copy()
    ps_emp = float(ps_sub["employment_grid"].sum())
    ps_row_dict = {
        "soc_code": "25-1099",
        "employment_grid": ps_emp,
        "clean_task_support_ok": True,
        "pre_ads": float(pre_src.get("25-1099", 0.0)),
        "post_ads": float(post_src.get("25-1099", 0.0)),
    }
    for col in exp_cols:
        ps_row_dict[col] = float(np.average(ps_sub[col], weights=ps_sub["employment_grid"])) if ps_emp > 0 else 0.0
    df_collapsed = pd.concat([df_exact_7, pd.DataFrame([ps_row_dict])], ignore_index=True)

    # Spec C: full licensed_soc_bridge with 25-1099 proportionally weighted across 37 25-1xxx SOCs
    lbr_full = lbr_valid.copy()
    lbr_full["pre_w"] = lbr_full["source_soc"].map(pre_src).fillna(0.0) * lbr_full["weight"]
    lbr_full["post_w"] = lbr_full["source_soc"].map(post_src).fillna(0.0) * lbr_full["weight"]
    df_full = clean_df.copy()
    df_full["pre_ads"] = df_full["soc_code"].map(lbr_full.groupby("soc_code")["pre_w"].sum()).fillna(0.0)
    df_full["post_ads"] = df_full["soc_code"].map(lbr_full.groupby("soc_code")["post_w"].sum()).fillna(0.0)

    # Spec D: legacy unbridged direct destination_soc match for audit comparison
    df_unbridged = clean_df.copy()
    df_unbridged["pre_ads"] = df_unbridged["soc_code"].map(pre_src).fillna(0.0)
    df_unbridged["post_ads"] = df_unbridged["soc_code"].map(post_src).fillna(0.0)

    res_collapsed = evaluate_frame(df_collapsed)
    res_exact_7 = evaluate_frame(df_exact_7)
    res_full = evaluate_frame(df_full)
    res_unbridged = evaluate_frame(df_unbridged)

    results = dict(res_collapsed)
    results["primary_bridge_spec"] = "bridged_exact_plus_7_composites_plus_25_1099_collapsed"
    results["bridge_sensitivity"] = {
        "bridged_exact_plus_7_composites_plus_25_1099_collapsed": res_collapsed,
        "bridged_exact_plus_7_composites": res_exact_7,
        "bridged_full_with_25_1099": res_full,
        "unbridged_direct": res_unbridged,
    }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage 1 displacement exposure and logistic scenarios.")
    parser.add_argument(
        "--with-dws-ceiling",
        action="store_true",
        help="Optionally compute the uncited CPS DWS historical displacement ceiling diagnostic.",
    )
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load canonical public 584-CZ x 782-SOC employment grid (decoupled from legacy cz_inputs.csv)
    lbr = pd.read_csv(resolve_crosswalk("licensed_soc_bridge.csv"))
    soc_codes = sorted(lbr["soc_code"].dropna().astype(str).unique().tolist())
    cz_in = pd.read_csv(
        resolve_crosswalk("cz_soc_employment_584x782.csv"),
        usecols=["cz_id", "soc_code", "employment"],
    )
    cz_ids = sorted(cz_in["cz_id"].astype(str).unique().tolist())
    assert len(cz_ids) == 584 and len(soc_codes) == 782

    E_piv = (
        cz_in.pivot(index="cz_id", columns="soc_code", values="employment")
        .reindex(index=cz_ids, columns=soc_codes)
        .fillna(0.0)
    )
    E_mat = E_piv.values.astype(np.float64)
    assert np.isfinite(E_mat).all(), "Non-finite values in E_mat"
    soc_emp = pd.Series(E_mat.sum(axis=0), index=soc_codes)

    raw_aei_present = (ROOT / "raw_data/aei/aei_1p_api_2026-06-26.csv").exists() or (
        ROOT / "data/raw/aei/aei_1p_api_2026-06-26.csv"
    ).exists()
    if is_public_smoke_mode() and not raw_aei_present:
        soc_df = pd.read_csv(resolve_crosswalk("soc_exposure_and_attrition.csv"))
        soc_df = soc_df.set_index("soc_code").reindex(soc_codes).reset_index()
        ee_merge_stats = {"mode": "public_smoke_precomputed_public_stage1_exposure"}
    else:
        soc_df, ee_merge_stats = build_clean_soc_exposure(soc_codes, soc_emp)
        bls_df = load_bls_attrition_and_titles(soc_codes)
        soc_df = soc_df.merge(bls_df, on="soc_code", how="left", validate="1:1")

    # Optional CPS DWS historical displacement ceiling (opt-in only; uncited in manuscript)
    if args.with_dws_ceiling:
        dws_bench = compute_dws_historical_displacement_benchmark()
        dws_p99_2026 = dws_bench["jan2026_dws_2023_2025"]["p99_annual_rate"]
        dws_p99_gr2010 = next(
            (w["p99"] for w in dws_bench["historical_waves_2010_2024"] if w["year"] == 2010), 0.15
        )
    else:
        dws_bench = None
        dws_p99_2026 = np.nan
        dws_p99_gr2010 = np.nan

    exp_variants = [
        "a_api_ee_clean",
        "a_api_auto_ee_clean",
        "a_api_work_clean",
        "a_claude_work_clean",
        "a_combined_work_clean",
        "a_august_raw",
    ]

    # Compute D stocks under each exposure definition
    for col in exp_variants:
        soc_df[f"D_{col}"] = soc_df["employment_grid"] * soc_df[col]

    # Save soc-level exposure & attrition table
    soc_df.to_csv(OUT_DIR / "soc_exposure_and_attrition.csv", index=False)

    # Macro severity rungs (explicit national entrant targets X)
    # 300k (early-adoption pace ~25k/mo), 1.5M (15M over 10 yrs), 3.0M (15M compressed into 5 yrs)
    X_rungs = [300_000.0, 1_500_000.0, 3_000_000.0]
    betas = [0.0, 4.0, 8.0]

    # Run scenarios for primary (a_api_ee_clean) and comparators
    scenario_rows = []
    top_occ_rows = []
    saved_N_soc: dict[str, np.ndarray] = {}

    E_soc = soc_df["employment_grid"].values
    q_attr = soc_df["q_attr_annual"].values

    for exp_name in exp_variants:
        a_vec = soc_df[exp_name].values
        D_soc = E_soc * a_vec
        D_total = float(D_soc.sum())
        if exp_name == "a_api_ee_clean":
            assert 3_000_000.0 < 0.99 * D_total, f"3.0M infeasible under a_api_ee_clean: D_total={D_total}"
        # Realization modes:
        #   lam=0 (PRIMARY): dimensionally pure exposure logistic r_o = sigmoid(alpha + beta * E_o)
        #   lam=1 (SENSITIVITY): horizon-consistent annual pace minus attrition (both in yr^-1, H=5yr):
        #                        z_o = E_o - H * delta_o  <=>  beta * z_o = (beta * H) * (E_o / H - delta_o)
        #                        We evaluate H=5yr (5 * delta_o capped gently via excess pace) AND H=1yr comparison.
        #                        Specifically, z_o = (E_o / 5.0) - delta_o scaled by 5.0 => E_o - 5.0 * delta_o
        #                        gives exact annual-rate units (both E_o/5 and delta_o in yr^-1)!
        mode_specs = [("lam0", a_vec, 0.0)]
        if exp_name != "a_august_raw":
            mode_specs.append(("attr5yr", a_vec - 5.0 * q_attr, 5.0))
        for mode_tag, z_vec, h_adopt in mode_specs:
            for X in X_rungs:
                if X >= 0.99 * D_total:
                    continue
                for beta in betas:
                    alpha, r_soc = solve_logistic_alpha(D_soc, z_vec, beta, X)
                    N_soc = D_soc * r_soc
                    inc_rate = np.divide(N_soc, E_soc, out=np.zeros_like(N_soc), where=E_soc > 0)
                    err = abs(float(N_soc.sum()) - X)
                    assert err < 1e-6, f"Root error too large: {err}"

                    key = f"{exp_name}__{mode_tag}__X{int(X//1000)}k__b{int(beta)}"
                    # Save key primary & comparison N vectors for Stage 3
                    if exp_name in [
                        "a_api_ee_clean",
                        "a_api_auto_ee_clean",
                        "a_api_work_clean",
                        "a_claude_work_clean",
                        "a_combined_work_clean",
                    ]:
                        saved_N_soc[key] = N_soc

                    pos_mask = D_soc > 0
                    top_idx = np.argsort(inc_rate)[::-1][:10]
                    scenario_rows.append(
                        {
                            "scenario_key": key,
                            "exposure_variant": exp_name,
                            "realization_mode": mode_tag,
                            "adopt_horizon_yr": h_adopt,
                            "target_X": X,
                            "beta": beta,
                            "alpha": alpha,
                            "total_D_stock": D_total,
                            "mean_r_of_D": X / D_total,
                            "r_min_pos": float(r_soc[pos_mask].min()),
                            "r_max_pos": float(r_soc[pos_mask].max()),
                            "inc_rate_p50_pos": float(np.median(inc_rate[pos_mask])),
                            "inc_rate_p95_pos": float(np.quantile(inc_rate[pos_mask], 0.95)),
                            "inc_rate_p99_pos": float(np.quantile(inc_rate[pos_mask], 0.99)),
                            "inc_rate_max": float(inc_rate.max()),
                            "top1_soc": soc_codes[top_idx[0]],
                            "top1_title": str(soc_df.iloc[top_idx[0]]["title"]),
                            "n_socs_above_dws2026_p99": int((inc_rate > dws_p99_2026).sum()) if np.isfinite(dws_p99_2026) else -1,
                            "n_socs_above_gr2010_p99": int((inc_rate > dws_p99_gr2010).sum()) if np.isfinite(dws_p99_gr2010) else -1,
                            "mass_conservation_err": err,
                        }
                    )
                    if X in [300_000.0, 1_500_000.0, 3_000_000.0] and beta in [0.0, 4.0, 8.0]:
                        for rank_i, idx in enumerate(top_idx, 1):
                            top_occ_rows.append(
                                {
                                    "scenario_key": key,
                                    "exposure_variant": exp_name,
                                    "realization_mode": mode_tag,
                                    "adopt_horizon_yr": h_adopt,
                                    "target_X": X,
                                    "beta": beta,
                                    "rank": rank_i,
                                    "soc_code": soc_codes[idx],
                                    "title": str(soc_df.iloc[idx]["title"]),
                                    "employment": float(E_soc[idx]),
                                    "a_i": float(a_vec[idx]),
                                    "q_attr_annual": float(q_attr[idx]),
                                    "r_i": float(r_soc[idx]),
                                    "incumbent_loss_rate": float(inc_rate[idx]),
                                    "entrants_N": float(N_soc[idx]),
                                }
                            )

    scen_df = pd.DataFrame(scenario_rows)
    scen_df.to_csv(OUT_DIR / "logistic_scenarios_summary.csv", index=False)
    pd.DataFrame(top_occ_rows).to_csv(OUT_DIR / "top_occupations_by_scenario.csv", index=False)

    # Lightcast posting curvature diagnostic
    curv = run_lightcast_posting_curvature_check(soc_df)
    (OUT_DIR / "lightcast_posting_curvature.json").write_text(json.dumps(curv, indent=2))

    # Save compact Stage 1 NPZ for Stage 3
    np.savez_compressed(
        OUT_DIR / "stage1_arrays.npz",
        cz_ids=np.array(cz_ids, dtype="<U8"),
        soc_codes=np.array(soc_codes, dtype="<U10"),
        E=E_mat,
        a_api_ee_clean=soc_df["a_api_ee_clean"].values,
        a_api_auto_ee_clean=soc_df["a_api_auto_ee_clean"].values,
        a_api_ee_min=soc_df["a_api_ee_min"].values,
        a_api_ee_max=soc_df["a_api_ee_max"].values,
        a_api_work_clean=soc_df["a_api_work_clean"].values,
        a_claude_work_clean=soc_df["a_claude_work_clean"].values,
        a_combined_work_clean=soc_df["a_combined_work_clean"].values,
        a_august_raw=soc_df["a_august_raw"].values,
        q_attr_annual=q_attr,
        bls_net_openings_annual=soc_df["bls_net_openings_annual"].fillna(0.0).values,
        bls_gross_openings_annual=soc_df["bls_gross_openings_annual"].fillna(0.0).values,
        **{f"N__{k}": v for k, v in saved_N_soc.items()},
    )

    # Audit receipt
    landmine_socs = [
        "27-2091",
        "33-9094",
        "11-1031",
        "39-4012",
        "35-2014",
        "15-1252",
        "43-3031",
        "43-4171",
        "41-2031",
        "41-2011",
        "43-9021",
    ]
    landmine_audit = soc_df[soc_df["soc_code"].isin(landmine_socs)][
        [
            "soc_code",
            "title",
            "employment_grid",
            "n_tasks",
            "clean_task_support_ok",
            "a_august_raw",
            "a_api_ee_clean",
            "a_api_ee_min",
            "a_api_ee_max",
            "a_api_work_clean",
            "a_claude_work_clean",
            "q_attr_annual",
        ]
    ].to_dict("records")

    ts_uniform_df = (
        soc_df[soc_df["weight_source"] == "onet_task_statements_uniform"]
        .sort_values("employment_grid", ascending=False)[
            ["soc_code", "title", "employment_grid", "n_tasks", "n_api_reached", "a_api_ee_clean"]
        ]
        .copy()
    )
    ts_uniform_df["n_api_reached"] = ts_uniform_df["n_api_reached"].fillna(0.0)
    ts_uniform_audit = {
        "n_socs": int(len(ts_uniform_df)),
        "total_employment": float(ts_uniform_df["employment_grid"].sum()),
        "socs": ts_uniform_df.to_dict("records"),
    }

    low_sup_df = (
        soc_df[~soc_df["clean_task_support_ok"]]
        .sort_values("employment_grid", ascending=False)[
            ["soc_code", "title", "employment_grid", "n_tasks", "weight_source"]
        ]
        .copy()
    )
    low_sup_df["weight_source"] = low_sup_df["weight_source"].fillna("none")
    low_sup_audit = {
        "n_socs_total": int(len(low_sup_df)),
        "n_socs_with_1_to_4_tasks": int((low_sup_df["n_tasks"] > 0).sum()),
        "n_socs_with_0_tasks": int((low_sup_df["n_tasks"] == 0).sum()),
        "total_employment": float(low_sup_df["employment_grid"].sum()),
        "socs": low_sup_df.to_dict("records"),
    }

    receipt = {
        "grid_shape": [len(cz_ids), len(soc_codes)],
        "total_employment": float(E_mat.sum()),
        "econevals_merge_audit": ee_merge_stats,
        "onet_task_statements_uniform_fallback_audit": ts_uniform_audit,
        "low_support_zeroed_socs_audit": low_sup_audit,
        "frechet_bounds_emp_weighted": {
            "a_api_ee_clean_primary": float(np.average(soc_df["a_api_ee_clean"], weights=E_soc)),
            "a_api_auto_ee_min": float(np.average(soc_df["a_api_ee_min"], weights=E_soc)),
            "a_api_auto_ee_clean": float(np.average(soc_df["a_api_auto_ee_clean"], weights=E_soc)),
            "a_api_auto_ee_max": float(np.average(soc_df["a_api_ee_max"], weights=E_soc)),
            "corr_primary_vs_auto_frechet_pearson": float(soc_df["a_api_ee_clean"].corr(soc_df["a_api_auto_ee_clean"])),
            "corr_primary_vs_auto_frechet_spearman": float(
                soc_df["a_api_ee_clean"].corr(soc_df["a_api_auto_ee_clean"], method="spearman")
            ),
            "a_api_work_clean": float(np.average(soc_df["a_api_work_clean"], weights=E_soc)),
            "a_api_work_min": float(np.average(soc_df["a_api_work_min"], weights=E_soc)),
            "a_api_work_max": float(np.average(soc_df["a_api_work_max"], weights=E_soc)),
        },
        "exposure_coverage_summary": {
            col: {
                "n_positive_socs": int((soc_df[col] > 0).sum()),
                "emp_weighted_mean": float(np.average(soc_df[col], weights=E_soc)),
                "total_D_stock": float((E_soc * soc_df[col].values).sum()),
                "max_a": float(soc_df[col].max()),
                "top3_socs": soc_df.nlargest(3, col)[["soc_code", "title", col]].to_dict("records"),
            }
            for col in exp_variants
        },
        "landmine_audit": landmine_audit,
        "dws_displacement_benchmark": dws_bench,
        "max_mass_conservation_err": float(scen_df["mass_conservation_err"].max()),
        "n_scenarios_computed": int(len(scen_df)),
    }
    (OUT_DIR / "stage1_receipt.json").write_text(json.dumps(receipt, indent=2))
    print("Stage 1 complete. Receipt summary:")
    print(json.dumps({k: receipt[k] for k in ["grid_shape", "total_employment", "max_mass_conservation_err", "n_scenarios_computed"]}, indent=2))
    print("\nExposure coverage comparison:")
    for col, info in receipt["exposure_coverage_summary"].items():
        top3 = [(r["soc_code"], r["title"][:28], round(r[col], 4)) for r in info["top3_socs"]]
        print(f"  {col:22s}: n_pos={info['n_positive_socs']:3d}, mean={info['emp_weighted_mean']:.4f}, D={info['total_D_stock']/1e6:6.2f}M, top3={top3}")
    print("\nLandmine audit (raw August vs clean workplace-qualified):")
    print(pd.DataFrame(landmine_audit).to_string(index=False))
    if dws_bench is not None:
        print("\nDWS Jan 2026 benchmark:", json.dumps(dws_bench["jan2026_dws_2023_2025"], indent=2))
    else:
        print("\nDWS ceiling diagnostic skipped (pass --with-dws-ceiling to compute).")


if __name__ == "__main__":
    main()
