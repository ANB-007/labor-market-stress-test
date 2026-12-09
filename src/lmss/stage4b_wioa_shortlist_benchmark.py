"""
Stage 4b: Out-of-Sample Commuting-Zone WIOA Training-List Benchmark (2023-2025 Post-Gap Cohort).

Evaluates origin-tailored training lists (from the strictly pre-2023 Empirical
Bayes matrix P_eb_assess_2010_2022) against uniform commuting-zone WIOA
"in-demand" lists (top-K destinations by native CZ vacancies V, CZ employment E,
CZ net openings K_net, and strictly pre-2023 CZ Lightcast 2021-2022 hiring
volume as a same-sample benchmark) on the reemployed workers from Section 3.1's
exact 2023-2025 employment-gap cohort (gap >= 1 month).

Evaluates both:
  - Cross-occupation switches (own occupation excluded; conservative test and
    AI-contraction case), and
  - All reemployed post-gap moves (own occupation allowed; skills-upgrading
    re-entry case for non-AI or resilient jobs).

Also evaluates low-exposure (E_d <= 0.10) and step-down (E_d < E_o) screens on
post-gap switches, 500-draw CZ-clustered bootstrap 95% CIs across all 584 CZs,
and robustness panels (gap >= 2 months, all switches including zero-gap moves,
strict single-CZ cities, 2025-only post-gap, 2025 same-CZ post-gap stayers,
pre-2025 gap-return EB on 2025, and V_cz > 0 local-presence screening).

Inputs:
  - raw_data/lightcast/releases/historical_city_quality_20261022_pre_ai_v1/historical_city_recovery_quality_counts.parquet
  - raw_data/lightcast/releases/observed_destination_city_20261023_v1/destination_city_outcomes.parquet
  - outputs/foundation/crosswalks/lightcast_city_to_cz_crosswalk.csv
  - outputs/stress_test/cohort/cohort_2025_v4_collision/routes/licensed_soc_bridge.csv
  - outputs/lmss/stage1/soc_exposure_and_attrition.csv
  - outputs/lmss/stage2/stage2_routes.npz
  - outputs/lmss/stage3/stage3_cell_outputs.npz

Outputs:
  - outputs/lmss/stage4/wioa_shortlist_benchmark_2025.csv
  - outputs/lmss/stage4/wioa_shortlist_curve_2025.csv
  - outputs/lmss/stage4/wioa_shortlist_low_exposure_2025.csv
  - outputs/lmss/stage4/wioa_shortlist_benchmark_receipt.json
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import sparse

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common.lightcast_geo import (
    CITY_TO_CZ_CROSSWALK_PATH,
    load_city_to_cz_lookup,
    load_single_cz_states,
    map_state_city_to_cz,
)
from src.lmss.paths import (
    OUT_ROOT,
    resolve_crosswalk,
    resolve_lightcast_parquet,
)
from src.lmss.stage3_absorption import _safe_theta

OUT_DIR = OUT_ROOT / "stage4"
OUT_DIR.mkdir(parents=True, exist_ok=True)

HIST_2021_2024_PATH = resolve_lightcast_parquet(
    "historical_city_quality_20261022_pre_ai_v1/historical_city_recovery_quality_counts.parquet"
)
OBS_2025_PATH = resolve_lightcast_parquet(
    "observed_destination_city_20261023_v1/destination_city_outcomes.parquet"
)
BRIDGE_PATH = resolve_crosswalk("licensed_soc_bridge.csv")
STAGE1_EXP_CSV = OUT_ROOT / "stage1/soc_exposure_and_attrition.csv"
STAGE2_NPZ = OUT_ROOT / "stage2/stage2_routes.npz"
STAGE3_NPZ = OUT_ROOT / "stage3/stage3_cell_outputs.npz"
STAGE3_RECEIPT = OUT_ROOT / "stage3/stage3_receipt.json"

KS = [5, 10, 20, 25, 50, 100]
CURVE_KS = [1, 2, 3, 4, 5, 7, 10, 15, 20, 25, 35, 50, 70, 100, 140, 200, 300, 400, 500]
N_BOOT = 500
BOOT_SEED = 20261130


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_strict_city_to_cz_lookup(
    crosswalk_path: Path = CITY_TO_CZ_CROSSWALK_PATH,
) -> dict[str, str]:
    """Load strictly single-CZ city mappings (candidate_cz_count == 1)."""
    lu = pd.read_csv(crosswalk_path, dtype=str, keep_default_na=False)
    resolved = lu[(lu["cz_id"] != "") & (lu["candidate_cz_count"] == "1")].copy()
    keys = resolved["state"].str.upper().str.strip() + "|" + resolved["city_key"].str.strip()
    return dict(zip(keys, resolved["cz_id"].str.strip()))


def build_bridge(soc_codes: list[str]):
    br = pd.read_csv(BRIDGE_PATH)
    soc_to_idx = {s: i for i, s in enumerate(soc_codes)}
    br = br[br["soc_code"].isin(soc_to_idx)].copy()
    src_map: dict[str, list[tuple[int, float]]] = {}
    for row in br.itertuples(index=False):
        src_map.setdefault(str(row.source_soc), []).append(
            (soc_to_idx[str(row.soc_code)], float(row.weight))
        )
    for k, lst in src_map.items():
        tot = sum(w for _, w in lst)
        if tot > 0:
            src_map[k] = [(idx, w / tot) for idx, w in lst]
    direct = {
        k: v[0][0]
        for k, v in src_map.items()
        if len(v) == 1 and abs(v[0][1] - 1.0) < 1e-12
    }
    multi = {k: v for k, v in src_map.items() if k not in direct}
    return direct, multi, src_map


def _local_bridge_weights(
    lst: list[tuple[int, float]],
    E_cz_row: np.ndarray | None,
) -> list[tuple[int, float]]:
    """Allocate a 1-to-many source SOC proportionally to local CZ employment when available."""
    if len(lst) == 1 or E_cz_row is None:
        return lst
    idxs = [idx for idx, _ in lst]
    loc_e = np.array([float(E_cz_row[idx]) for idx in idxs], dtype=np.float64)
    tot_e = float(loc_e.sum())
    if tot_e > 0.0:
        return [(idx, float(e / tot_e)) for idx, e in zip(idxs, loc_e)]
    return lst


def build_sparse_cz_list(
    n_cz: int,
    n_soc: int,
    cz_parts: list[np.ndarray],
    o_parts: list[np.ndarray],
    d_parts: list[np.ndarray],
    w_parts: list[np.ndarray],
) -> list[sparse.csr_matrix]:
    """Assemble a list of n_cz (n_soc, n_soc) CSR matrices from flat COO chunks."""
    if not cz_parts:
        return [sparse.csr_matrix((n_soc, n_soc), dtype=np.float64) for _ in range(n_cz)]
    cz_all = np.concatenate(cz_parts)
    o_all = np.concatenate(o_parts)
    d_all = np.concatenate(d_parts)
    w_all = np.concatenate(w_parts)

    order = np.argsort(cz_all, kind="mergesort")
    cz_all = cz_all[order]
    o_all = o_all[order]
    d_all = d_all[order]
    w_all = w_all[order]

    bounds = np.searchsorted(cz_all, np.arange(n_cz + 1))
    mats: list[sparse.csr_matrix] = []
    for ci in range(n_cz):
        lo, hi = int(bounds[ci]), int(bounds[ci + 1])
        if lo == hi:
            mats.append(sparse.csr_matrix((n_soc, n_soc), dtype=np.float64))
        else:
            mat = sparse.coo_matrix(
                (w_all[lo:hi], (o_all[lo:hi], d_all[lo:hi])),
                shape=(n_soc, n_soc),
                dtype=np.float64,
            ).tocsr()
            mat.sum_duplicates()
            mats.append(mat)
    return mats


def accumulate_all_cz_counts(
    soc_codes: list[str],
    cz_to_idx: dict[str, int],
    E_cz: np.ndarray,
    city_lookup: dict[str, str],
    strict_lookup: dict[str, str],
    single_cz_states: dict[str, str],
) -> dict[str, object]:
    """Single-pass accumulation of:
      1. Strictly pre-2023 (2021-2022) CZ hiring benchmark (event_month <= 2022 and start <= 2022).
      2. Primary 2023-2025 post-gap (gap >= 1 month) CZ transitions (matching Section 3.1's cohort).
      3. Robustness slices: gap >= 2 months, all 2023-2025 moves incl. zero-gap, strict single-CZ
         cities (gap >= 1), 2025-only (gap >= 1), and 2025 same-CZ stayers (gap >= 1).
    """
    n_soc = len(soc_codes)
    n_cz = len(cz_to_idx)
    direct, _, src_map = build_bridge(soc_codes)

    hist_dest_nat = np.zeros(n_soc, dtype=np.float64)
    hist_dest_cz = np.zeros((n_cz, n_soc), dtype=np.float64)
    tot_pre_nat = 0.0
    tot_pre_cz = 0.0

    c2325_nat_gap1 = np.zeros((n_soc, n_soc), dtype=np.float64)
    c2325_nat_gap2 = np.zeros((n_soc, n_soc), dtype=np.float64)
    c2325_nat_all = np.zeros((n_soc, n_soc), dtype=np.float64)

    buckets: dict[str, tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[np.ndarray]]] = {
        "cz_gap1": ([], [], [], []),
        "cz_gap2": ([], [], [], []),
        "cz_all_incl_zero": ([], [], [], []),
        "cz_gap1_strict": ([], [], [], []),
        "cz_25_gap1": ([], [], [], []),
        "cz_25_same_gap1": ([], [], [], []),
    }

    def _append(key: str, ci: np.ndarray, oi: np.ndarray, di: np.ndarray, wi: np.ndarray) -> None:
        if len(ci) == 0:
            return
        b = buckets[key]
        b[0].append(ci.astype(np.int32, copy=False))
        b[1].append(oi.astype(np.int32, copy=False))
        b[2].append(di.astype(np.int32, copy=False))
        b[3].append(wi.astype(np.float64, copy=False))

    print("Streaming 2021-2024 Lightcast city transitions (pre-2023 hiring + 2023-2024 eval)...")
    pf_hist = pq.ParquetFile(HIST_2021_2024_PATH)
    for batch in pf_hist.iter_batches(
        batch_size=1_000_000,
        columns=[
            "event_month",
            "origin_soc",
            "origin_state_raw",
            "origin_city_raw",
            "eligibility",
            "first_end_in_year",
            "earliest_known_us_start_month",
            "earliest_known_us_destination_soc",
            "event_count",
        ],
    ):
        df = batch.to_pandas()
        elig = (
            (df["eligibility"] == "eligible")
            & (df["first_end_in_year"] == True)
            & df["earliest_known_us_start_month"].notna()
            & df["earliest_known_us_destination_soc"].notna()
        )
        if not np.any(elig):
            continue
        df = df.loc[elig]

        em = pd.to_datetime(df["event_month"])
        sm = pd.to_datetime(df["earliest_known_us_start_month"])
        em_yr = em.dt.year.values
        sm_yr = sm.dt.year.values
        gap_m = (sm_yr - em_yr) * 12 + (sm.dt.month.values - em.dt.month.values)

        pre_mask = (em_yr <= 2022) & (sm_yr <= 2022)
        eval_mask = (em_yr >= 2023) & (em_yr <= 2024)
        keep = pre_mask | eval_mask
        if not np.any(keep):
            continue

        df = df.loc[keep]
        pre_mask = pre_mask[keep]
        eval_mask = eval_mask[keep]
        gap_k = gap_m[keep]
        is_g1 = gap_k >= 1
        is_g2 = gap_k >= 2

        o_str = df["origin_soc"].astype(str).values
        d_str = df["earliest_known_us_destination_soc"].astype(str).values
        w = df["event_count"].values.astype(np.float64)

        orig_cz_ser = map_state_city_to_cz(
            df["origin_state_raw"],
            df["origin_city_raw"],
            city_to_cz=city_lookup,
            single_cz_states=single_cz_states,
        )
        c_orig = orig_cz_ser.map(cz_to_idx).values
        valid_o = ~np.isnan(c_orig)
        c_orig_i = np.where(valid_o, c_orig, -1).astype(np.int64)

        eg1_mask = eval_mask & is_g1
        c_strict_i = np.full(len(df), -1, dtype=np.int64)
        if np.any(eg1_mask):
            strict_cz_ser = map_state_city_to_cz(
                df.loc[eg1_mask, "origin_state_raw"],
                df.loc[eg1_mask, "origin_city_raw"],
                city_to_cz=strict_lookup,
                single_cz_states=single_cz_states,
            )
            cs_vals = strict_cz_ser.map(cz_to_idx).values
            valid_cs = ~np.isnan(cs_vals)
            c_strict_i[eg1_mask] = np.where(valid_cs, cs_vals, -1).astype(np.int64)
        valid_st = c_strict_i >= 0

        o_dir = np.array([direct.get(x, -1) for x in o_str], dtype=np.int64)
        d_dir = np.array([direct.get(x, -1) for x in d_str], dtype=np.int64)
        both_dir = (o_dir >= 0) & (d_dir >= 0)

        m_pre = both_dir & pre_mask
        if np.any(m_pre):
            w_p = w[m_pre]
            tot_pre_nat += float(w_p.sum())
            hist_dest_nat += np.bincount(d_dir[m_pre], weights=w_p, minlength=n_soc)
            m_pc = m_pre & valid_o
            if np.any(m_pc):
                w_pc = w[m_pc]
                tot_pre_cz += float(w_pc.sum())
                flat = c_orig_i[m_pc] * n_soc + d_dir[m_pc]
                hist_dest_cz += np.bincount(
                    flat, weights=w_pc, minlength=n_cz * n_soc
                ).reshape(n_cz, n_soc)

        m_ev = both_dir & eval_mask
        if np.any(m_ev):
            c2325_nat_all += np.bincount(
                o_dir[m_ev] * n_soc + d_dir[m_ev], weights=w[m_ev], minlength=n_soc * n_soc
            ).reshape(n_soc, n_soc)
            m_ev1 = m_ev & is_g1
            if np.any(m_ev1):
                c2325_nat_gap1 += np.bincount(
                    o_dir[m_ev1] * n_soc + d_dir[m_ev1], weights=w[m_ev1], minlength=n_soc * n_soc
                ).reshape(n_soc, n_soc)
            m_ev2 = m_ev & is_g2
            if np.any(m_ev2):
                c2325_nat_gap2 += np.bincount(
                    o_dir[m_ev2] * n_soc + d_dir[m_ev2], weights=w[m_ev2], minlength=n_soc * n_soc
                ).reshape(n_soc, n_soc)

            m_ec = m_ev & valid_o
            if np.any(m_ec):
                _append("cz_all_incl_zero", c_orig_i[m_ec], o_dir[m_ec], d_dir[m_ec], w[m_ec])
            m_ec1 = m_ec & is_g1
            if np.any(m_ec1):
                _append("cz_gap1", c_orig_i[m_ec1], o_dir[m_ec1], d_dir[m_ec1], w[m_ec1])
            m_ec2 = m_ec & is_g2
            if np.any(m_ec2):
                _append("cz_gap2", c_orig_i[m_ec2], o_dir[m_ec2], d_dir[m_ec2], w[m_ec2])
            m_est1 = m_ev1 & valid_st
            if np.any(m_est1):
                _append("cz_gap1_strict", c_strict_i[m_est1], o_dir[m_est1], d_dir[m_est1], w[m_est1])

        rem_idx = np.where(~both_dir)[0]
        if len(rem_idx) > 0:
            rem_buf: dict[str, tuple[list[int], list[int], list[int], list[float]]] = {
                "cz_gap1": ([], [], [], []),
                "cz_gap2": ([], [], [], []),
                "cz_all_incl_zero": ([], [], [], []),
                "cz_gap1_strict": ([], [], [], []),
            }

            def _push_h(key: str, ci: int, oi: int, di: int, val: float) -> None:
                rb = rem_buf[key]
                rb[0].append(ci)
                rb[1].append(oi)
                rb[2].append(di)
                rb[3].append(val)

            for idx in rem_idx:
                o_s = o_str[idx]
                d_s = d_str[idx]
                olst = src_map.get(o_s)
                dlst = src_map.get(d_s)
                if not olst or not dlst:
                    continue
                wi = float(w[idx])
                ci = int(c_orig_i[idx])
                if pre_mask[idx]:
                    tot_pre_nat += wi
                    for dj, dw in dlst:
                        hist_dest_nat[dj] += wi * dw
                    if ci >= 0:
                        tot_pre_cz += wi
                        for dj, dw in _local_bridge_weights(dlst, E_cz[ci]):
                            hist_dest_cz[ci, dj] += wi * dw
                else:
                    g1i = bool(is_g1[idx])
                    g2i = bool(is_g2[idx])
                    csi = int(c_strict_i[idx])
                    if o_s == d_s and len(olst) > 1:
                        for oi, ow in olst:
                            val = wi * ow
                            c2325_nat_all[oi, oi] += val
                            if g1i:
                                c2325_nat_gap1[oi, oi] += val
                            if g2i:
                                c2325_nat_gap2[oi, oi] += val
                        if ci >= 0:
                            for oi, ow in _local_bridge_weights(olst, E_cz[ci]):
                                val = wi * ow
                                _push_h("cz_all_incl_zero", ci, oi, oi, val)
                                if g1i:
                                    _push_h("cz_gap1", ci, oi, oi, val)
                                if g2i:
                                    _push_h("cz_gap2", ci, oi, oi, val)
                        if g1i and csi >= 0:
                            for oi, ow in _local_bridge_weights(olst, E_cz[csi]):
                                _push_h("cz_gap1_strict", csi, oi, oi, wi * ow)
                    else:
                        for oi, ow in olst:
                            for dj, dw in dlst:
                                val = wi * ow * dw
                                c2325_nat_all[oi, dj] += val
                                if g1i:
                                    c2325_nat_gap1[oi, dj] += val
                                if g2i:
                                    c2325_nat_gap2[oi, dj] += val
                        if ci >= 0:
                            olst_loc = _local_bridge_weights(olst, E_cz[ci])
                            dlst_loc = _local_bridge_weights(dlst, E_cz[ci])
                            for oi, ow in olst_loc:
                                for dj, dw in dlst_loc:
                                    val = wi * ow * dw
                                    _push_h("cz_all_incl_zero", ci, oi, dj, val)
                                    if g1i:
                                        _push_h("cz_gap1", ci, oi, dj, val)
                                    if g2i:
                                        _push_h("cz_gap2", ci, oi, dj, val)
                        if g1i and csi >= 0:
                            olst_st = _local_bridge_weights(olst, E_cz[csi])
                            dlst_st = _local_bridge_weights(dlst, E_cz[csi])
                            for oi, ow in olst_st:
                                for dj, dw in dlst_st:
                                    _push_h("cz_gap1_strict", csi, oi, dj, wi * ow * dw)

            for k, (cs, os_, ds, ws) in rem_buf.items():
                if cs:
                    _append(
                        k,
                        np.asarray(cs, dtype=np.int32),
                        np.asarray(os_, dtype=np.int32),
                        np.asarray(ds, dtype=np.int32),
                        np.asarray(ws, dtype=np.float64),
                    )

    print("Streaming 2025 Lightcast city transitions (2023-2025 pool + 2025 / same-CZ checks)...")
    pf_25 = pq.ParquetFile(OBS_2025_PATH)
    for batch in pf_25.iter_batches(
        batch_size=1_000_000,
        columns=[
            "event_month",
            "origin_soc",
            "origin_state_raw",
            "origin_city_raw",
            "eligibility",
            "first_end_in_year",
            "earliest_known_us_start_month",
            "earliest_known_us_destination_soc",
            "destination_state_raw",
            "destination_city_raw",
            "event_count",
        ],
    ):
        df = batch.to_pandas()
        em = pd.to_datetime(df["event_month"])
        elig = (
            (em.dt.year == 2025)
            & (df["eligibility"] == "eligible")
            & (df["first_end_in_year"] == True)
            & df["earliest_known_us_start_month"].notna()
            & df["earliest_known_us_destination_soc"].notna()
        )
        if not np.any(elig):
            continue
        df = df.loc[elig]
        em = em.loc[elig]
        sm = pd.to_datetime(df["earliest_known_us_start_month"])
        gap_m = ((sm.dt.year - em.dt.year) * 12 + (sm.dt.month - em.dt.month)).values
        is_g1 = gap_m >= 1
        is_g2 = gap_m >= 2

        o_str = df["origin_soc"].astype(str).values
        d_str = df["earliest_known_us_destination_soc"].astype(str).values
        w = df["event_count"].values.astype(np.float64)

        orig_cz_ser = map_state_city_to_cz(
            df["origin_state_raw"],
            df["origin_city_raw"],
            city_to_cz=city_lookup,
            single_cz_states=single_cz_states,
        )
        strict_cz_ser = map_state_city_to_cz(
            df["origin_state_raw"],
            df["origin_city_raw"],
            city_to_cz=strict_lookup,
            single_cz_states=single_cz_states,
        )
        dest_cz_ser = map_state_city_to_cz(
            df["destination_state_raw"],
            df["destination_city_raw"],
            city_to_cz=city_lookup,
            single_cz_states=single_cz_states,
        )

        c_orig = orig_cz_ser.map(cz_to_idx).values
        c_strict = strict_cz_ser.map(cz_to_idx).values
        c_dest = dest_cz_ser.map(cz_to_idx).values

        valid_o = ~np.isnan(c_orig)
        valid_st = ~np.isnan(c_strict)
        same_cz = valid_o & (~np.isnan(c_dest)) & (c_orig == c_dest)

        c_orig_i = np.where(valid_o, c_orig, -1).astype(np.int64)
        c_strict_i = np.where(valid_st, c_strict, -1).astype(np.int64)

        o_dir = np.array([direct.get(x, -1) for x in o_str], dtype=np.int64)
        d_dir = np.array([direct.get(x, -1) for x in d_str], dtype=np.int64)
        both_dir = (o_dir >= 0) & (d_dir >= 0)

        if np.any(both_dir):
            c2325_nat_all += np.bincount(
                o_dir[both_dir] * n_soc + d_dir[both_dir],
                weights=w[both_dir],
                minlength=n_soc * n_soc,
            ).reshape(n_soc, n_soc)
            m_1 = both_dir & is_g1
            if np.any(m_1):
                c2325_nat_gap1 += np.bincount(
                    o_dir[m_1] * n_soc + d_dir[m_1],
                    weights=w[m_1],
                    minlength=n_soc * n_soc,
                ).reshape(n_soc, n_soc)
            m_2 = both_dir & is_g2
            if np.any(m_2):
                c2325_nat_gap2 += np.bincount(
                    o_dir[m_2] * n_soc + d_dir[m_2],
                    weights=w[m_2],
                    minlength=n_soc * n_soc,
                ).reshape(n_soc, n_soc)

            m_c = both_dir & valid_o
            if np.any(m_c):
                _append("cz_all_incl_zero", c_orig_i[m_c], o_dir[m_c], d_dir[m_c], w[m_c])
            m_c1 = m_c & is_g1
            if np.any(m_c1):
                _append("cz_gap1", c_orig_i[m_c1], o_dir[m_c1], d_dir[m_c1], w[m_c1])
                _append("cz_25_gap1", c_orig_i[m_c1], o_dir[m_c1], d_dir[m_c1], w[m_c1])
            m_c2 = m_c & is_g2
            if np.any(m_c2):
                _append("cz_gap2", c_orig_i[m_c2], o_dir[m_c2], d_dir[m_c2], w[m_c2])
            m_st1 = m_1 & valid_st
            if np.any(m_st1):
                _append("cz_gap1_strict", c_strict_i[m_st1], o_dir[m_st1], d_dir[m_st1], w[m_st1])
            m_same1 = m_1 & same_cz
            if np.any(m_same1):
                _append("cz_25_same_gap1", c_orig_i[m_same1], o_dir[m_same1], d_dir[m_same1], w[m_same1])

        rem_idx = np.where(~both_dir)[0]
        if len(rem_idx) > 0:
            rem_buf2: dict[str, tuple[list[int], list[int], list[int], list[float]]] = {
                k: ([], [], [], []) for k in buckets
            }

            def _push2(key: str, ci: int, oi: int, di: int, val: float) -> None:
                rb = rem_buf2[key]
                rb[0].append(ci)
                rb[1].append(oi)
                rb[2].append(di)
                rb[3].append(val)

            for idx in rem_idx:
                o_s = o_str[idx]
                d_s = d_str[idx]
                olst = src_map.get(o_s)
                dlst = src_map.get(d_s)
                if not olst or not dlst:
                    continue
                wi = float(w[idx])
                g1i = bool(is_g1[idx])
                g2i = bool(is_g2[idx])
                ci = int(c_orig_i[idx])
                csi = int(c_strict_i[idx])
                is_same_i = bool(same_cz[idx])

                if o_s == d_s and len(olst) > 1:
                    for oi, ow in olst:
                        val = wi * ow
                        c2325_nat_all[oi, oi] += val
                        if g1i:
                            c2325_nat_gap1[oi, oi] += val
                        if g2i:
                            c2325_nat_gap2[oi, oi] += val
                    if ci >= 0:
                        for oi, ow in _local_bridge_weights(olst, E_cz[ci]):
                            val = wi * ow
                            _push2("cz_all_incl_zero", ci, oi, oi, val)
                            if g1i:
                                _push2("cz_gap1", ci, oi, oi, val)
                                _push2("cz_25_gap1", ci, oi, oi, val)
                                if is_same_i:
                                    _push2("cz_25_same_gap1", ci, oi, oi, val)
                            if g2i:
                                _push2("cz_gap2", ci, oi, oi, val)
                    if g1i and csi >= 0:
                        for oi, ow in _local_bridge_weights(olst, E_cz[csi]):
                            _push2("cz_gap1_strict", csi, oi, oi, wi * ow)
                else:
                    for oi, ow in olst:
                        for dj, dw in dlst:
                            val = wi * ow * dw
                            c2325_nat_all[oi, dj] += val
                            if g1i:
                                c2325_nat_gap1[oi, dj] += val
                            if g2i:
                                c2325_nat_gap2[oi, dj] += val
                    if ci >= 0:
                        olst_loc = _local_bridge_weights(olst, E_cz[ci])
                        dlst_loc = _local_bridge_weights(dlst, E_cz[ci])
                        for oi, ow in olst_loc:
                            for dj, dw in dlst_loc:
                                val = wi * ow * dw
                                _push2("cz_all_incl_zero", ci, oi, dj, val)
                                if g1i:
                                    _push2("cz_gap1", ci, oi, dj, val)
                                    _push2("cz_25_gap1", ci, oi, dj, val)
                                    if is_same_i:
                                        _push2("cz_25_same_gap1", ci, oi, dj, val)
                                if g2i:
                                    _push2("cz_gap2", ci, oi, dj, val)
                    if g1i and csi >= 0:
                        olst_st = _local_bridge_weights(olst, E_cz[csi])
                        dlst_st = _local_bridge_weights(dlst, E_cz[csi])
                        for oi, ow in olst_st:
                            for dj, dw in dlst_st:
                                _push2("cz_gap1_strict", csi, oi, dj, wi * ow * dw)

            for k, (cs, os_, ds, ws) in rem_buf2.items():
                if cs:
                    _append(
                        k,
                        np.asarray(cs, dtype=np.int32),
                        np.asarray(os_, dtype=np.int32),
                        np.asarray(ds, dtype=np.int32),
                        np.asarray(ws, dtype=np.float64),
                    )

    hist_stats = {
        "pre2023_valid_hires_national": float(tot_pre_nat),
        "pre2023_valid_hires_cz_mapped": float(tot_pre_cz),
        "pre2023_cz_match_rate": float(tot_pre_cz / tot_pre_nat) if tot_pre_nat > 0 else 0.0,
        "pre2023_active_czs": int((hist_dest_cz.sum(axis=1) > 0).sum()),
    }

    out: dict[str, object] = {
        "hist_dest_nat": hist_dest_nat,
        "hist_dest_cz": hist_dest_cz,
        "hist_stats": hist_stats,
        "c2325_nat_gap1": c2325_nat_gap1,
        "c2325_nat_gap2": c2325_nat_gap2,
        "c2325_nat_all": c2325_nat_all,
    }
    for k, (cp, op, dp, wp) in buckets.items():
        out[k] = build_sparse_cz_list(n_cz, n_soc, cp, op, dp, wp)
    return out


def _board_order_with_tiebreak(
    cz_scores: np.ndarray,
    nat_tiebreak: np.ndarray | None,
) -> np.ndarray:
    """Rank occupations descending by CZ score, breaking ties by national total."""
    if nat_tiebreak is None:
        return np.argsort(-cz_scores, kind="mergesort")
    return np.lexsort((-nat_tiebreak, -cz_scores))


def cz_hits_per_k(
    C_cz_list: list[sparse.csr_matrix],
    order_origin: np.ndarray | None,
    cz_board_scores: np.ndarray | None,
    exclude_self: bool,
    ks: list[int],
    origin_weights_cz: np.ndarray | None = None,
    board_tiebreak_nat: np.ndarray | None = None,
    col_mask: np.ndarray | None = None,
    pair_mask: np.ndarray | None = None,
    local_presence_mask_cz: np.ndarray | None = None,
) -> tuple[dict[int, np.ndarray], np.ndarray]:
    """Return per-CZ numerator (hits) for each K and per-CZ denominator."""
    n_cz = len(C_cz_list)
    n_soc = C_cz_list[0].shape[0]
    hits = {K: np.zeros(n_cz, dtype=np.float64) for K in ks}
    denoms = np.zeros(n_cz, dtype=np.float64)

    for ci in range(n_cz):
        sp_mat = C_cz_list[ci]
        if sp_mat.nnz == 0:
            continue
        C_c = sp_mat.toarray()
        if col_mask is not None:
            C_c[:, ~col_mask] = 0.0
        if pair_mask is not None:
            C_c *= pair_mask
        if exclude_self:
            np.fill_diagonal(C_c, 0.0)
        row_tot = C_c.sum(axis=1)
        tot_c = float(row_tot.sum())
        if tot_c <= 0.0:
            continue

        valid = row_tot > 0.0
        if origin_weights_cz is None:
            denoms[ci] = tot_c
        else:
            denoms[ci] = float(origin_weights_cz[ci, valid].sum())

        if order_origin is not None:
            if local_presence_mask_cz is None:
                for K in ks:
                    h_o = np.take_along_axis(C_c, order_origin[:, :K], axis=1).sum(axis=1)
                    if origin_weights_cz is None:
                        hits[K][ci] = float(h_o.sum())
                    else:
                        rate_o = np.divide(h_o, row_tot, out=np.zeros(n_soc), where=valid)
                        hits[K][ci] = float(np.sum(origin_weights_cz[ci, valid] * rate_o[valid]))
            else:
                pres = local_presence_mask_cz[ci]
                max_k = max(ks)
                for oi in np.where(valid)[0]:
                    row_ord = order_origin[oi]
                    row_ord_loc = row_ord[pres[row_ord]]
                    w_o = 1.0 if origin_weights_cz is None else float(origin_weights_cz[ci, oi] / row_tot[oi])
                    vals = C_c[oi][row_ord_loc[:max_k]]
                    csum = np.cumsum(vals)
                    n_avail = len(csum)
                    for K in ks:
                        if n_avail > 0:
                            hits[K][ci] += w_o * float(csum[min(K, n_avail) - 1])
        else:
            assert cz_board_scores is not None
            base_order = _board_order_with_tiebreak(cz_board_scores[ci], board_tiebreak_nat)
            for K in ks:
                topK = base_order[:K]
                if not exclude_self:
                    h_o = C_c[:, topK].sum(axis=1)
                else:
                    k_next = base_order[K]
                    h_o = C_c[:, topK].sum(axis=1)
                    h_o[topK] += C_c[topK, k_next]
                if origin_weights_cz is None:
                    hits[K][ci] = float(h_o.sum())
                else:
                    rate_o = np.divide(h_o, row_tot, out=np.zeros(n_soc), where=valid)
                    hits[K][ci] = float(np.sum(origin_weights_cz[ci, valid] * rate_o[valid]))

    return hits, denoms


def cluster_bootstrap_ci(
    num_a: np.ndarray,
    den: np.ndarray,
    num_b: np.ndarray | None = None,
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
) -> tuple[float, float, float]:
    """CZ-clustered bootstrap point estimate and 95% CI across all 584 CZs."""
    rng = np.random.default_rng(seed)
    n_clusters = len(den)
    idx = rng.integers(0, n_clusters, size=(n_boot, n_clusters))
    den_b = den[idx].sum(axis=1)
    assert np.all(den_b > 0.0), "Zero denominator encountered in CZ bootstrap draw"
    if num_b is None:
        pt = float(num_a.sum() / den.sum())
        draws = num_a[idx].sum(axis=1) / den_b
    else:
        pt = float((num_a.sum() - num_b.sum()) / den.sum())
        draws = (num_a[idx].sum(axis=1) - num_b[idx].sum(axis=1)) / den_b
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return pt, float(lo), float(hi)


def _top10_hit_decomposition(
    C_cz_list: list[sparse.csr_matrix],
    order_origin: np.ndarray | None,
    cz_board_scores: np.ndarray | None,
    low_mask: np.ndarray,
    step_mask: np.ndarray,
    origin_weights_cz: np.ndarray | None = None,
    board_tiebreak_nat: np.ndarray | None = None,
    k: int = 10,
) -> dict[str, float]:
    """Decompose unfiltered cross-occupation top-K hits into E_d <= 0.10 and E_d < E_o shares."""
    n_cz = len(C_cz_list)
    num_tot = 0.0
    num_low = 0.0
    num_step = 0.0
    all_low = 0.0
    all_step = 0.0
    den_tot = 0.0

    for ci in range(n_cz):
        sp_mat = C_cz_list[ci]
        if sp_mat.nnz == 0:
            continue
        C_c = sp_mat.toarray()
        np.fill_diagonal(C_c, 0.0)
        row_tot = C_c.sum(axis=1)
        if row_tot.sum() <= 0.0:
            continue

        C_c_low = C_c * low_mask[None, :]
        C_c_step = C_c * step_mask

        if order_origin is not None:
            top_idx = order_origin[:, :k]
            h_tot = np.take_along_axis(C_c, top_idx, axis=1).sum(axis=1)
            h_low = np.take_along_axis(C_c_low, top_idx, axis=1).sum(axis=1)
            h_step = np.take_along_axis(C_c_step, top_idx, axis=1).sum(axis=1)
        else:
            assert cz_board_scores is not None
            base_order = _board_order_with_tiebreak(cz_board_scores[ci], board_tiebreak_nat)
            top_k = base_order[:k]
            k_next = base_order[k]
            h_tot = C_c[:, top_k].sum(axis=1)
            h_tot[top_k] += C_c[top_k, k_next]
            h_low = C_c_low[:, top_k].sum(axis=1)
            h_low[top_k] += C_c_low[top_k, k_next]
            h_step = C_c_step[:, top_k].sum(axis=1)
            h_step[top_k] += C_c_step[top_k, k_next]

        if origin_weights_cz is None:
            den_tot += float(row_tot.sum())
            num_tot += float(h_tot.sum())
            num_low += float(h_low.sum())
            num_step += float(h_step.sum())
            all_low += float(C_c_low.sum())
            all_step += float(C_c_step.sum())
        else:
            valid = row_tot > 0.0
            w_o = origin_weights_cz[ci, valid]
            rt = row_tot[valid]
            den_tot += float(w_o.sum())
            num_tot += float(np.sum(w_o * (h_tot[valid] / rt)))
            num_low += float(np.sum(w_o * (h_low[valid] / rt)))
            num_step += float(np.sum(w_o * (h_step[valid] / rt)))
            all_low += float(np.sum(w_o * (C_c_low[valid].sum(axis=1) / rt)))
            all_step += float(np.sum(w_o * (C_c_step[valid].sum(axis=1) / rt)))

    return {
        "n_eval": float(den_tot),
        "top10_coverage_total": float(num_tot / den_tot) if den_tot > 0 else 0.0,
        "top10_coverage_in_low_exposure": float(num_low / den_tot) if den_tot > 0 else 0.0,
        "share_of_top10_hits_in_low_exposure": float(num_low / num_tot) if num_tot > 0 else 0.0,
        "top10_coverage_in_step_down": float(num_step / den_tot) if den_tot > 0 else 0.0,
        "share_of_top10_hits_in_step_down": float(num_step / num_tot) if num_tot > 0 else 0.0,
        "all_moves_share_in_low_exposure": float(all_low / den_tot) if den_tot > 0 else 0.0,
        "all_moves_share_in_step_down": float(all_step / den_tot) if den_tot > 0 else 0.0,
    }


def evaluate_low_exposure_benchmarks(
    soc_codes: list[str],
    P_eb: np.ndarray,
    V_cz: np.ndarray,
    V_nat: np.ndarray,
    hist_dest_cz: np.ndarray,
    hist_dest_nat: np.ndarray,
    N_cz: np.ndarray,
    c2325_cz_gap1: list[sparse.csr_matrix],
    c2325_cz_gap2: list[sparse.csr_matrix],
    low_exp_threshold: float = 0.10,
) -> tuple[pd.DataFrame, dict]:
    """Evaluate low-exposure (E_d <= 0.10) and step-down (E_d < E_o) 2023-2025
    post-gap (gap >= 1 month) CZ switch benchmarks across all CURVE_KS."""
    exp_df = pd.read_csv(STAGE1_EXP_CSV, usecols=["soc_code", "a_api_ee_clean"])
    exp_map = exp_df.set_index("soc_code")["a_api_ee_clean"].to_dict()
    a_clean = np.array([float(exp_map[s]) for s in soc_codes], dtype=np.float64)

    low_mask = a_clean <= low_exp_threshold
    step_mask = a_clean[None, :] < a_clean[:, None]

    S_low = P_eb.copy()
    S_low[:, ~low_mask] = -np.inf
    np.fill_diagonal(S_low, -np.inf)
    ord_eb_low = np.argsort(-S_low, axis=1)

    V_low = V_cz.copy()
    V_low[:, ~low_mask] = -np.inf
    V_nat_low = V_nat.copy()
    V_nat_low[~low_mask] = -np.inf

    H_low = hist_dest_cz.copy()
    H_low[:, ~low_mask] = -np.inf
    H_nat_low = hist_dest_nat.copy()
    H_nat_low[~low_mask] = -np.inf

    S_step = P_eb.copy()
    S_step[~step_mask] = -np.inf
    ord_eb_step = np.argsort(-S_step, axis=1)

    low_panels = [
        (
            "low_exposure_post_gap_2023_2025",
            c2325_cz_gap1,
            ord_eb_low,
            {
                "cz_board_vacancies_V": (V_low, V_nat_low),
                "cz_board_hist_hiring_2021_2022": (H_low, H_nat_low),
            },
            None,
            low_mask,
            None,
        ),
        (
            "low_exposure_ai_exposed_2023_2025",
            c2325_cz_gap1,
            ord_eb_low,
            {
                "cz_board_vacancies_V": (V_low, V_nat_low),
                "cz_board_hist_hiring_2021_2022": (H_low, H_nat_low),
            },
            N_cz,
            low_mask,
            None,
        ),
        (
            "step_down_ai_exposed_2023_2025",
            c2325_cz_gap1,
            ord_eb_step,
            {
                "cz_board_vacancies_V": (V_cz, V_nat),
                "cz_board_hist_hiring_2021_2022": (hist_dest_cz, hist_dest_nat),
            },
            N_cz,
            None,
            step_mask,
        ),
    ]

    summary_k_set = set(KS)
    records = []
    for panel_name, C_list, ord_eb, boards, ow_cz, cmask, pmask in low_panels:
        panel_hits: dict[str, dict[int, np.ndarray]] = {}
        h_eb, panel_den = cz_hits_per_k(
            C_list, ord_eb, None, True, CURVE_KS, ow_cz, col_mask=cmask, pair_mask=pmask
        )
        panel_hits["origin_eb_2010_2022"] = h_eb

        for bname, (bmat, bnat) in boards.items():
            h_b, _ = cz_hits_per_k(
                C_list,
                None,
                bmat,
                True,
                CURVE_KS,
                ow_cz,
                board_tiebreak_nat=bnat,
                col_mask=cmask,
                pair_mask=pmask,
            )
            panel_hits[bname] = h_b

        for mname, hdict in panel_hits.items():
            for K in CURVE_KS:
                pt, lo, hi = cluster_bootstrap_ci(hdict[K], panel_den)
                if mname == "origin_eb_2010_2022":
                    diff_pt, diff_lo, diff_hi = 0.0, 0.0, 0.0
                    ratio = 1.0
                else:
                    diff_pt, diff_lo, diff_hi = cluster_bootstrap_ci(
                        h_eb[K], panel_den, hdict[K]
                    )
                    eb_pt = float(h_eb[K].sum() / panel_den.sum())
                    ratio = eb_pt / pt if pt > 0 else np.nan
                records.append(
                    {
                        "panel": panel_name,
                        "method": mname,
                        "K": K,
                        "is_summary_k": 1 if K in summary_k_set else 0,
                        "n_eval": float(panel_den.sum()),
                        "coverage": pt,
                        "ci_lo": lo,
                        "ci_hi": hi,
                        "eb_gain_pp": diff_pt * 100.0,
                        "eb_gain_ci_lo_pp": diff_lo * 100.0,
                        "eb_gain_ci_hi_pp": diff_hi * 100.0,
                        "eb_ratio": ratio,
                    }
                )

    low_df = pd.DataFrame(records)

    S_unfilt = P_eb.copy()
    np.fill_diagonal(S_unfilt, -1.0)
    ord_eb_unfilt = np.argsort(-S_unfilt, axis=1)

    decomp_panels = [
        ("cz_gap1_cross_occ", c2325_cz_gap1, None),
        ("cz_gap1_ai_weighted_cross_occ", c2325_cz_gap1, N_cz),
        ("cz_gap2_cross_occ", c2325_cz_gap2, None),
    ]
    top10_decomp: dict[str, dict[str, dict[str, float]]] = {}
    for pname, C_list, ow_cz in decomp_panels:
        top10_decomp[pname] = {
            "origin_eb_2010_2022": _top10_hit_decomposition(
                C_list, ord_eb_unfilt, None, low_mask, step_mask, ow_cz, k=10
            ),
            "cz_board_vacancies_V": _top10_hit_decomposition(
                C_list, None, V_cz, low_mask, step_mask, ow_cz, board_tiebreak_nat=V_nat, k=10
            ),
            "cz_board_hist_hiring_2021_2022": _top10_hit_decomposition(
                C_list,
                None,
                hist_dest_cz,
                low_mask,
                step_mask,
                ow_cz,
                board_tiebreak_nat=hist_dest_nat,
                k=10,
            ),
        }

    meta = {
        "exposure_column": "a_api_ee_clean",
        "exposure_source": "outputs/lmss/stage1/soc_exposure_and_attrition.csv",
        "low_exposure_threshold": float(low_exp_threshold),
        "n_low_exposure_socs": int(low_mask.sum()),
        "n_total_socs": int(len(soc_codes)),
        "curve_ks": CURVE_KS,
        "summary_ks": KS,
        "top10_unfiltered_hit_decomposition": top10_decomp,
    }
    return low_df, meta


def weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    """Compute weighted quantile q in [0, 1] using cumulative weight order."""
    order = np.argsort(values)
    v_ord = values[order]
    w_ord = np.maximum(weights[order], 0.0)
    tot = float(w_ord.sum())
    assert tot > 0.0, "Total weight must be positive for weighted_quantile"
    cum = np.cumsum(w_ord) / tot
    idx = int(np.searchsorted(cum, q))
    return float(v_ord[min(idx, len(v_ord) - 1)])


def compute_national_top_quartile_step_down_stats(
    soc_codes: list[str],
    P_eb_deploy: np.ndarray,
    E_soc: np.ndarray,
    N_soc: np.ndarray,
    top_k: int = 10,
) -> dict:
    """Compute reproducible national step-down statistics on P_eb_deploy_2010_2025
    among top-quartile AI-exposed origins (a_api_ee_clean >= Q75)."""
    exp_df = pd.read_csv(STAGE1_EXP_CSV, usecols=["soc_code", "a_api_ee_clean"])
    exp_map = exp_df.set_index("soc_code")["a_api_ee_clean"].to_dict()
    a_clean = np.array([float(exp_map[s]) for s in soc_codes], dtype=np.float64)

    n_soc = len(soc_codes)
    P_cross = P_eb_deploy.copy()
    np.fill_diagonal(P_cross, 0.0)
    S_rank = P_eb_deploy.copy()
    np.fill_diagonal(S_rank, -1.0)
    top_idx = np.argsort(-S_rank, axis=1)[:, :top_k]

    top_p = np.take_along_axis(P_cross, top_idx, axis=1)
    top_mass = top_p.sum(axis=1)
    top_a = a_clean[top_idx]
    all_cross_mass = P_cross.sum(axis=1)

    step_top_mass = np.where(top_a < a_clean[:, None], top_p, 0.0).sum(axis=1)
    step_all_mass = np.where(a_clean[None, :] < a_clean[:, None], P_cross, 0.0).sum(axis=1)

    pos_mask = a_clean > 0.0
    schemes = {
        "employment_weighted_all_socs": {
            "q50": weighted_quantile(a_clean, E_soc, 0.50),
            "q75": weighted_quantile(a_clean, E_soc, 0.75),
        },
        "unweighted_positive_socs": {
            "q50": float(np.quantile(a_clean[pos_mask], 0.50)),
            "q75": float(np.quantile(a_clean[pos_mask], 0.75)),
        },
    }

    out: dict = {
        "transition_matrix": "P_eb_deploy_2010_2025",
        "exposure_column": "a_api_ee_clean",
        "top_k_cross_soc": int(top_k),
        "n_total_socs": int(n_soc),
        "n_positive_exposure_socs": int(pos_mask.sum()),
        "schemes": {},
    }

    for scheme_name, qs in schemes.items():
        q50 = qs["q50"]
        q75 = qs["q75"]
        top_q_mask = a_clean >= q75
        below_med_top_mass = np.where(top_a <= q50, top_p, 0.0).sum(axis=1)
        below_med_all_mass = np.where(a_clean[None, :] <= q50, P_cross, 0.0).sum(axis=1)

        valid = top_q_mask & (top_mass > 0.0)
        share_below_med_o = np.divide(
            below_med_top_mass, top_mass, out=np.zeros(n_soc), where=top_mass > 0.0
        )
        share_step_down_o = np.divide(
            step_top_mass, top_mass, out=np.zeros(n_soc), where=top_mass > 0.0
        )
        share_all_below_med_o = np.divide(
            below_med_all_mass, all_cross_mass, out=np.zeros(n_soc), where=all_cross_mass > 0.0
        )
        share_all_step_down_o = np.divide(
            step_all_mass, all_cross_mass, out=np.zeros(n_soc), where=all_cross_mass > 0.0
        )

        agg_results = {}
        for w_label, w_vec in [("E_weighted", E_soc), ("N_1500k_weighted", N_soc)]:
            wv = w_vec[valid]
            w_sum = float(wv.sum())
            pooled_top_den = float(np.sum(wv * top_mass[valid]))
            agg_results[w_label] = {
                "origin_weight_sum": w_sum,
                "share_top10_mass_below_median": float(
                    np.sum(wv * share_below_med_o[valid]) / w_sum
                ) if w_sum > 0 else 0.0,
                "share_top10_mass_strictly_lower_exposure": float(
                    np.sum(wv * share_step_down_o[valid]) / w_sum
                ) if w_sum > 0 else 0.0,
                "pooled_top10_mass_ratio_below_median": float(
                    np.sum(wv * below_med_top_mass[valid]) / pooled_top_den
                ) if pooled_top_den > 0 else 0.0,
                "pooled_top10_mass_ratio_strictly_lower_exposure": float(
                    np.sum(wv * step_top_mass[valid]) / pooled_top_den
                ) if pooled_top_den > 0 else 0.0,
                "mean_top10_cross_soc_mass": float(
                    np.sum(wv * top_mass[valid]) / w_sum
                ) if w_sum > 0 else 0.0,
                "share_all_cross_soc_mass_below_median": float(
                    np.sum(wv * share_all_below_med_o[valid]) / w_sum
                ) if w_sum > 0 else 0.0,
                "share_all_cross_soc_mass_strictly_lower_exposure": float(
                    np.sum(wv * share_all_step_down_o[valid]) / w_sum
                ) if w_sum > 0 else 0.0,
            }

        out["schemes"][scheme_name] = {
            "median_q50": float(q50),
            "top_quartile_q75": float(q75),
            "n_top_quartile_socs": int(top_q_mask.sum()),
            "n_below_median_socs": int((a_clean <= q50).sum()),
            "aggregations": agg_results,
        }

    return out


def _sparse_totals(mats: list[sparse.csr_matrix]) -> tuple[float, float, int, int]:
    """Return (all_moves, cross_occ_moves, active_cz_all, active_cz_cross)."""
    tot_all = 0.0
    tot_cross = 0.0
    n_act_all = 0
    n_act_cross = 0
    for m in mats:
        if m.nnz == 0:
            continue
        s = float(m.sum())
        tr = float(m.diagonal().sum())
        cr = s - tr
        tot_all += s
        tot_cross += cr
        if s > 0.0:
            n_act_all += 1
        if cr > 0.0:
            n_act_cross += 1
    return tot_all, tot_cross, n_act_all, n_act_cross


def main():
    s2 = np.load(STAGE2_NPZ, allow_pickle=True)
    s3 = np.load(STAGE3_NPZ, allow_pickle=True)
    soc_codes = [str(s) for s in s2["soc_codes"]]
    n_soc = len(soc_codes)

    P_eb = s2["P_eb_assess_2010_2022"].astype(np.float64)
    P_eb_deploy = s2["P_eb_deploy_2010_2025"].astype(np.float64)
    P_ppml = s2["P_ppml_assess_2010_2022"].astype(np.float64)
    P_gap = s2["P_gap_assess_pre2025"].astype(np.float64)

    cz_ids = [str(c) for c in s3["cz_ids"]]
    n_cz = len(cz_ids)
    assert n_cz == 584, f"Expected 584 Stage 3 CZs, got {n_cz}"
    cz_to_idx = {cid: i for i, cid in enumerate(cz_ids)}

    V_cz = s3["V"].astype(np.float64)
    K_cz = s3["K_net"].astype(np.float64)
    E_cz = s3["E"].astype(np.float64)
    N_cz = s3["N_primary_1500k"].astype(np.float64)
    assert E_cz.shape == (n_cz, n_soc), f"Unexpected E_cz shape: {E_cz.shape}"

    V_nat = V_cz.sum(axis=0)
    K_nat = K_cz.sum(axis=0)
    E_nat = E_cz.sum(axis=0)

    city_lookup = load_city_to_cz_lookup()
    strict_lookup = load_strict_city_to_cz_lookup()
    single_cz_states = load_single_cz_states()

    obs = accumulate_all_cz_counts(
        soc_codes, cz_to_idx, E_cz, city_lookup, strict_lookup, single_cz_states
    )
    hist_dest_nat: np.ndarray = obs["hist_dest_nat"]  # type: ignore[assignment]
    hist_dest_cz: np.ndarray = obs["hist_dest_cz"]  # type: ignore[assignment]
    hist_stats: dict[str, float] = obs["hist_stats"]  # type: ignore[assignment]
    c2325_nat_gap1: np.ndarray = obs["c2325_nat_gap1"]  # type: ignore[assignment]
    c2325_nat_gap2: np.ndarray = obs["c2325_nat_gap2"]  # type: ignore[assignment]
    c2325_nat_all: np.ndarray = obs["c2325_nat_all"]  # type: ignore[assignment]

    c2325_cz_gap1: list[sparse.csr_matrix] = obs["cz_gap1"]  # type: ignore[assignment]
    c2325_cz_gap2: list[sparse.csr_matrix] = obs["cz_gap2"]  # type: ignore[assignment]
    c2325_cz_all: list[sparse.csr_matrix] = obs["cz_all_incl_zero"]  # type: ignore[assignment]
    c2325_cz_gap1_strict: list[sparse.csr_matrix] = obs["cz_gap1_strict"]  # type: ignore[assignment]
    c25_cz_gap1: list[sparse.csr_matrix] = obs["cz_25_gap1"]  # type: ignore[assignment]
    c25_cz_same_gap1: list[sparse.csr_matrix] = obs["cz_25_same_gap1"]  # type: ignore[assignment]

    tot_nat_gap1_all = float(c2325_nat_gap1.sum())
    tot_nat_gap1_cross = float(c2325_nat_gap1.sum() - np.trace(c2325_nat_gap1))
    tot_nat_gap2_cross = float(c2325_nat_gap2.sum() - np.trace(c2325_nat_gap2))
    tot_nat_all_cross = float(c2325_nat_all.sum() - np.trace(c2325_nat_all))

    tot_cz_g1_all, tot_cz_g1_cross, n_cz_g1_all, n_cz_g1_cross = _sparse_totals(c2325_cz_gap1)
    _, tot_cz_g2_cross, _, n_cz_g2_cross = _sparse_totals(c2325_cz_gap2)
    _, tot_cz_all_cross, _, n_cz_all_cross = _sparse_totals(c2325_cz_all)
    _, tot_cz_g1_strict_cross, _, n_cz_g1_strict = _sparse_totals(c2325_cz_gap1_strict)
    _, tot_cz25_g1_cross, _, n_cz25_g1 = _sparse_totals(c25_cz_gap1)
    _, tot_cz25_same_g1_cross, _, n_cz25_same_g1 = _sparse_totals(c25_cz_same_gap1)

    active_cz_mask = np.array(
        [float(m.sum() - m.diagonal().sum()) > 0.0 for m in c2325_cz_gap1], dtype=bool
    )
    active_e_share = float(E_cz[active_cz_mask].sum() / E_cz.sum())
    active_n_share = float(N_cz[active_cz_mask].sum() / N_cz.sum())

    print(
        f"Pre-2023 CZ hiring: {hist_stats['pre2023_valid_hires_cz_mapped']:,.0f} / "
        f"{hist_stats['pre2023_valid_hires_national']:,.0f} "
        f"({100.0 * hist_stats['pre2023_cz_match_rate']:.2f}%) across "
        f"{hist_stats['pre2023_active_czs']} CZs"
    )
    print(f"CZ-matched 2023-2025 gap>=1 ALL reemployed:   {tot_cz_g1_all:,.1f} ({n_cz_g1_all} CZs)")
    print(f"CZ-matched 2023-2025 gap>=1 CROSS-OCC:        {tot_cz_g1_cross:,.1f} ({n_cz_g1_cross} CZs, {100.0 * active_e_share:.4f}% US emp)")
    print(f"  same-occ share among gap>=1 reemployed:     {100.0 * (1.0 - tot_cz_g1_cross / tot_cz_g1_all):.2f}%")
    print(f"CZ-matched 2023-2025 gap>=2 CROSS-OCC:        {tot_cz_g2_cross:,.1f} ({n_cz_g2_cross} CZs)")
    print(f"CZ-matched 2023-2025 ALL incl zero-gap CROSS: {tot_cz_all_cross:,.1f} ({n_cz_all_cross} CZs)")
    print(f"CZ-matched 2023-2025 strict-city gap>=1:      {tot_cz_g1_strict_cross:,.1f} ({n_cz_g1_strict} CZs)")
    print(f"CZ-matched 2025-only gap>=1 CROSS-OCC:        {tot_cz25_g1_cross:,.1f} ({n_cz25_g1} CZs)")
    print(f"CZ-matched 2025 same-CZ gap>=1 CROSS-OCC:     {tot_cz25_same_g1_cross:,.1f} ({n_cz25_same_g1} CZs)")

    def make_order(P: np.ndarray, exclude_self: bool) -> np.ndarray:
        S = P.copy()
        if exclude_self:
            np.fill_diagonal(S, -1.0)
        return np.argsort(-S, axis=1)

    orders_cross_pre2023 = {
        "origin_eb_2010_2022": make_order(P_eb, True),
        "origin_gravity_prior_2010_2022": make_order(P_ppml, True),
    }
    orders_all_pre2023 = {
        "origin_eb_2010_2022": make_order(P_eb, False),
        "origin_gravity_prior_2010_2022": make_order(P_ppml, False),
    }
    orders_cross_2025 = {
        "origin_eb_2010_2022": make_order(P_eb, True),
        "origin_gap_eb_pre2025": make_order(P_gap, True),
        "origin_gravity_prior_2010_2022": make_order(P_ppml, True),
    }
    cz_boards = {
        "cz_board_vacancies_V": (V_cz, V_nat),
        "cz_board_employment_E": (E_cz, E_nat),
        "cz_board_net_openings_Knet": (K_cz, K_nat),
        "cz_board_hist_hiring_2021_2022": (hist_dest_cz, hist_dest_nat),
    }

    panels = [
        ("cz_gap1_cross_occ", c2325_cz_gap1, True, None, orders_cross_pre2023),
        ("cz_gap1_incl_same_occ", c2325_cz_gap1, False, None, orders_all_pre2023),
        ("cz_gap1_ai_weighted_cross_occ", c2325_cz_gap1, True, N_cz, orders_cross_pre2023),
        ("cz_gap1_ai_weighted_incl_same_occ", c2325_cz_gap1, False, N_cz, orders_all_pre2023),
        ("cz_gap2_cross_occ", c2325_cz_gap2, True, None, orders_cross_pre2023),
        ("cz_all_incl_zero_gap_cross_occ", c2325_cz_all, True, None, orders_cross_pre2023),
        ("cz_gap1_strict_unique_city_cross_occ", c2325_cz_gap1_strict, True, None, orders_cross_pre2023),
        ("cz_2025_gap1_cross_occ", c25_cz_gap1, True, None, orders_cross_2025),
        ("cz_2025_same_cz_gap1_cross_occ", c25_cz_same_gap1, True, None, orders_cross_2025),
    ]

    records = []
    ai_active_n_share_cross = 0.0
    ai_active_n_share_all = 0.0
    for panel_name, C_list, excl_self, ow_cz, ord_dict in panels:
        panel_hits: dict[str, dict[int, np.ndarray]] = {}
        panel_den = None

        for mname, ord_mat in ord_dict.items():
            h, d = cz_hits_per_k(C_list, ord_mat, None, excl_self, KS, ow_cz)
            panel_hits[mname] = h
            panel_den = d

        for bname, (bmat, bnat) in cz_boards.items():
            h, _ = cz_hits_per_k(
                C_list, None, bmat, excl_self, KS, ow_cz, board_tiebreak_nat=bnat
            )
            panel_hits[bname] = h

        assert panel_den is not None
        if panel_name == "cz_gap1_ai_weighted_cross_occ":
            ai_active_n_share_cross = float(panel_den.sum() / N_cz.sum())
        elif panel_name == "cz_gap1_ai_weighted_incl_same_occ":
            ai_active_n_share_all = float(panel_den.sum() / N_cz.sum())

        eb_hits = panel_hits["origin_eb_2010_2022"]

        for mname, hdict in panel_hits.items():
            for K in KS:
                pt, lo, hi = cluster_bootstrap_ci(hdict[K], panel_den)
                if mname == "origin_eb_2010_2022":
                    diff_pt, diff_lo, diff_hi = 0.0, 0.0, 0.0
                    ratio = 1.0
                else:
                    diff_pt, diff_lo, diff_hi = cluster_bootstrap_ci(
                        eb_hits[K], panel_den, hdict[K]
                    )
                    eb_pt = float(eb_hits[K].sum() / panel_den.sum())
                    ratio = eb_pt / pt if pt > 0 else np.nan
                records.append(
                    {
                        "panel": panel_name,
                        "method": mname,
                        "K": K,
                        "n_eval": float(panel_den.sum()),
                        "coverage": pt,
                        "ci_lo": lo,
                        "ci_hi": hi,
                        "eb_gain_pp": diff_pt * 100.0,
                        "eb_gain_ci_lo_pp": diff_lo * 100.0,
                        "eb_gain_ci_hi_pp": diff_hi * 100.0,
                        "eb_ratio": ratio,
                    }
                )

    res_df = pd.DataFrame(records)
    csv_path = OUT_DIR / "wioa_shortlist_benchmark_2025.csv"
    res_df.to_csv(csv_path, index=False)

    # Local-presence-filtered EB sensitivity (origin_eb restricted to V_cz[c, d] > 0)
    pres_v_cz = V_cz > 0.0
    local_eb_sens: dict[str, dict[str, float]] = {}
    for pname, C_list in [
        ("cz_gap1_cross_occ", c2325_cz_gap1),
        ("cz_2025_same_cz_gap1_cross_occ", c25_cz_same_gap1),
    ]:
        h_loc, d_loc = cz_hits_per_k(
            C_list,
            orders_cross_pre2023["origin_eb_2010_2022"],
            None,
            True,
            [10, 25, 50, 100],
            None,
            local_presence_mask_cz=pres_v_cz,
        )
        den_s = float(d_loc.sum())
        local_eb_sens[pname] = {f"K_{K}": float(h_loc[K].sum() / den_s) for K in [10, 25, 50, 100]}

    # Dense log-spaced coverage curves (K = 1..500) for Figure 7
    curve_rows = []
    curve_panels = [
        ("cz_gap1_cross_occ", c2325_cz_gap1, True, None, orders_cross_pre2023),
        ("cz_gap1_incl_same_occ", c2325_cz_gap1, False, None, orders_all_pre2023),
        ("cz_gap1_ai_weighted_cross_occ", c2325_cz_gap1, True, N_cz, orders_cross_pre2023),
        ("cz_gap1_ai_weighted_incl_same_occ", c2325_cz_gap1, False, N_cz, orders_all_pre2023),
    ]
    curve_methods_board = {
        "cz_board_vacancies_V": (V_cz, V_nat),
        "cz_board_hist_hiring_2021_2022": (hist_dest_cz, hist_dest_nat),
    }
    for panel_name, C_list, excl_self, ow_cz, ord_dict in curve_panels:
        for mname, ord_mat in ord_dict.items():
            h, d = cz_hits_per_k(C_list, ord_mat, None, excl_self, CURVE_KS, ow_cz)
            den_tot = float(d.sum())
            for K in CURVE_KS:
                curve_rows.append(
                    {
                        "panel": panel_name,
                        "method": mname,
                        "K": K,
                        "coverage": float(h[K].sum() / den_tot),
                    }
                )
        for bname, (bmat, bnat) in curve_methods_board.items():
            h, d = cz_hits_per_k(
                C_list, None, bmat, excl_self, CURVE_KS, ow_cz, board_tiebreak_nat=bnat
            )
            den_tot = float(d.sum())
            for K in CURVE_KS:
                curve_rows.append(
                    {
                        "panel": panel_name,
                        "method": bname,
                        "K": K,
                        "coverage": float(h[K].sum() / den_tot),
                    }
                )

    curve_df = pd.DataFrame(curve_rows)
    curve_path = OUT_DIR / "wioa_shortlist_curve_2025.csv"
    curve_df.to_csv(curve_path, index=False)

    low_exp_df, low_exp_meta = evaluate_low_exposure_benchmarks(
        soc_codes=soc_codes,
        P_eb=P_eb,
        V_cz=V_cz,
        V_nat=V_nat,
        hist_dest_cz=hist_dest_cz,
        hist_dest_nat=hist_dest_nat,
        N_cz=N_cz,
        c2325_cz_gap1=c2325_cz_gap1,
        c2325_cz_gap2=c2325_cz_gap2,
        low_exp_threshold=0.10,
    )
    low_exp_path = OUT_DIR / "wioa_shortlist_low_exposure_2025.csv"
    low_exp_df.to_csv(low_exp_path, index=False)
    low_exp_meta["csv_file"] = "wioa_shortlist_low_exposure_2025.csv"
    low_exp_meta["csv_sha256"] = sha256_file(low_exp_path)

    step_down_stats = compute_national_top_quartile_step_down_stats(
        soc_codes=soc_codes,
        P_eb_deploy=P_eb_deploy,
        E_soc=E_nat,
        N_soc=N_cz.sum(axis=0),
        top_k=10,
    )
    step_down_filter_note = (
        "ord_eb_step conditions on origin-specific E_d < E_o for each origin occupation o, "
        "whereas uniform commuting-zone lists rank destinations once per commuting zone "
        "without conditioning on origin exposure E_o."
    )

    # Deterministic Section 3.5 nationwide top-15 priority-destination coverage check
    s3_full = np.load(STAGE3_NPZ, allow_pickle=True)
    s3_rec = json.loads(STAGE3_RECEIPT.read_text())
    U_cz = s3_full["U"].astype(np.float64)
    E_cz = s3_full["E"].astype(np.float64)
    a_clean_s3 = s3_full["a_api_ee_clean"].astype(np.float64)
    mu_pri = float(s3_rec["mu_calibrated"]["eb_deploy_alpha05"])
    tau_pri = float(s3_rec["tau_steady_littles_law"])
    sup_m = (V_cz > 1e-12).astype(np.float64)
    Z_s = sup_m @ P_eb_deploy.T
    U_eff = np.divide(U_cz, Z_s, out=np.zeros_like(U_cz), where=Z_s > 1e-12)
    N_eff = np.divide(N_cz, Z_s, out=np.zeros_like(N_cz), where=Z_s > 1e-12)
    UP = (U_eff @ P_eb_deploy) * sup_m
    A_fl = (N_eff @ P_eb_deploy) * sup_m
    th0 = _safe_theta(V_cz, U_cz, cap=10.0)
    crowd = np.divide(UP, UP + tau_pri * A_fl, out=np.ones_like(UP), where=(UP + tau_pri * A_fl) > 1e-12)
    F1_dest_6m = 1.0 - np.exp(-6.0 * mu_pri * np.sqrt(th0 * crowd))
    prio_dest = (F1_dest_6m >= 0.80) & (a_clean_s3[None, :] <= 0.10) & (V_cz > 1e-12)
    P_off = P_eb_deploy.copy()
    np.fill_diagonal(P_off, -1.0)
    top15_dest = np.argsort(-P_off, axis=1)[:, :15]
    has_prio_top15 = np.zeros_like(E_cz, dtype=bool)
    for o_i in range(len(soc_codes)):
        has_prio_top15[:, o_i] = np.any(prio_dest[:, top15_dest[o_i]], axis=1)
    pop_mask = E_cz > 0.0
    nationwide_top15_prio_cov = {
        "top_k_outside_transitions": 15,
        "f1_dest_6m_threshold": 0.80,
        "exposure_threshold": 0.10,
        "n_populated_cells": int(pop_mask.sum()),
        "populated_cells_share_pct": 100.0 * float(has_prio_top15[pop_mask].mean()),
        "employment_share_pct": 100.0 * float(E_cz[pop_mask & has_prio_top15].sum() / E_cz[pop_mask].sum()),
        "displaced_1500k_share_pct": 100.0 * float(N_cz[has_prio_top15].sum() / max(float(N_cz.sum()), 1e-12)),
    }

    receipt = {
        "script": "src/lmss/stage4b_wioa_shortlist_benchmark.py",
        "geography_unit": "commuting_zone",
        "eval_window": "2023-2025",
        "primary_cohort": "post_gap_ge_1_month (reemployed subset of Section 3.1 7.14M cohort)",
        "eval_sources": [
            "raw_data/lightcast/releases/historical_city_quality_20261022_pre_ai_v1/historical_city_recovery_quality_counts.parquet (2023-2024)",
            "raw_data/lightcast/releases/observed_destination_city_20261023_v1/destination_city_outcomes.parquet (2025)",
        ],
        "hist_hiring_source": "raw_data/lightcast/releases/historical_city_quality_20261022_pre_ai_v1/historical_city_recovery_quality_counts.parquet",
        "hist_hiring_window": "2021-2022 (event_month <= 2022-12-31 and earliest_known_us_start_month <= 2022-12-31)",
        "training_window_primary": "2010-2022 (kappa=500 tuned on 2023)",
        "city_to_cz_crosswalk": "outputs/foundation/crosswalks/lightcast_city_to_cz_crosswalk.csv",
        "n_cz": int(n_cz),
        "n_cz_clustered_bootstrap": int(n_cz),
        "n_cz_active_2023_2025_gap1_all": int(n_cz_g1_all),
        "n_cz_active_2023_2025_gap1_cross_occ": int(n_cz_g1_cross),
        "active_cz_employment_share": float(active_e_share),
        "active_cz_primary_wave_share": float(active_n_share),
        "ai_weighted_active_cell_wave_share_cross_occ": float(ai_active_n_share_cross),
        "ai_weighted_active_cell_wave_share_incl_same_occ": float(ai_active_n_share_all),
        "same_source_multi_target_rule": "diagonal_preserve_local_cz_emp_weighted_off_diagonal",
        "tie_break_rule": "lexsort_descending_by_cz_score_then_national_total",
        "primary_gap_definition": "earliest_known_us_start_month minus event_month >= 1 calendar month",
        "n_bootstrap_draws": N_BOOT,
        "bootstrap_seed": BOOT_SEED,
        "pre2023_hist_hiring_stats": hist_stats,
        "local_presence_eb_sensitivity_V_gt_0": local_eb_sens,
        "totals": {
            "national_2023_2025_gap1_all_reemployed": tot_nat_gap1_all,
            "national_2023_2025_gap1_cross_occ": tot_nat_gap1_cross,
            "national_2023_2025_gap2_cross_occ": tot_nat_gap2_cross,
            "national_2023_2025_all_incl_zero_gap_cross_occ": tot_nat_all_cross,
            "cz_matched_2023_2025_gap1_all_reemployed": tot_cz_g1_all,
            "cz_matched_2023_2025_gap1_same_occ": float(tot_cz_g1_all - tot_cz_g1_cross),
            "cz_matched_2023_2025_gap1_cross_occ": tot_cz_g1_cross,
            "cz_matched_2023_2025_gap1_cross_occ_match_rate": float(tot_cz_g1_cross / tot_nat_gap1_cross),
            "cz_matched_2023_2025_gap2_cross_occ": tot_cz_g2_cross,
            "cz_matched_2023_2025_all_incl_zero_gap_cross_occ": tot_cz_all_cross,
            "cz_matched_2023_2025_gap1_strict_unique_city_cross_occ": tot_cz_g1_strict_cross,
            "cz_matched_2025_gap1_cross_occ": tot_cz25_g1_cross,
            "cz_matched_2025_same_cz_gap1_cross_occ": tot_cz25_same_g1_cross,
        },
        "csv_sha256": sha256_file(csv_path),
        "curve_csv_sha256": sha256_file(curve_path),
        "step_down_filter_note": step_down_filter_note,
        "national_top_quartile_step_down_stats": step_down_stats,
        "nationwide_priority_destination_coverage": nationwide_top15_prio_cov,
        "low_exposure_benchmark": low_exp_meta,
    }
    receipt_path = OUT_DIR / "wioa_shortlist_benchmark_receipt.json"
    with open(receipt_path, "w", encoding="ascii") as f:
        json.dump(receipt, f, indent=2)

    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 160)
    for panel in [
        "cz_gap1_cross_occ",
        "cz_gap1_incl_same_occ",
        "cz_gap1_ai_weighted_cross_occ",
        "cz_gap2_cross_occ",
        "cz_all_incl_zero_gap_cross_occ",
        "cz_2025_gap1_cross_occ",
        "cz_2025_same_cz_gap1_cross_occ",
    ]:
        print(f"\n=== {panel} ===")
        sub = res_df[(res_df["panel"] == panel) & (res_df["K"].isin([10, 25, 50, 100]))]
        piv = sub.pivot(index="method", columns="K", values="coverage")
        print(piv.round(4).to_string())
        for b in [
            "cz_board_vacancies_V",
            "cz_board_employment_E",
            "cz_board_hist_hiring_2021_2022",
            "origin_gravity_prior_2010_2022",
        ]:
            sb = sub[sub["method"] == b].sort_values("K")
            parts = [
                f"K={int(r.K)}: +{r.eb_gain_pp:.1f}pp [{r.eb_gain_ci_lo_pp:.1f}, {r.eb_gain_ci_hi_pp:.1f}] ({r.eb_ratio:.2f}x)"
                for r in sb.itertuples()
            ]
            print(f"  vs {b}: " + " | ".join(parts))

    print("\n=== low_exposure_benchmarks (2023-2025 gap>=1; K=10, 25, 50, 100) ===")
    for panel in [
        "low_exposure_post_gap_2023_2025",
        "low_exposure_ai_exposed_2023_2025",
        "step_down_ai_exposed_2023_2025",
    ]:
        print(f"\n--- {panel} ---")
        sub = low_exp_df[(low_exp_df["panel"] == panel) & (low_exp_df["K"].isin([10, 25, 50, 100]))]
        piv = sub.pivot(index="method", columns="K", values="coverage")
        print(piv.round(4).to_string())
        for b in ["cz_board_vacancies_V", "cz_board_hist_hiring_2021_2022"]:
            sb = sub[sub["method"] == b].sort_values("K")
            parts = [
                f"K={int(r.K)}: +{r.eb_gain_pp:.1f}pp [{r.eb_gain_ci_lo_pp:.1f}, {r.eb_gain_ci_hi_pp:.1f}] ({r.eb_ratio:.2f}x)"
                for r in sb.itertuples()
            ]
            print(f"  vs {b}: " + " | ".join(parts))


if __name__ == "__main__":
    main()
