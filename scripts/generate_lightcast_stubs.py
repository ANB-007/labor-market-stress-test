"""Generate schema-exact synthetic Lightcast stubs (and optional public stubs) for smoke testing.

Inputs:
    data/crosswalks/ (or outputs/foundation/crosswalks/) public crosswalk tables
Outputs:
    data/lightcast/stubs/*.parquet
    data/lightcast/stubs/routes/*.npz
    data/lightcast/stubs/routes/economic_coefficients.csv
    (optional with --with-public-stubs) data/raw/{laus,jolts,cps_monthly,manning_aguirre}/
"""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.lmss.paths import resolve_crosswalk

ROUTE_NPZ_FILES = [
    "candidate_ppml_four_domains_economic_fe.npz",
    "national_route.npz",
    "gap_empirical_economic_pre2025_assessment.npz",
    "gap_empirical_economic_2026_deployment.npz",
    "candidate_andrew_hurdle_economics_major_groups.npz",
    "candidate_ppml_four_domains_fe.npz",
    "candidate_ppml_explicit_economics_major_groups.npz",
    "candidate_non_trivial_actual_family_historical_refit.npz",
]

PPML_FEATURES = [
    ("distance_abilities", -0.25),
    ("distance_knowledge", -0.80),
    ("distance_skills", -0.18),
    ("distance_work_activities", 0.08),
    ("same_soc_employer_change", 0.36),
    ("absolute_log_wage_gap", -0.60),
    ("upward_log_wage_gap_squared", -0.35),
    ("downward_log_wage_gap_squared", -0.20),
    ("education_gap_-7", -0.10),
    ("education_gap_-6", -0.12),
    ("education_gap_-5", -0.14),
    ("education_gap_-4", -0.16),
    ("education_gap_-3", -0.18),
    ("education_gap_-2", -0.20),
    ("education_gap_-1", -0.22),
    ("education_gap_2", -0.30),
    ("education_gap_3", -0.45),
    ("education_gap_4", -0.65),
    ("education_gap_5", -0.85),
    ("education_gap_6", -1.05),
    ("education_gap_7", -1.25),
]


def _make_synthetic_routes(rng: np.random.Generator, soc_codes: list[str], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    n_soc = len(soc_codes)
    major = np.array([s[:2] for s in soc_codes])
    base = np.full((n_soc, n_soc), 1.0 / (4.0 * n_soc), dtype=np.float64)
    same_major = major[:, None] == major[None, :]
    base += same_major.astype(np.float64) * 0.015
    np.fill_diagonal(base, 0.28)
    base = base / base.sum(axis=1, keepdims=True)

    for idx, fname in enumerate(ROUTE_NPZ_FILES):
        noise = rng.uniform(0.92, 1.08, size=(n_soc, n_soc))
        mat = base * noise
        if "ppml" in fname or "national_route" in fname:
            np.fill_diagonal(mat, 0.04 + 0.005 * (idx % 3))
        mat = mat / mat.sum(axis=1, keepdims=True)
        np.savez_compressed(
            out_dir / fname,
            soc_codes=np.array(soc_codes, dtype="<U7"),
            national_matrix=mat.astype(np.float64),
        )

    ec_rows = []
    for comp, window in [("count_mean", "2010_2022"), ("deployment_count_mean", "2010_2025")]:
        for feat, val in PPML_FEATURES:
            ec_rows.append(
                {
                    "candidate_id": "ppml_four_domains_economic_fe",
                    "component_id": comp,
                    "feature_id": feat,
                    "coefficient": float(val),
                    "fit_window": window,
                }
            )
    pd.DataFrame(ec_rows).to_csv(out_dir / "economic_coefficients.csv", index=False)


def _make_lightcast_parquets(rng: np.random.Generator, stub_dir: Path) -> None:
    stub_dir.mkdir(parents=True, exist_ok=True)
    br = pd.read_csv(resolve_crosswalk("licensed_soc_bridge.csv"))
    src_socs = sorted(br["source_soc"].dropna().astype(str).unique().tolist())
    cg = pd.read_csv(resolve_crosswalk("county_geo_crosswalk.csv"))
    cg["county_fips"] = cg["county_fips"].astype(str).str.zfill(5)
    cz_counties = cg.groupby("cz_id")["county_fips"].first().reset_index()

    city_xwalk = pd.read_csv(resolve_crosswalk("lightcast_city_to_cz_crosswalk.csv"))
    city_xwalk = city_xwalk[city_xwalk["cz_id"].notna() & (city_xwalk["cz_id"].astype(str) != "")].copy()
    cz_cities = (
        city_xwalk.drop_duplicates(subset=["cz_id"])
        .head(584)[["cz_id", "state", "city_key"]]
        .reset_index(drop=True)
    )
    cz_cities["state_abbr"] = cz_cities["state"].astype(str)
    cz_cities["city_raw"] = cz_cities["city_key"].astype(str).str.title()

    # 1. postings_monthly_national.parquet (2022-2025 monthly for all source SOCs)
    months_post = [date(y, m, 28) for y in (2022, 2023, 2024, 2025) for m in range(1, 13)]
    n_p = len(months_post) * len(src_socs)
    m_arr = np.repeat(months_post, len(src_socs))
    s_arr = np.tile(src_socs, len(months_post))
    base_ads = rng.integers(800, 12000, size=len(src_socs))
    active_ads = np.tile(base_ads, len(months_post)) + rng.integers(0, 500, size=n_p)
    new_ads = np.maximum(50, (active_ads * 0.35).astype(np.int64))
    expired_ads = np.maximum(40, (active_ads * 0.33).astype(np.int64))
    df_post = pd.DataFrame(
        {
            "month": m_arr,
            "destination_soc": s_arr,
            "active_ads": active_ads.astype(np.int64),
            "new_ads": new_ads.astype(np.int64),
            "expired_ads": expired_ads.astype(np.int64),
            "coverage_status": "complete",
        }
    )
    pq.write_table(
        pa.Table.from_pandas(df_post, preserve_index=False),
        stub_dir / "postings_monthly_national.parquet",
    )

    # 2. transition_monthly.parquet (2022, 2023, 2024, 2025 transitions covering all source SOCs)
    tr_rows = []
    n_src = len(src_socs)
    for yr in (2022, 2023, 2024, 2025):
        t_month = date(yr, 6, 1)
        o_month = date(yr, 4, 1)
        for i, o_soc in enumerate(src_socs):
            dest_idx = [i, (i + 1) % n_src, (i + 2) % n_src, (i + 7) % n_src, (i + 19) % n_src]
            counts = [180, 75, 50, 35, 25] if yr == 2022 else [45, 22, 15, 10, 8]
            for j, cnt in zip(dest_idx, counts):
                tr_rows.append(
                    (
                        t_month,
                        o_month,
                        o_soc,
                        src_socs[j],
                        "IL",
                        "IL",
                        "541",
                        "541",
                        "observed_employer_change",
                        "nonnegative_gap",
                        2,
                        24,
                        int(cnt + rng.integers(0, 8)),
                        int(cnt + 2),
                        "complete",
                    )
                )
    df_tr = pd.DataFrame(
        tr_rows,
        columns=[
            "transition_month", "origin_end_month", "origin_soc", "destination_soc",
            "origin_state_raw", "destination_state_raw", "origin_naics3", "destination_naics3",
            "transition_class", "gap_class", "gap_months", "origin_duration_months",
            "flow_count", "source_row_count", "coverage_status",
        ],
    )
    pq.write_table(
        pa.Table.from_pandas(df_tr, preserve_index=False),
        stub_dir / "transition_monthly.parquet",
    )

    # 3. recent_county_posting_events.parquet (2025 events across all CZs and source SOCs)
    county_list = cz_counties["county_fips"].tolist()
    n_ev = 120_000
    ev_soc = rng.choice(src_socs, size=n_ev)
    ev_cty = rng.choice(county_list, size=n_ev)
    ev_rem = rng.choice([0, 1], size=n_ev, p=[0.88, 0.12])
    ev_new = rng.integers(5, 80, size=n_ev)
    df_ev = pd.DataFrame(
        {
            "record_type": "event",
            "month": [date(2025, int(m), 1) for m in rng.integers(1, 13, size=n_ev)],
            "destination_soc": ev_soc,
            "state_fips": [c[:2] for c in ev_cty],
            "county_fips": ev_cty,
            "remote_type": ev_rem.astype(str),
            "new_ads": ev_new.astype(np.int64),
            "expired_ads": np.maximum(1, ev_new - 1).astype(np.int64),
            "ad_delta": np.ones(n_ev, dtype=np.int64),
            "coverage_status": "complete",
        }
    )
    pq.write_table(
        pa.Table.from_pandas(df_ev, preserve_index=False),
        stub_dir / "recent_county_posting_events.parquet",
    )

    # Ensure Cook County (Chicago, IL) and all CZs appear in city-level stubs
    n_cities = len(cz_cities)
    city_states = cz_cities["state_abbr"].values
    city_names = cz_cities["city_raw"].values

    # 4. city_monthly_endings.parquet (2023-2025 monthly endings across CZs and SOCs)
    n_end = 90_000
    c_idx = rng.integers(0, n_cities, size=n_end)
    s_idx = rng.integers(0, n_src, size=n_end)
    e_yr = rng.choice([2023, 2024, 2025], size=n_end, p=[0.35, 0.35, 0.30])
    e_mo = rng.integers(1, 13, size=n_end)
    all_e = rng.integers(15, 120, size=n_end)
    pos_e = np.maximum(5, (all_e * rng.uniform(0.35, 0.65, size=n_end)).astype(np.int64))
    imm_e = all_e - pos_e
    pos_no6 = np.maximum(1, (pos_e * rng.uniform(0.25, 0.65, size=n_end)).astype(np.int64))
    all_no6 = np.minimum(all_e, pos_no6 + (imm_e * 0.05).astype(np.int64))
    df_end = pd.DataFrame(
        {
            "event_month": [date(int(y), int(m), 1) for y, m in zip(e_yr, e_mo)],
            "origin_soc": [src_socs[i] for i in s_idx],
            "origin_state_raw": city_states[c_idx],
            "origin_city_raw": city_names[c_idx],
            "origin_city_value_count": np.ones(n_end, dtype=np.int64),
            "origin_nation": "USA",
            "eligibility": "eligible",
            "first_end_in_year": True,
            "observation_band": "job_updated_6_to_11_months_after_end",
            "all_endings": all_e.astype(np.int64),
            "immediate_any_endings": imm_e.astype(np.int64),
            "positive_gap_endings": pos_e.astype(np.int64),
            "no_any_return_by_cutoff": all_no6.astype(np.int64),
            "no_us_return_by_cutoff": all_no6.astype(np.int64),
            "no_us_return_h3": all_no6.astype(np.int64),
            "no_us_return_h6": all_no6.astype(np.int64),
            "posgap_no_us_return_h6": pos_no6.astype(np.int64),
            "posgap_no_us_return_h3": pos_no6.astype(np.int64),
            "posgap_no_any_return_h6": pos_no6.astype(np.int64),
            "all_no_any_return_h6": all_no6.astype(np.int64),
            "all_no_any_return_h3": all_no6.astype(np.int64),
            "posgap_us_confirmed_endings": pos_e.astype(np.int64),
            "immediate_us_endings": imm_e.astype(np.int64),
            "immediate_non_us_or_unknown_endings": np.zeros(n_end, dtype=np.int64),
            "posgap_no_us_return_by_cutoff": pos_no6.astype(np.int64),
            "layoff_text_endings": np.maximum(0, (pos_e * 0.05).astype(np.int64)),
            "search_text_endings": np.maximum(0, (pos_e * 0.08).astype(np.int64)),
            "retirement_text_endings": np.zeros(n_end, dtype=np.int64),
        }
    )
    pq.write_table(
        pa.Table.from_pandas(df_end, preserve_index=False),
        stub_dir / "city_monthly_endings.parquet",
    )

    # 5. historical_city_recovery_quality_counts.parquet (2021-2024 transitions for Stage 4b)
    n_h = 80_000
    hc_idx = rng.integers(0, n_cities, size=n_h)
    ho_idx = rng.integers(0, n_src, size=n_h)
    hd_idx = (ho_idx + rng.choice([0, 1, 2, 3, 5, 11], size=n_h)) % n_src
    h_yr = rng.choice([2021, 2022, 2023, 2024], size=n_h)
    h_mo = rng.integers(1, 10, size=n_h)
    h_gap = rng.choice([0, 1, 2, 3], size=n_h, p=[0.35, 0.25, 0.25, 0.15])
    df_hist = pd.DataFrame(
        {
            "event_month": [date(int(y), int(m), 1) for y, m in zip(h_yr, h_mo)],
            "origin_soc": [src_socs[i] for i in ho_idx],
            "origin_state_raw": city_states[hc_idx],
            "origin_city_raw": city_names[hc_idx],
            "origin_city_value_count": np.ones(n_h, dtype=np.int64),
            "origin_nation": "USA",
            "eligibility": "eligible",
            "first_end_in_year": True,
            "earliest_any_start_month": [
                date(int(y), int(min(12, m + g)), 1) for y, m, g in zip(h_yr, h_mo, h_gap)
            ],
            "first_any_nation": "USA",
            "earliest_known_us_start_month": [
                date(int(y), int(min(12, m + g)), 1) for y, m, g in zip(h_yr, h_mo, h_gap)
            ],
            "earliest_known_us_destination_soc": [src_socs[i] for i in hd_idx],
            "tenure_band": "12_to_36m",
            "observation_band": "job_updated_6_to_11_months_after_end",
            "person_fold": rng.integers(0, 10, size=n_h).astype(np.int64),
            "profile_layoff_text": False,
            "profile_search_text": False,
            "profile_retirement_text": False,
            "event_count": rng.integers(2, 25, size=n_h).astype(np.int64),
        }
    )
    pq.write_table(
        pa.Table.from_pandas(df_hist, preserve_index=False),
        stub_dir / "historical_city_recovery_quality_counts.parquet",
    )

    # 6. destination_city_outcomes.parquet (2025 transitions for Stage 4b)
    n_d = 45_000
    dc_idx = rng.integers(0, n_cities, size=n_d)
    do_idx = rng.integers(0, n_src, size=n_d)
    dd_idx = (do_idx + rng.choice([0, 1, 2, 3, 5, 11], size=n_d)) % n_src
    d_mo = rng.integers(1, 10, size=n_d)
    d_gap = rng.choice([0, 1, 2, 3], size=n_d, p=[0.35, 0.25, 0.25, 0.15])
    df_dest = pd.DataFrame(
        {
            "event_month": [date(2025, int(m), 1) for m in d_mo],
            "origin_soc": [src_socs[i] for i in do_idx],
            "origin_state_raw": city_states[dc_idx],
            "origin_city_raw": city_names[dc_idx],
            "origin_city_value_count": np.ones(n_d, dtype=np.int64),
            "origin_nation": "USA",
            "eligibility": "eligible",
            "first_end_in_year": True,
            "earliest_any_start_month": [date(2025, int(min(12, m + g)), 1) for m, g in zip(d_mo, d_gap)],
            "earliest_known_us_start_month": [date(2025, int(min(12, m + g)), 1) for m, g in zip(d_mo, d_gap)],
            "earliest_known_us_destination_soc": [src_socs[i] for i in dd_idx],
            "destination_state_raw": city_states[dc_idx],
            "destination_city_raw": city_names[dc_idx],
            "destination_city_value_count": np.ones(n_d, dtype=np.int64),
            "person_fold": rng.integers(0, 10, size=n_d).astype(np.int64),
            "event_count": rng.integers(2, 20, size=n_d).astype(np.int64),
        }
    )
    pq.write_table(
        pa.Table.from_pandas(df_dest, preserve_index=False),
        stub_dir / "destination_city_outcomes.parquet",
    )


def _make_public_raw_stubs(rng: np.random.Generator, raw_root: Path) -> None:
    """Create minimal synthetic public raw CSVs so --mode public-smoke runs offline."""
    cg = pd.read_csv(resolve_crosswalk("county_geo_crosswalk.csv"))
    cg["county_fips"] = cg["county_fips"].astype(str).str.zfill(5)
    counties = sorted(cg["county_fips"].unique().tolist())

    # LAUS (2022 and 2025 monthly county rows for measures 04=unemp and 06=lf)
    laus_path = raw_root / "laus" / "laus_county_monthly_2013_2026.csv"
    if not laus_path.exists():
        laus_path.parent.mkdir(parents=True, exist_ok=True)
        lf_base = rng.integers(8_000, 120_000, size=len(counties))
        u_rate_base = rng.uniform(0.025, 0.075, size=len(counties))
        rows = []
        for yr, mult in [(2022, 0.90), (2025, 1.00)]:
            for m in range(1, 13):
                per = f"M{m:02d}"
                for c, lf, ur in zip(counties, lf_base, u_rate_base):
                    area = f"CN{c}00000000"
                    u_val = max(50, int(round(lf * ur * mult)))
                    rows.append((f"LAU{area}04", yr, per, u_val, "", area, 4, "U"))
                    rows.append((f"LAU{area}06", yr, per, int(lf), "", area, 6, "U"))
        pd.DataFrame(
            rows,
            columns=["series_id", "year", "period", "value", "footnote_codes", "area_code", "measure_code", "seasonal"],
        ).to_csv(laus_path, index=False)

    # JOLTS (2025 monthly national JO and HI)
    jolts_path = raw_root / "jolts" / "jolts_monthly_2013_onward.csv"
    if not jolts_path.exists():
        jolts_path.parent.mkdir(parents=True, exist_ok=True)
        rows = []
        for m in range(1, 13):
            per = f"M{m:02d}"
            rows.append(("JTS000000000000000JOL", 2025, per, 7080.0, "", "S", 0, 0, "JO", "L"))
            rows.append(("JTS000000000000000HIL", 2025, per, 5245.0, "", "S", 0, 0, "HI", "L"))
        pd.DataFrame(
            rows,
            columns=[
                "series_id", "year", "period", "value", "footnote_codes", "seasonal",
                "industry_code", "state_code", "dataelement_code", "ratelevel_code",
            ],
        ).to_csv(jolts_path, index=False)

    # CPS monthly extract (2024-2025 synthetic microdata across census OCC codes with linked U->E months)
    cps_path = raw_root / "cps_monthly" / "cps_monthly_extract.csv"
    if not cps_path.exists():
        cps_path.parent.mkdir(parents=True, exist_ok=True)
        cm = pd.read_csv(resolve_crosswalk("census_msc_crosswalk.csv"))
        latest_v = cm["census_vintage"].max()
        occs = pd.to_numeric(
            cm.loc[cm["census_vintage"] == latest_v, "census_occ_code"], errors="coerce"
        ).dropna().astype(int).unique()
        rows = []
        pid = 1_000_000
        for yr in (2024, 2025):
            for occ in occs:
                u_rate = float(rng.uniform(0.015, 0.085))
                # Employed cross-sectional row
                pid += 1
                rows.append((yr, 5, pid, 10, int(occ), 10000.0 * (1.0 - u_rate), 1000.0, 35))
                rows.append((yr, 6, pid, 10, int(occ), 10000.0 * (1.0 - u_rate), 0.0, 35))
                # Unemployed -> Employed linked row (26% weight)
                pid += 1
                rows.append((yr, 5, pid, 21, int(occ), 10000.0 * u_rate * 0.26, 260.0, 35))
                rows.append((yr, 6, pid, 10, int(occ), 10000.0 * u_rate * 0.26, 0.0, 35))
                # Unemployed -> Unemployed linked row (74% weight)
                pid += 1
                rows.append((yr, 5, pid, 21, int(occ), 10000.0 * u_rate * 0.74, 740.0, 35))
                rows.append((yr, 6, pid, 21, int(occ), 10000.0 * u_rate * 0.74, 0.0, 35))
        pd.DataFrame(
            rows,
            columns=["YEAR", "MONTH", "CPSIDP", "EMPSTAT", "OCC", "WTFINL", "LNKFW1MWT", "AGE"],
        ).to_csv(cps_path, index=False)

    # Manning-Aguirre adaptive capacity table (synthetic scores across MSIPP codes)
    man_path = raw_root / "manning_aguirre" / "adaptive_capacity_results.csv"
    if not man_path.exists():
        man_path.parent.mkdir(parents=True, exist_ok=True)
        bridge = pd.read_csv(resolve_crosswalk("occupation_bridge.csv"))
        msc_raw = sorted(bridge["modified_sipp_code"].dropna().astype(str).unique().tolist())
        msipps = [f"MSIPP-{c}" if not c.startswith("MSIPP-") else c for c in msc_raw]
        n_m = len(msipps)
        rows = []
        for i, mcode in enumerate(msipps):
            exp_val = float(rng.uniform(0.05, 0.75))
            ac_val = float(rng.uniform(0.15, 0.85))
            nlw = float(np.exp(rng.uniform(7.5, 11.8)))
            rows.append(
                {
                    "msipp_code": mcode,
                    "description": f"Synthetic Occupation {i + 1}",
                    "total_emp": float(rng.integers(20_000, 1_200_000)),
                    "share_e1_half_e2_human": exp_val,
                    "share_e1_half_e2_gpt": exp_val,
                    "net_liquid_wealth_weighted_median": nlw,
                    "trans_sw_imp_pct_gw": float(rng.uniform(0.2, 0.8)),
                    "expected_log_density": float(rng.uniform(3.0, 6.0)),
                    "acs_older_worker_fraction": float(rng.uniform(0.12, 0.35)),
                    "ac_gw-sw-imp-ewp_log-md-nlw_dens_age55_98w_z": ac_val,
                }
            )
        pd.DataFrame(rows).to_csv(man_path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic Lightcast stubs for public smoke testing.")
    parser.add_argument("--seed", type=int, default=20261124, help="Random seed (default: 20261124).")
    parser.add_argument(
        "--with-public-stubs",
        action="store_true",
        help="Also generate minimal synthetic LAUS/JOLTS/CPS/Manning files in data/raw/ if missing.",
    )
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    lbr = pd.read_csv(resolve_crosswalk("licensed_soc_bridge.csv"))
    soc_codes = sorted(lbr["soc_code"].dropna().astype(str).unique().tolist())
    assert len(soc_codes) == 782, f"Expected 782 SOCs, got {len(soc_codes)}"

    stub_dir = ROOT / "data" / "lightcast" / "stubs"
    _make_synthetic_routes(rng, soc_codes, stub_dir / "routes")
    _make_lightcast_parquets(rng, stub_dir)

    if args.with_public_stubs:
        _make_public_raw_stubs(rng, ROOT / "data" / "raw")

    print(f"Generated synthetic Lightcast stubs in {stub_dir} (seed={args.seed}).")


if __name__ == "__main__":
    main()
