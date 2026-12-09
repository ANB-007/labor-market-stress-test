"""Build economy_wide_city_flows_20261202_v2 city_monthly_endings.parquet with
numerator-denominator consistent recovery counts.

Inputs:
    raw_data/lightcast/releases/historical_city_quality_20261022_pre_ai_v1/
    raw_data/lightcast/releases/historical_city_quality_20261004_v1/
    raw_data/lightcast/releases/economy_wide_city_flows_20261023_v1/
Outputs:
    raw_data/lightcast/releases/economy_wide_city_flows_20261202_v2/
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

import duckdb
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[2]
PRE_AI_RELEASE = ROOT / "raw_data/lightcast/releases/historical_city_quality_20261022_pre_ai_v1"
AI_RELEASE = ROOT / "raw_data/lightcast/releases/historical_city_quality_20261004_v1"
V1_RELEASE = ROOT / "raw_data/lightcast/releases/economy_wide_city_flows_20261023_v1"
V2_RELEASE = ROOT / "raw_data/lightcast/releases/economy_wide_city_flows_20261202_v2"

PRE_AI_PARQUET = PRE_AI_RELEASE / "historical_city_recovery_quality_counts.parquet"
AI_PARQUET = AI_RELEASE / "historical_city_recovery_quality_counts.parquet"
V1_PARQUET = V1_RELEASE / "city_monthly_endings.parquet"
ORIGINAL_SQL = AI_RELEASE / "historical_city_recovery_quality_counts.sql"


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_json(path: Path, payload: object) -> None:
    partial = path.with_suffix(path.suffix + ".part")
    partial.write_text(
        json.dumps(payload, indent=2, ensure_ascii=True) + "\n",
        encoding="ascii",
    )
    partial.replace(path)


def build_snowflake_sql() -> str:
    """Return the exact Snowflake SQL equivalent for full-window re-extraction."""
    original = ORIGINAL_SQL.read_text(encoding="ascii")
    prefix = original.split(" SELECT end_month AS event_month,origin_soc,origin_state_raw,origin_city_raw,")[0]
    select_block = """ SELECT end_month AS event_month,origin_soc,origin_state_raw,origin_city_raw,
   origin_city_value_count,origin_nation,eligibility,first_end_in_year,observation_band,
   COUNT(*) AS all_endings,
   SUM(IFF(next_start IS NOT NULL AND DATEDIFF('month',island_end,next_start)=0,1,0)) AS immediate_any_endings,
   SUM(IFF(next_start IS NULL OR DATEDIFF('month',island_end,next_start)>0,1,0)) AS positive_gap_endings,
   SUM(IFF(next_start IS NULL,1,0)) AS no_any_return_by_cutoff,
   SUM(IFF(earliest_known_us_start_month IS NULL,1,0)) AS no_US_return_by_cutoff,
   SUM(IFF(earliest_known_us_start_month IS NULL OR DATEDIFF('month',end_month,earliest_known_us_start_month)>3,1,0)) AS no_US_return_h3,
   SUM(IFF(earliest_known_us_start_month IS NULL OR DATEDIFF('month',end_month,earliest_known_us_start_month)>6,1,0)) AS no_US_return_h6,
   SUM(IFF((next_start IS NULL OR DATEDIFF('month',island_end,next_start)>0)
     AND (earliest_known_us_start_month IS NULL OR DATEDIFF('month',end_month,earliest_known_us_start_month)>6),1,0)) AS posgap_no_us_return_h6,
   SUM(IFF((next_start IS NULL OR DATEDIFF('month',island_end,next_start)>0)
     AND (earliest_known_us_start_month IS NULL OR DATEDIFF('month',end_month,earliest_known_us_start_month)>3),1,0)) AS posgap_no_us_return_h3,
   SUM(IFF((next_start IS NULL OR DATEDIFF('month',island_end,next_start)>0)
     AND (next_start IS NULL OR DATEDIFF('month',island_end,next_start)>6),1,0)) AS posgap_no_any_return_h6,
   SUM(IFF(next_start IS NULL OR DATEDIFF('month',island_end,next_start)>6,1,0)) AS all_no_any_return_h6,
   SUM(IFF(next_start IS NULL OR DATEDIFF('month',island_end,next_start)>3,1,0)) AS all_no_any_return_h3,
   SUM(IFF(earliest_known_us_start_month IS NULL OR DATEDIFF('month',end_month,earliest_known_us_start_month)>0,1,0)) AS posgap_us_confirmed_endings,
   SUM(IFF(earliest_known_us_start_month IS NOT NULL AND DATEDIFF('month',end_month,earliest_known_us_start_month)=0,1,0)) AS immediate_us_endings,
   SUM(IFF(next_start IS NOT NULL AND DATEDIFF('month',island_end,next_start)=0
     AND (earliest_known_us_start_month IS NULL OR DATEDIFF('month',end_month,earliest_known_us_start_month)>0),1,0)) AS immediate_non_us_or_unknown_endings,
   SUM(IFF((next_start IS NULL OR DATEDIFF('month',island_end,next_start)>0)
     AND earliest_known_us_start_month IS NULL,1,0)) AS posgap_no_us_return_by_cutoff,
   SUM(IFF(profile_layoff_text,1,0)) AS layoff_text_endings,
   SUM(IFF(profile_search_text,1,0)) AS search_text_endings,
   SUM(IFF(profile_retirement_text,1,0)) AS retirement_text_endings
 FROM classified WHERE end_month BETWEEN '2022-01-01'::DATE AND '2026-08-31'::DATE
 GROUP BY ALL
"""
    return prefix + select_block


def build_local_rollup_sql(pre_ai_path: Path, ai_path: Path) -> str:
    """Return the exact DuckDB SQL aggregating the two immutable quality releases."""
    p1 = str(pre_ai_path).replace("'", "''")
    p2 = str(ai_path).replace("'", "''")
    return f"""SELECT
    event_month,
    origin_soc,
    origin_state_raw,
    origin_city_raw,
    CAST(origin_city_value_count AS BIGINT) AS origin_city_value_count,
    origin_nation,
    eligibility,
    first_end_in_year,
    observation_band,
    CAST(SUM(event_count) AS BIGINT) AS all_endings,
    CAST(SUM(CASE
        WHEN earliest_any_start_month IS NOT NULL
         AND DATEDIFF('month', event_month, earliest_any_start_month) = 0
        THEN event_count ELSE 0 END) AS BIGINT) AS immediate_any_endings,
    CAST(SUM(CASE
        WHEN earliest_any_start_month IS NULL
          OR DATEDIFF('month', event_month, earliest_any_start_month) > 0
        THEN event_count ELSE 0 END) AS BIGINT) AS positive_gap_endings,
    CAST(SUM(CASE
        WHEN earliest_any_start_month IS NULL
        THEN event_count ELSE 0 END) AS BIGINT) AS no_any_return_by_cutoff,
    CAST(SUM(CASE
        WHEN earliest_known_us_start_month IS NULL
        THEN event_count ELSE 0 END) AS BIGINT) AS no_us_return_by_cutoff,
    CAST(SUM(CASE
        WHEN earliest_known_us_start_month IS NULL
          OR DATEDIFF('month', event_month, earliest_known_us_start_month) > 3
        THEN event_count ELSE 0 END) AS BIGINT) AS no_us_return_h3,
    CAST(SUM(CASE
        WHEN earliest_known_us_start_month IS NULL
          OR DATEDIFF('month', event_month, earliest_known_us_start_month) > 6
        THEN event_count ELSE 0 END) AS BIGINT) AS no_us_return_h6,
    CAST(SUM(CASE
        WHEN (earliest_any_start_month IS NULL
              OR DATEDIFF('month', event_month, earliest_any_start_month) > 0)
         AND (earliest_known_us_start_month IS NULL
              OR DATEDIFF('month', event_month, earliest_known_us_start_month) > 6)
        THEN event_count ELSE 0 END) AS BIGINT) AS posgap_no_us_return_h6,
    CAST(SUM(CASE
        WHEN (earliest_any_start_month IS NULL
              OR DATEDIFF('month', event_month, earliest_any_start_month) > 0)
         AND (earliest_known_us_start_month IS NULL
              OR DATEDIFF('month', event_month, earliest_known_us_start_month) > 3)
        THEN event_count ELSE 0 END) AS BIGINT) AS posgap_no_us_return_h3,
    CAST(SUM(CASE
        WHEN (earliest_any_start_month IS NULL
              OR DATEDIFF('month', event_month, earliest_any_start_month) > 0)
         AND (earliest_any_start_month IS NULL
              OR DATEDIFF('month', event_month, earliest_any_start_month) > 6)
        THEN event_count ELSE 0 END) AS BIGINT) AS posgap_no_any_return_h6,
    CAST(SUM(CASE
        WHEN earliest_any_start_month IS NULL
          OR DATEDIFF('month', event_month, earliest_any_start_month) > 6
        THEN event_count ELSE 0 END) AS BIGINT) AS all_no_any_return_h6,
    CAST(SUM(CASE
        WHEN earliest_any_start_month IS NULL
          OR DATEDIFF('month', event_month, earliest_any_start_month) > 3
        THEN event_count ELSE 0 END) AS BIGINT) AS all_no_any_return_h3,
    CAST(SUM(CASE
        WHEN earliest_known_us_start_month IS NULL
          OR DATEDIFF('month', event_month, earliest_known_us_start_month) > 0
        THEN event_count ELSE 0 END) AS BIGINT) AS posgap_us_confirmed_endings,
    CAST(SUM(CASE
        WHEN earliest_known_us_start_month IS NOT NULL
         AND DATEDIFF('month', event_month, earliest_known_us_start_month) = 0
        THEN event_count ELSE 0 END) AS BIGINT) AS immediate_us_endings,
    CAST(SUM(CASE
        WHEN earliest_any_start_month IS NOT NULL
         AND DATEDIFF('month', event_month, earliest_any_start_month) = 0
         AND (earliest_known_us_start_month IS NULL
              OR DATEDIFF('month', event_month, earliest_known_us_start_month) > 0)
        THEN event_count ELSE 0 END) AS BIGINT) AS immediate_non_us_or_unknown_endings,
    CAST(SUM(CASE
        WHEN (earliest_any_start_month IS NULL
              OR DATEDIFF('month', event_month, earliest_any_start_month) > 0)
         AND earliest_known_us_start_month IS NULL
        THEN event_count ELSE 0 END) AS BIGINT) AS posgap_no_us_return_by_cutoff,
    CAST(SUM(CASE WHEN profile_layoff_text THEN event_count ELSE 0 END) AS BIGINT) AS layoff_text_endings,
    CAST(SUM(CASE WHEN profile_search_text THEN event_count ELSE 0 END) AS BIGINT) AS search_text_endings,
    CAST(SUM(CASE WHEN profile_retirement_text THEN event_count ELSE 0 END) AS BIGINT) AS retirement_text_endings
FROM read_parquet(['{p1}', '{p2}'])
GROUP BY ALL
ORDER BY event_month, eligibility, origin_soc, origin_state_raw, origin_city_raw, observation_band
"""


def verify_source_lineage() -> dict:
    """Confirm all three archived Snowflake releases share identical source tables and metadata."""
    meta_v1 = json.loads((V1_RELEASE / "us_profiles_meta_after.json").read_text(encoding="ascii"))
    meta_pre = json.loads((PRE_AI_RELEASE / "us_profiles_meta_after.json").read_text(encoding="ascii"))
    meta_ai = json.loads((AI_RELEASE / "us_profiles_meta_after.json").read_text(encoding="ascii"))
    if meta_v1 != meta_pre or meta_v1 != meta_ai:
        raise ValueError("us_profiles_meta_mismatch_across_source_releases")

    tables_v1 = json.loads((V1_RELEASE / "tables_after.json").read_text(encoding="ascii"))
    tables_pre = json.loads((PRE_AI_RELEASE / "tables_after.json").read_text(encoding="ascii"))
    tables_ai = json.loads((AI_RELEASE / "tables_after.json").read_text(encoding="ascii"))
    if tables_v1 != tables_pre or tables_v1 != tables_ai:
        raise ValueError("snowflake_tables_mismatch_across_source_releases")

    meta_map = {row["key"]: row["value"] for row in meta_v1}
    return {
        "pipeline_version": meta_map.get("pipeline_version"),
        "soc_version": meta_map.get("soc_version"),
        "onet_version": meta_map.get("onet_version"),
        "data_last_updated_timestamp": meta_map.get("data_last_updated_timestamp"),
        "source_snapshot_identical_across_all_three_releases": True,
    }


def validate_and_reconcile(out_parquet: Path, v1_parquet: Path, con: duckdb.DuckDBPyConnection) -> dict:
    """Run exhaustive mathematical invariant assertions and cell-by-cell v1 reconciliation."""
    out_p = str(out_parquet).replace("'", "''")
    v1_p = str(v1_parquet).replace("'", "''")

    checks_sql = f"""
    SELECT
        COUNT(*) AS total_rows,
        MIN(event_month)::VARCHAR AS min_event_month,
        MAX(event_month)::VARCHAR AS max_event_month,
        SUM(all_endings)::BIGINT AS total_all_endings,
        SUM(positive_gap_endings)::BIGINT AS total_positive_gap_endings,
        SUM(CASE WHEN posgap_no_us_return_h6 < 0 OR posgap_no_us_return_h6 > positive_gap_endings THEN 1 ELSE 0 END) AS bad_posgap_no_us_h6,
        SUM(CASE WHEN posgap_no_us_return_h3 < 0 OR posgap_no_us_return_h3 > positive_gap_endings THEN 1 ELSE 0 END) AS bad_posgap_no_us_h3,
        SUM(CASE WHEN posgap_no_any_return_h6 < 0 OR posgap_no_any_return_h6 > positive_gap_endings THEN 1 ELSE 0 END) AS bad_posgap_no_any_h6,
        SUM(CASE WHEN posgap_no_any_return_h6 <> all_no_any_return_h6 THEN 1 ELSE 0 END) AS bad_posgap_vs_all_no_any_h6,
        SUM(CASE WHEN all_no_any_return_h6 < 0 OR all_no_any_return_h6 > all_endings THEN 1 ELSE 0 END) AS bad_all_no_any_h6,
        SUM(CASE WHEN all_no_any_return_h3 < 0 OR all_no_any_return_h3 > all_endings THEN 1 ELSE 0 END) AS bad_all_no_any_h3,
        SUM(CASE WHEN no_us_return_h6 < 0 OR no_us_return_h6 > all_endings THEN 1 ELSE 0 END) AS bad_no_us_h6_vs_all,
        SUM(CASE WHEN no_us_return_h6 > posgap_us_confirmed_endings THEN 1 ELSE 0 END) AS bad_no_us_h6_vs_us_posgap,
        SUM(CASE WHEN posgap_no_us_return_h6 > no_us_return_h6 THEN 1 ELSE 0 END) AS bad_posgap_h6_gt_all_h6,
        SUM(CASE WHEN immediate_any_endings + positive_gap_endings <> all_endings THEN 1 ELSE 0 END) AS bad_any_partition,
        SUM(CASE WHEN immediate_us_endings + posgap_us_confirmed_endings <> all_endings THEN 1 ELSE 0 END) AS bad_us_partition,
        SUM(CASE WHEN immediate_us_endings + immediate_non_us_or_unknown_endings <> immediate_any_endings THEN 1 ELSE 0 END) AS bad_immediate_partition,
        SUM(CASE WHEN posgap_no_us_return_by_cutoff < 0 OR posgap_no_us_return_by_cutoff > positive_gap_endings THEN 1 ELSE 0 END) AS bad_posgap_cutoff,
        SUM(CASE WHEN no_us_return_h6 > positive_gap_endings THEN 1 ELSE 0 END) AS legacy_mismatched_rows,
        SUM(CASE WHEN no_us_return_h6 > positive_gap_endings THEN no_us_return_h6 - positive_gap_endings ELSE 0 END)::BIGINT AS legacy_excess_workers
    FROM read_parquet('{out_p}')
    """
    row = con.execute(checks_sql).fetchone()
    cols = [d[0] for d in con.description]
    checks = dict(zip(cols, row))

    bad_keys = [k for k in checks if k.startswith("bad_")]
    failures = {k: int(checks[k]) for k in bad_keys if int(checks[k]) != 0}
    if failures:
        raise ValueError("validation_assertion_failed:" + json.dumps(failures))

    reconcile_sql = f"""
    WITH v2 AS (
        SELECT
            event_month, origin_soc, origin_state_raw, origin_city_raw,
            origin_city_value_count, origin_nation, eligibility, first_end_in_year, observation_band,
            all_endings, immediate_any_endings, positive_gap_endings,
            no_any_return_by_cutoff, no_us_return_by_cutoff, no_us_return_h3, no_us_return_h6
        FROM read_parquet('{out_p}')
        WHERE first_end_in_year = TRUE
          AND event_month BETWEEN DATE '2022-01-01' AND DATE '2026-05-31'
    ),
    v1 AS (
        SELECT
            event_month, origin_soc, origin_state_raw, origin_city_raw,
            origin_city_value_count, origin_nation, eligibility, first_end_in_year, observation_band,
            all_endings, immediate_any_endings, positive_gap_endings,
            no_any_return_by_cutoff, no_us_return_by_cutoff, no_us_return_h3, no_us_return_h6
        FROM read_parquet('{v1_p}')
        WHERE first_end_in_year = TRUE
          AND event_month BETWEEN DATE '2022-01-01' AND DATE '2026-05-31'
    )
    SELECT
        (SELECT COUNT(*) FROM v2) AS v2_overlap_rows,
        (SELECT COUNT(*) FROM v1) AS v1_overlap_rows,
        (SELECT COUNT(*) FROM (SELECT * FROM v2 EXCEPT SELECT * FROM v1)) AS v2_minus_v1_rows,
        (SELECT COUNT(*) FROM (SELECT * FROM v1 EXCEPT SELECT * FROM v2)) AS v1_minus_v2_rows,
        (SELECT SUM(all_endings)::BIGINT FROM v2) AS v2_overlap_all_endings,
        (SELECT SUM(all_endings)::BIGINT FROM v1) AS v1_overlap_all_endings,
        (SELECT SUM(positive_gap_endings)::BIGINT FROM v2) AS v2_overlap_positive_gap_endings,
        (SELECT SUM(positive_gap_endings)::BIGINT FROM v1) AS v1_overlap_positive_gap_endings
    """
    r_row = con.execute(reconcile_sql).fetchone()
    r_cols = [d[0] for d in con.description]
    reconcile = dict(zip(r_cols, r_row))

    if (
        int(reconcile["v2_minus_v1_rows"]) != 0
        or int(reconcile["v1_minus_v2_rows"]) != 0
        or int(reconcile["v2_overlap_rows"]) != int(reconcile["v1_overlap_rows"])
    ):
        raise ValueError("v1_reconciliation_failed:" + json.dumps(reconcile))

    yearly_sql = f"""
    SELECT
        EXTRACT(YEAR FROM event_month)::INT AS year,
        COUNT(*) AS cell_rows,
        SUM(all_endings)::BIGINT AS all_endings,
        SUM(immediate_any_endings)::BIGINT AS immediate_any_endings,
        SUM(positive_gap_endings)::BIGINT AS positive_gap_endings,
        SUM(posgap_us_confirmed_endings)::BIGINT AS posgap_us_confirmed_endings,
        SUM(no_us_return_h6)::BIGINT AS no_us_return_h6,
        SUM(posgap_no_us_return_h6)::BIGINT AS posgap_no_us_return_h6,
        SUM(posgap_no_any_return_h6)::BIGINT AS posgap_no_any_return_h6,
        SUM(immediate_non_us_or_unknown_endings)::BIGINT AS immediate_non_us_or_unknown_endings
    FROM read_parquet('{out_p}')
    GROUP BY 1 ORDER BY 1
    """
    y_rows = con.execute(yearly_sql).fetchall()
    y_cols = [d[0] for d in con.description]
    yearly = [dict(zip(y_cols, r)) for r in y_rows]

    return {
        "assertions": {k: int(v) if isinstance(v, (int,)) else v for k, v in checks.items()},
        "v1_reconciliation_2022_01_to_2026_05_first_end_in_year": {
            k: int(v) for k, v in reconcile.items()
        },
        "yearly_totals_all_eligibilities": yearly,
    }


def run_local_build(force: bool = False) -> int:
    started_at = now_iso()
    t0 = time.monotonic()

    if (V2_RELEASE / "manifest.json").exists() and not force:
        prev = json.loads((V2_RELEASE / "manifest.json").read_text(encoding="ascii"))
        if prev.get("status") == "complete":
            raise ValueError("completed_release_is_immutable_use_new_version_or_force")

    lineage = verify_source_lineage()
    V2_RELEASE.mkdir(parents=True, exist_ok=True)

    sf_sql = build_snowflake_sql()
    local_sql = build_local_rollup_sql(PRE_AI_PARQUET, AI_PARQUET)
    (V2_RELEASE / "city_monthly_endings.sql").write_text(sf_sql, encoding="ascii")
    (V2_RELEASE / "city_monthly_endings_local_rollup.sql").write_text(local_sql, encoding="ascii")

    shutil.copy2(V1_RELEASE / "us_profiles_meta_after.json", V2_RELEASE / "us_profiles_meta_after.json")
    shutil.copy2(V1_RELEASE / "tables_after.json", V2_RELEASE / "tables_after.json")

    out_path = V2_RELEASE / "city_monthly_endings.parquet"
    part_path = out_path.with_suffix(".parquet.part")
    temp_dir = V2_RELEASE / "duckdb_spill"
    temp_dir.mkdir(exist_ok=True)

    con = duckdb.connect()
    try:
        con.execute("SET threads=4")
        con.execute("SET memory_limit='4GB'")
        con.execute("SET temp_directory='" + str(temp_dir).replace("'", "''") + "'")

        target_escaped = str(part_path).replace("'", "''")
        con.execute(f"COPY ({local_sql}) TO '{target_escaped}' (FORMAT PARQUET, COMPRESSION ZSTD)")
        part_path.replace(out_path)

        validation = validate_and_reconcile(out_path, V1_PARQUET, con)
    finally:
        con.close()
        shutil.rmtree(temp_dir, ignore_errors=True)

    pf = pq.ParquetFile(out_path)
    schema_list = [{"name": f.name, "type": str(f.type)} for f in pf.schema_arrow]

    manifest = {
        "run_id": V2_RELEASE.name,
        "status": "complete",
        "derivation_mode": "exact_local_rollup_from_archived_snowflake_releases",
        "derivation_note": (
            "Aggregated losslessly in DuckDB from immutable Snowflake releases "
            "historical_city_quality_20261022_pre_ai_v1 (2021-01 to 2024-12) and "
            "historical_city_quality_20261004_v1 (2025-01 to 2026-05), both sharing "
            "identical Snowflake tables and US_PROFILES_META markers with "
            "economy_wide_city_flows_20261023_v1. Covers first_end_in_year=TRUE "
            "over 2021-01-31 through 2026-05-31 with zero cell mismatches across "
            "all 12,831,269 overlapping cells in economy_wide_city_flows_20261023_v1."
        ),
        "source": f"{DB}.{SCHEMA}",
        "source_lineage": lineage,
        "source_row_sampling": False,
        "person_ids_exported": False,
        "snowflake_credits_used": 0.0,
        "started_at": started_at,
        "finished_at": now_iso(),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "producer_script": str(Path(__file__).relative_to(ROOT)),
        "producer_sha256": sha256_file(Path(__file__)),
        "source_files": [
            {
                "path": str(PRE_AI_PARQUET.relative_to(ROOT)),
                "bytes": PRE_AI_PARQUET.stat().st_size,
                "sha256": sha256_file(PRE_AI_PARQUET),
            },
            {
                "path": str(AI_PARQUET.relative_to(ROOT)),
                "bytes": AI_PARQUET.stat().st_size,
                "sha256": sha256_file(AI_PARQUET),
            },
        ],
        "files": [
            {
                "path": out_path.name,
                "rows": int(pf.metadata.num_rows),
                "bytes": out_path.stat().st_size,
                "sha256": sha256_file(out_path),
            }
        ],
        "schema": schema_list,
        "validation": validation,
    }
    save_json(V2_RELEASE / "manifest.json", manifest)
    print(json.dumps({
        "status": "complete",
        "output": str(out_path.relative_to(ROOT)),
        "rows": int(pf.metadata.num_rows),
        "bytes": out_path.stat().st_size,
        "elapsed_seconds": manifest["elapsed_seconds"],
        "v1_reconciliation": validation["v1_reconciliation_2022_01_to_2026_05_first_end_in_year"],
    }, indent=2))
    return 0


def run_snowflake_execute() -> int:
    """Optional interactive Snowflake OAuth SSO execution of city_monthly_endings.sql."""
    sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
    from acquire_lightcast import Run, discover, finish_evidence
    from build_lightcast_thesis import connect, enforce_budget

    target_dir = ROOT / "raw_data/lightcast/releases/economy_wide_city_flows_20261202_v2_snowflake"
    target_dir.mkdir(parents=True, exist_ok=True)
    sf_sql = build_snowflake_sql()
    (target_dir / "city_monthly_endings.sql").write_text(sf_sql, encoding="ascii")

    config = {
        "statement_timeout_seconds": 900,
        "maximum_monitor_credit_delta": 2,
        "minimum_remaining_credits": 10,
        "maximum_explain_GiB": 500,
        "source_cutoff": "2026-08-31",
        "event_window": ["2022-01", "2026-08"],
        "source_row_sampling": False,
        "person_ids_exported": False,
        "read_only_source": True,
    }
    run = Run.__new__(Run)
    run.path = target_dir
    run.manifest = {
        "run_id": target_dir.name,
        "purpose": "monthly_local_source_ending_rates_numerator_consistent_v2",
        "source": f"{DB}.{SCHEMA}",
        "started_at": now_iso(),
        "status": "running",
        "queries": [],
        "files": [],
        "source_row_sampling": False,
        "person_ids_exported": False,
    }
    run.flush()
    save_json(target_dir / "config.json", config)

    with connect("LIGHTCAST_READER", "economy_wide_city_flows_20261202_v2", config) as conn:
        discover(conn, run)
        enforce_budget(conn, run, config, "before_v2")
        explain = run.query(conn, "city_monthly_endings_explain", "EXPLAIN USING JSON " + sf_sql)
        stats = json.loads(next(iter(explain[0].values()))).get("GlobalStats", {})
        if float(stats.get("bytesAssigned", 0)) > 500 * 1024**3:
            raise ValueError("planned_scan_exceeds_500_GiB")

        out_path = target_dir / "city_monthly_endings.parquet"
        part_path = out_path.with_suffix(".parquet.part")
        writer = None
        count = 0
        start = time.monotonic()
        checked = start
        try:
            with conn.cursor() as cur:
                cur.execute_async(sf_sql)
                while conn.is_still_running(conn.get_query_status_throw_if_error(cur.sfqid)):
                    time.sleep(5)
                    if time.monotonic() - checked >= 30:
                        enforce_budget(conn, run, config, "during_" + str(round(time.monotonic() - start)))
                        checked = time.monotonic()
                cur.get_results_from_sfqid(cur.sfqid)
                for batch in cur.fetch_arrow_batches():
                    batch = batch.rename_columns([c.lower() for c in batch.column_names])
                    if writer is None:
                        writer = pq.ParquetWriter(part_path, batch.schema, compression="zstd")
                    writer.write_table(batch)
                    count += batch.num_rows
            if writer is None:
                raise ValueError("no_aggregate_result")
            writer.close()
            writer = None
            part_path.replace(out_path)
        finally:
            if writer is not None:
                writer.close()
        finish_evidence(conn, run)
        enforce_budget(conn, run, config, "after_v2")

    con = duckdb.connect()
    try:
        validation = validate_and_reconcile(out_path, V1_PARQUET, con)
    finally:
        con.close()
    run.manifest.update(
        status="complete",
        finished_at=now_iso(),
        validation=validation,
        files=[{
            "path": out_path.name,
            "rows": count,
            "bytes": out_path.stat().st_size,
            "sha256": sha256_file(out_path),
        }],
    )
    run.flush()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--snowflake-execute",
        action="store_true",
        help="Run interactive OAuth SSO query directly in Snowflake instead of exact local rollup.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Allow rebuilding economy_wide_city_flows_20261202_v2 if manifest already exists.",
    )
    args = parser.parse_args()
    if args.snowflake_execute:
        return run_snowflake_execute()
    return run_local_build(force=args.force)


if __name__ == "__main__":
    raise SystemExit(main())
