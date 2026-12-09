"""Acquire monthly occupational routes and county advertisement composition.

Inputs:
    config/lightcast_cohort.json and the existing Lightcast Snowflake share
Outputs:
    A separate immutable raw_data/lightcast/releases/<run_id> aggregate release
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import sys

from acquire_lightcast import (ROOT, Run, checksum, discover, finish_evidence,
                              metadata_markers, now, save_json, table_markers)
from build_lightcast_thesis import (PRIMARY_TRANSITIONS, connect, copy_panel,
    enforce_budget, execute_panel, local_connection, posting_cte, profile_cte,
    validate_config)


def cohort_profile_cte(config):
    sql = profile_cte(config)
    sql = sql.replace("TITLE_RAW AS title_raw, NATION AS profile_nation,",
        "TITLE_RAW AS title_raw, NATION AS profile_nation,\n"
        "        NULLIF(TRIM(NAICS3),'') AS supplied_naics3,")
    sql = sql.replace("raw_job_nation, nation, COUNT(*) AS source_rows",
        "raw_job_nation, nation, COUNT(*) AS source_rows,\n"
        "        CASE WHEN COUNT(DISTINCT supplied_naics3)=1 THEN MIN(supplied_naics3) END AS naics3,\n"
        "        COUNT(DISTINCT supplied_naics3) AS naics3_value_count")
    window = "(PARTITION BY person_id ORDER BY start_date,COALESCE(end_date,'9999-12-01'::DATE),employer_id,soc,title_raw,state_raw)"
    marker = "LAG(state_raw) OVER " + window + " AS origin_state_raw,"
    if marker not in sql:
        raise ValueError("inherited_profile_sequence_contract_changed")
    sql = sql.replace(marker, marker + "\n   LAG(naics3) OVER " + window + " AS origin_naics3,\n"
        "   LEAD(start_date) OVER " + window + " AS next_observed_start,")
    return sql


def profile_query(config):
    start, end = config["first_year"], config["last_year"]
    ref = config["reference_month"]
    primary = ",".join("'" + value + "'" for value in PRIMARY_TRANSITIONS)
    window = "(PARTITION BY person_id ORDER BY start_date,COALESCE(end_date,'9999-12-01'::DATE),employer_id,soc,title_raw,state_raw)"
    return cohort_profile_cte(config) + f""",stock_classified AS (
 SELECT *,CASE WHEN nation='USA' AND start_ties=1
   AND (end_date>=start_date OR (end_date IS NULL AND IS_CURRENT=TRUE AND next_observed_start IS NULL))
   AND (latest_possible_undated_end IS NULL OR latest_possible_undated_end<start_date)
   AND (prior_max_end IS NULL OR DATE_TRUNC('month',prior_max_end)<=DATE_TRUNC('month',start_date))
   AND (next_observed_start IS NULL OR (end_date IS NOT NULL AND
     DATE_TRUNC('month',next_observed_start)>=DATE_TRUNC('month',end_date)))
   AND employer_id IS NOT NULL AND LOWER(employer_id) NOT IN ('0','unknown','[none]')
   AND REGEXP_LIKE(soc,'[0-9]{{2}}-[0-9]{{4}}') AND soc<>'99-9999'
   THEN TRUE ELSE FALSE END AS stock_role_eligible
 FROM classified
),stock_linked AS (
 SELECT *,LAG(stock_role_eligible) OVER {window} AS origin_stock_role_eligible FROM stock_classified
),stock_eligible AS (SELECT * FROM stock_linked WHERE stock_role_eligible)
 SELECT 'transition' AS record_type,LAST_DAY(start_date) AS transition_month,
   NULL::DATE AS origin_end_month,origin_soc,soc AS destination_soc,
   COALESCE(origin_state_raw,'UNKNOWN') AS origin_state_raw,
   COALESCE(state_raw,'UNKNOWN') AS destination_state_raw,
   COALESCE(origin_naics3,'UNKNOWN') AS origin_naics3,
   COALESCE(naics3,'UNKNOWN') AS destination_naics3,
   transition_class,gap_class,NULL::INTEGER AS gap_months,
   NULL::INTEGER AS origin_duration_months,
   COUNT(*) AS flow_count,SUM(source_rows) AS source_row_count,
   'observed_us_successful_job_transition' AS coverage_status
 FROM classified WHERE transition_year BETWEEN {start} AND {end}
   AND transition_class IN ({primary}) GROUP BY ALL
 UNION ALL
 SELECT 'gap_timing',LAST_DAY(start_date),LAST_DAY(origin_end),origin_soc,NULL,
   COALESCE(origin_state_raw,'UNKNOWN'),NULL,NULL,NULL,transition_class,gap_class,
   gap_months,DATEDIFF('month',origin_start,origin_end),COUNT(*),SUM(source_rows),
   'completed_observed_job_gap_not_unemployment'
 FROM classified WHERE transition_year BETWEEN {start} AND {end}
   AND transition_class IN ({primary}) GROUP BY ALL
 UNION ALL
 SELECT 'episode_audit',LAST_DAY(start_date),NULL,NULL,NULL,NULL,NULL,NULL,NULL,
   transition_class,gap_class,NULL,NULL,COUNT(*),SUM(source_rows),
   'ordered_episode_exclusion_accounting'
 FROM classified GROUP BY ALL
 UNION ALL
 SELECT 'followup_audit',DATE_TRUNC('year',start_date)::DATE,NULL,NULL,NULL,
   NULL,NULL,NULL,NULL,
   CASE WHEN end_date < start_date THEN 'invalid_own_interval'
        WHEN end_date IS NULL AND next_observed_start IS NULL THEN 'open_end_no_next_record'
        WHEN end_date IS NULL THEN 'open_end_with_next_record'
        WHEN next_observed_start IS NULL THEN 'known_end_no_next_record'
        WHEN DATE_TRUNC('month',next_observed_start) < DATE_TRUNC('month',end_date)
          THEN 'next_record_overlaps_own_interval'
        ELSE 'known_end_with_next_record' END,
   'not_applicable',NULL,NULL,COUNT(*),SUM(source_rows),
   'supplied_spell_followup_not_unemployment_or_survival_risk'
 FROM classified WHERE nation='USA' AND transition_year BETWEEN {start} AND {end}
 GROUP BY ALL
 UNION ALL
 SELECT 'industry_audit',NULL,NULL,NULL,NULL,NULL,NULL,NULL,NULL,
   CASE WHEN naics3_value_count>1 THEN 'conflicting_duplicate_industry'
        WHEN naics3 IS NULL THEN 'missing_industry' ELSE 'single_industry' END,
   'not_applicable',NULL,NULL,COUNT(*),SUM(source_rows),'canonical_grain_preserved'
 FROM flagged GROUP BY ALL
 UNION ALL
 SELECT 'spell_stock_event',LAST_DAY(start_date),NULL,soc,NULL,
   COALESCE(state_raw,'UNKNOWN'),NULL,COALESCE(naics3,'UNKNOWN'),NULL,
   'observed_role_start','not_applicable',NULL,NULL,COUNT(*),SUM(source_rows),
   'unambiguous_documented_spell_proxy'
 FROM stock_eligible GROUP BY ALL
 UNION ALL
 SELECT 'spell_stock_event',LAST_DAY(end_date),NULL,soc,NULL,
   COALESCE(state_raw,'UNKNOWN'),NULL,COALESCE(naics3,'UNKNOWN'),NULL,
   'observed_role_end','not_applicable',NULL,NULL,COUNT(*),SUM(source_rows),
   'unambiguous_documented_spell_proxy'
 FROM stock_eligible WHERE end_date IS NOT NULL AND end_date<'{end+1}-01-01'::DATE GROUP BY ALL
 UNION ALL
 SELECT 'stock_aligned_transition',LAST_DAY(start_date),NULL,origin_soc,NULL,
   COALESCE(origin_state_raw,'UNKNOWN'),NULL,COALESCE(origin_naics3,'UNKNOWN'),NULL,
   transition_class,gap_class,NULL,NULL,COUNT(*),SUM(source_rows),
   'both_roles_in_documented_spell_proxy_not_population_mobility'
 FROM stock_eligible WHERE origin_stock_role_eligible AND transition_year BETWEEN {start} AND {end}
   AND transition_class IN ({primary}) GROUP BY ALL
 UNION ALL
 SELECT 'spell_stock_reference','{ref}'::DATE,NULL,soc,NULL,
   COALESCE(state_raw,'UNKNOWN'),NULL,COALESCE(naics3,'UNKNOWN'),NULL,
   'reference_active_documented_role','not_applicable',NULL,NULL,COUNT(*),SUM(source_rows),
   'unambiguous_documented_spell_proxy'
 FROM stock_eligible WHERE start_date<='{ref}'::DATE AND (end_date>'{ref}'::DATE OR end_date IS NULL) GROUP BY ALL
"""


def county_posting_cte(config):
    sql = posting_cte(config)
    sql = sql.replace("STATE,COUNTY,NAICS2,REMOTE_TYPE,COMPANY_IS_STAFFING,DUPLICATES,",
                      "STATE,COUNTY,NAICS2,NAICS3,REMOTE_TYPE,COMPANY_IS_STAFFING,DUPLICATES,")
    sql = sql.replace("COALESCE(NAICS2,'UNKNOWN') AS industry",
                      "COALESCE(NULLIF(TRIM(NAICS3),''),'UNKNOWN') AS industry")
    sql = sql.replace("AS month,soc,state_fips,industry,remote_code,",
                      "AS month,soc,state_fips,county_fips,industry,remote_code,")
    sql = sql.replace("LAST_DAY(EXPIRED),soc,state_fips,industry,remote_code,",
                      "LAST_DAY(EXPIRED),soc,state_fips,county_fips,industry,remote_code,")
    return sql


def posting_query(config):
    ref = config["reference_month"]
    return county_posting_cte(config) + f"""
 SELECT 'event' AS record_type,month,soc AS destination_soc,state_fips,county_fips,
   industry AS naics3,remote_code AS remote_type,
   SUM(new_ads) AS new_ads,SUM(expired_ads) AS expired_ads,SUM(ad_delta) AS ad_delta,
   'unique_ad_lifecycle_event' AS coverage_status
 FROM events GROUP BY ALL
 UNION ALL
 SELECT 'reference','{ref}'::DATE,soc,state_fips,county_fips,industry,remote_code,
   0,0,COUNT(*),'direct_reference_active_ads'
 FROM valid WHERE POSTED<='{ref}'::DATE AND (EXPIRED>'{ref}'::DATE OR EXPIRED IS NULL)
 GROUP BY ALL
 UNION ALL
 SELECT 'audit',NULL,NULL,NULL,NULL,NULL,NULL,COUNT(*),SUM(source_id_rows),
   SUM(COALESCE(DUPLICATES,0)),lifecycle_status
 FROM deduplicated GROUP BY lifecycle_status
"""


def unpack_profiles(run, path, config):
    with local_connection(run) as conn:
        source = str(path).replace("'", "''")
        conn.execute("CREATE VIEW panel AS SELECT * FROM read_parquet('" + source + "')")
        for kind, name in [("transition", "transition_monthly"),
                           ("gap_timing", "profile_gap_timing"),
                           ("episode_audit", "profile_episode_audit"),
                           ("followup_audit", "profile_followup_audit"),
                           ("industry_audit", "profile_industry_audit"),
                           ("spell_stock_event", "profile_spell_events"),
                           ("stock_aligned_transition", "profile_stock_aligned_transitions"),
                           ("spell_stock_reference", "profile_spell_reference")]:
            copy_panel(run, conn, "SELECT * EXCLUDE(record_type) FROM panel WHERE record_type='" + kind + "'", name)
        totals = conn.execute("SELECT record_type,SUM(flow_count)::BIGINT FROM panel GROUP BY 1").fetchall()
        counts = dict(totals)
        if counts["transition"] != counts["gap_timing"]:
            raise ValueError("route_and_completed_gap_totals_disagree")
        if conn.execute("SELECT COUNT(*) FROM panel WHERE record_type='gap_timing' AND "
                        "(gap_months<0 OR origin_duration_months<0)").fetchone()[0]:
            raise ValueError("negative_completed_gap_or_spell_duration")
        keys = "origin_soc,origin_state_raw,origin_naics3"
        conn.execute("CREATE VIEW spell_events AS SELECT transition_month::DATE AS month," + keys + ","
            "SUM(CASE WHEN transition_class='observed_role_start' THEN flow_count ELSE -flow_count END)::BIGINT AS delta,"
            "SUM(CASE WHEN transition_class='observed_role_start' THEN flow_count ELSE 0 END)::BIGINT AS starts,"
            "SUM(CASE WHEN transition_class='observed_role_end' THEN flow_count ELSE 0 END)::BIGINT AS ends "
            "FROM panel WHERE record_type='spell_stock_event' GROUP BY ALL")
        conn.execute("CREATE VIEW spell_spans AS SELECT *,SUM(delta) OVER w AS occupied,LEAD(month) OVER w AS next_month "
            "FROM spell_events WINDOW w AS (PARTITION BY " + keys + " ORDER BY month)")
        if conn.execute("SELECT COUNT(*) FROM spell_spans WHERE occupied<0").fetchone()[0]:
            raise ValueError("negative_documented_spell_stock")
        start, end = f"{config['first_year']}-01-01", f"{config['last_year']}-12-01"
        copy_panel(run,conn,f"""SELECT LAST_DAY(t.month)::DATE AS month,{keys},
          occupied::BIGINT AS documented_occupied_profiles,
          CASE WHEN LAST_DAY(t.month)=s.month THEN starts ELSE 0 END::BIGINT AS new_observed_roles,
          CASE WHEN LAST_DAY(t.month)=s.month THEN ends ELSE 0 END::BIGINT AS ended_observed_roles,
          'unambiguous_documented_spell_proxy_not_population_stock' AS coverage_status
          FROM spell_spans s,LATERAL generate_series(
            GREATEST(DATE_TRUNC('month',s.month),'{start}'::DATE),
            LEAST(COALESCE(DATE_TRUNC('month',next_month)-INTERVAL '1 month','{end}'::DATE),'{end}'::DATE),
            INTERVAL '1 month') t(month)
          WHERE occupied<>0 OR LAST_DAY(t.month)=s.month""","profile_monthly_occupied")
        monthly = str(run.path / "profile_monthly_occupied.parquet").replace("'", "''")
        ref = config["reference_month"]
        observed = conn.execute("SELECT SUM(documented_occupied_profiles) FROM read_parquet('" + monthly +
            "') WHERE month='" + ref + "'").fetchone()[0]
        if observed != counts["spell_stock_reference"]:
            raise ValueError("documented_spell_reference_stock_mismatch")
        run.manifest["profile_summary"] = {"record_counts": counts,
            "risk_denominator_identified": False,
            "no_next_record_is_unemployment": False,
            "gap_timing_population": "successful_observed_eligible_next_roles",
            "historical_county_observed": False,
            "reference_documented_occupied_profiles": int(observed),
            "documented_spell_stock_is_population_stock": False,
            "documented_spell_stock_is_search_risk": False}
        run.flush()


def unpack_postings(run, path, config):
    with local_connection(run) as conn:
        source = str(path).replace("'", "''")
        conn.execute("CREATE VIEW panel AS SELECT * FROM read_parquet('" + source + "')")
        keys = "destination_soc,state_fips,county_fips,naics3,remote_type"
        county = run.path / "postings_monthly_county.parquet"
        completed = next((item for item in run.manifest["files"] if item["path"] == county.name),None)
        if completed and (not county.exists() or checksum(county) != completed["sha256"]):
            raise ValueError("completed_county_artifact_changed")
        if not completed:
            conn.execute("CREATE VIEW events AS SELECT month::DATE AS month,"
                "COALESCE(destination_soc,'UNKNOWN') AS destination_soc,state_fips,county_fips,naics3,remote_type,"
                "new_ads::BIGINT AS new_ads,expired_ads::BIGINT AS expired_ads,ad_delta::BIGINT AS ad_delta "
                "FROM panel WHERE record_type='event'")
            copy_panel(run, conn, "SELECT * FROM events", "postings_events_county")
            conn.execute("CREATE VIEW spans AS SELECT *,SUM(ad_delta) OVER w AS active_ads,"
                "LEAD(month) OVER w AS next_month FROM events WINDOW w AS (PARTITION BY " + keys + " ORDER BY month)")
            if conn.execute("SELECT COUNT(*) FROM spans WHERE active_ads<0").fetchone()[0]:
                raise ValueError("negative_county_ad_stock")
            start, end = f"{config['first_year']}-01-01", f"{config['last_year']}-12-01"
            sql = f"""SELECT LAST_DAY(t.month)::DATE AS month,{keys},active_ads::BIGINT AS active_ads,
              CASE WHEN LAST_DAY(t.month)=s.month THEN new_ads ELSE 0 END::BIGINT AS new_ads,
              CASE WHEN LAST_DAY(t.month)=s.month THEN expired_ads ELSE 0 END::BIGINT AS expired_ads,
              'reconstructed_active_ad_not_position' AS coverage_status
              FROM spans s,LATERAL generate_series(
                GREATEST(DATE_TRUNC('month',s.month),'{start}'::DATE),
                LEAST(COALESCE(DATE_TRUNC('month',next_month)-INTERVAL '1 month','{end}'::DATE),'{end}'::DATE),
                INTERVAL '1 month') t(month)
              WHERE active_ads<>0 OR LAST_DAY(t.month)=s.month"""
            copy_panel(run, conn, sql, "postings_monthly_county")
        monthly = str(run.path / "postings_monthly_county.parquet").replace("'", "''")
        run.manifest["optional_artifacts"] = {"postings_monthly_state": "not_produced_unused_by_cohort_model"}
        copy_panel(run, conn, "SELECT * EXCLUDE(record_type) FROM panel WHERE record_type='reference'",
                   "postings_reference_county")
        copy_panel(run, conn, "SELECT * EXCLUDE(record_type) FROM panel WHERE record_type='audit'",
                   "postings_source_audit")
        ref = config["reference_month"]
        mismatch = conn.execute("SELECT COUNT(*) FROM (SELECT " + keys + ",SUM(active_ads) AS n FROM "
            "read_parquet('" + monthly + "') WHERE month='" + ref + "' GROUP BY ALL) a FULL JOIN "
            "(SELECT COALESCE(destination_soc,'UNKNOWN') AS destination_soc,state_fips,county_fips,naics3,remote_type,"
            "SUM(ad_delta) AS n FROM panel WHERE record_type='reference' GROUP BY ALL) b USING(" + keys + ") "
            "WHERE COALESCE(a.n,0)<>COALESCE(b.n,0)").fetchone()[0]
        if mismatch:
            raise ValueError("county_reference_lifecycle_reconstruction_mismatch")
        total = conn.execute("SELECT SUM(ad_delta) FROM panel WHERE record_type='reference'").fetchone()[0]
        run.manifest["postings_summary"] = {"reference_date": ref,"reference_active_ads": int(total),
            "reference_slice_mismatches": int(mismatch),"ads_are_positions": False,
            "expiration_is_hire": False,"historical_county_composition_acquired": True}
        run.flush()


def final_acceptance(conn, run):
    acceptance = Run(ROOT / "raw_data/lightcast/acceptances" / (run.path.name + "_" +
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")), "cohort_final_source_marker_check")
    discover(conn, acceptance)
    stable = table_markers(json.loads((run.path / "tables_after.json").read_text())) == table_markers(
        json.loads((acceptance.path / "tables_before.json").read_text()))
    for name in ["us_profiles_meta", "us_postings_meta"]:
        stable = stable and metadata_markers(json.loads((run.path / (name + "_after.json")).read_text())) == metadata_markers(
            json.loads((acceptance.path / (name + "_before.json")).read_text()))
    acceptance.manifest.update(status="complete",source_release_id=run.path.name,
        source_release_manifest_sha256=checksum(run.path / "manifest.json"),source_markers_unchanged=stable,
        freshness_status="same_source_markers_not_atomic" if stable else "source_changed_refresh_required",finished_at=now())
    acceptance.flush()
    if not stable:
        raise ValueError("source_changed_before_final_acceptance")
    print("Accepted source markers " + str(acceptance.path), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=ROOT / "config/lightcast_cohort.json")
    parser.add_argument("--connection",default=CONNECTION)
    parser.add_argument("--run-id",default="cohort_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--render-sql",type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    validate_config(config)
    if config.get("industry_level") != 3:
        raise ValueError("cohort_industry_level_must_be_three")
    if not re.fullmatch(r"[A-Za-z0-9_-]+",args.run_id):
        parser.error("invalid_run_id")
    builders = [("cohort_profile_panel",profile_query,unpack_profiles),
                ("cohort_posting_panel",posting_query,unpack_postings)]
    if args.render_sql:
        args.render_sql.mkdir(parents=True,exist_ok=True)
        for label,builder,_ in builders:
            (args.render_sql / (label + ".sql")).write_text(builder(config))
        return 0
    path = ROOT / "raw_data/lightcast/releases" / args.run_id
    if args.resume:
        manifest = json.loads((path / "manifest.json").read_text())
        if manifest["status"] == "complete":
            raise ValueError("completed_release_is_immutable")
        if json.loads((path / "config.json").read_text()) != config:
            raise ValueError("resume_config_changed")
        for label,builder,_ in builders:
            for entry in manifest["queries"]:
                if entry.get("label") == label and entry.get("status") == "complete" and entry["sql"] != builder(config):
                    raise ValueError("resume_completed_query_changed")
        run = Run.__new__(Run)
        run.path,run.manifest = path,manifest
        if "error_type" in run.manifest:
            run.manifest.setdefault("attempt_failures",[]).append({key:run.manifest.pop(key)
                for key in ["error_type","error_message","finished_at"] if key in run.manifest})
    else:
        run = Run(path,"full_source_cohort_routes_and_local_ad_composition")
    save_json(path / "config.json",config)
    run.manifest.update(status="running",population="all_supplied_histories",
        risk_denominators="not_identified_for_unemployment_or_search",
        source_rule="inherited_full_history_explicit_US_endpoints",
        producer_sha256=checksum(Path(__file__)),
        inherited_producer_sha256=checksum(ROOT / "scripts/build_lightcast_thesis.py"))
    run.flush()
    try:
        with connect(args.connection,"lightcast_cohort_" + args.run_id,config) as conn:
            if not (path / "tables_before.json").exists():
                discover(conn,run)
            for label,builder,unpack in builders:
                done = any(entry.get("label") == label and entry.get("status") == "complete"
                           for entry in run.manifest["queries"])
                if done:
                    panel = path / (label + ".parquet")
                else:
                    enforce_budget(conn,run,config,label)
                    sql = builder(config)
                    (path / (label + ".sql")).write_text(sql)
                    run.query(conn,label + "_explain","EXPLAIN USING JSON " + sql)
                    panel = execute_panel(conn,run,label,sql)
                summary = "profile_summary" if label == "cohort_profile_panel" else "postings_summary"
                if done and summary in run.manifest:
                    print("Retaining completed local stage " + label,flush=True)
                    continue
                unpack(run,panel,config)
            finish_evidence(conn,run)
            if run.manifest["source_consistency"] != "no_change_detected_not_atomic":
                raise ValueError("source_markers_changed_during_acquisition")
            run.manifest.update(status="complete",finished_at=now())
            run.flush()
            final_acceptance(conn,run)
        print("Completed aggregate release " + str(path),flush=True)
        return 0
    except BaseException as exc:
        if run.manifest.get("status") != "complete":
            run.manifest.update(status="failed",finished_at=now(),error_type=type(exc).__name__,error_message=str(exc)[:2000])
            run.flush()
        print("Stopped " + type(exc).__name__ + ": " + str(exc)[:1000],file=sys.stderr,flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
