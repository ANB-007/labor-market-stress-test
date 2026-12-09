"""Build full-source thesis count panels inside Snowflake and cache derived inputs.

Inputs:
    config/lightcast_thesis.json
    Lightcast Snowflake share
Outputs:
    raw_data/lightcast/releases/<run_id>/
"""

from __future__ import annotations

import argparse
import contextlib
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import re
import sys
import time

from acquire_lightcast import ROOT, SOURCE, Run, checksum, discover, finish_evidence, now, save_json


PRIMARY_TRANSITIONS = (
    "employer_change_same_month", "employer_change_adjacent", "employer_change_gap"
)


def validate_config(config):
    if not 1900 <= config["first_year"] <= config["last_year"] <= 2100:
        raise ValueError("invalid_analysis_years")
    if not 30 <= config["statement_timeout_seconds"] <= 1800:
        raise ValueError("invalid_statement_timeout")
    if not 0 < config["maximum_monitor_credit_delta"] <= 40:
        raise ValueError("invalid_credit_budget")
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", config["reference_month"]):
        raise ValueError("invalid_reference_date")


def profile_cte(config):
    cutoff = str(config["last_year"] + 1) + "-01-01"
    window = "(PARTITION BY person_id ORDER BY start_date,COALESCE(end_date,\'9999-12-01\'::DATE),employer_id,soc,title_raw,state_raw)"
    return f"""WITH raw AS (
 SELECT ID AS person_id, NULLIF(TRIM(COMPANY),'') AS employer_id,
        SOC_2021_5 AS soc, START_DATE AS start_date, END_DATE AS end_date,
        IS_CURRENT AS is_current, LOWER(TRIM(STATE_RAW)) AS state_raw,
        TITLE_RAW AS title_raw, NATION AS profile_nation,
        LOWER(TRIM(NATION_RAW)) AS raw_job_nation,
        CASE WHEN LOWER(TRIM(NATION_RAW)) IN
          ('united states','united states of america','usa','us','u.s.','u.s.a.') THEN 'USA'
          WHEN NULLIF(TRIM(NATION_RAW),'') IS NOT NULL THEN 'OTHER'
          ELSE NULL END AS nation
 FROM {SOURCE}.US_PROFILES_JOBS
), deduplicated AS (
 SELECT person_id, employer_id, soc, start_date, end_date, is_current,
        state_raw, title_raw, profile_nation, raw_job_nation, nation, COUNT(*) AS source_rows
 FROM raw GROUP BY ALL
), flagged AS (
 SELECT *, MAX(IFF(start_date IS NULL,COALESCE(end_date,'9999-12-01'::DATE),NULL))
   OVER(PARTITION BY person_id) AS latest_possible_undated_end
 FROM deduplicated
), dated AS (
 SELECT *, COUNT(*) OVER(PARTITION BY person_id,start_date) AS start_ties
 FROM flagged WHERE person_id IS NOT NULL AND start_date IS NOT NULL
   AND start_date < '{cutoff}'::DATE
), sequenced AS (
 SELECT *, LAG(employer_id) OVER {window} AS origin_employer,
   LAG(soc) OVER {window} AS origin_soc, LAG(start_date) OVER {window} AS origin_start,
   LAG(end_date) OVER {window} AS origin_end, LAG(start_ties) OVER {window} AS origin_start_ties,
   LAG(nation) OVER {window} AS origin_nation,
   LAG(state_raw) OVER {window} AS origin_state_raw,
   MAX(COALESCE(end_date,'9999-12-01'::DATE)) OVER(
     PARTITION BY person_id ORDER BY start_date,COALESCE(end_date,'9999-12-01'::DATE),
       employer_id,soc,title_raw,state_raw
     ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS prior_max_end
 FROM dated
), classified AS (
 SELECT *, YEAR(start_date) AS transition_year,
   DATEDIFF('month',origin_end,start_date) AS gap_months,
   CASE WHEN origin_start IS NULL THEN 'first_observed_episode'
        WHEN nation IS NULL OR origin_nation IS NULL THEN 'country_unobserved'
        WHEN nation <> 'USA' OR origin_nation <> 'USA' THEN 'outside_us_sequence'
        WHEN start_ties > 1 OR origin_start_ties > 1 THEN 'tied_start_ambiguous'
        WHEN end_date < start_date OR origin_end < origin_start THEN 'invalid_interval'
        WHEN latest_possible_undated_end >= origin_start THEN 'undated_history_ambiguous'
        WHEN employer_id IS NULL OR origin_employer IS NULL
             OR LOWER(employer_id) IN ('0','unknown','[none]')
             OR LOWER(origin_employer) IN ('0','unknown','[none]') THEN 'employer_missing'
        WHEN employer_id = origin_employer THEN 'same_employer_internal'
        WHEN origin_end IS NULL THEN 'origin_end_unobserved'
        WHEN DATE_TRUNC('month',prior_max_end) > DATE_TRUNC('month',start_date)
             THEN 'overlapping_history_ambiguous'
        WHEN soc IS NULL OR origin_soc IS NULL OR NOT REGEXP_LIKE(soc,'[0-9]{{2}}-[0-9]{{4}}')
          OR NOT REGEXP_LIKE(origin_soc,'[0-9]{{2}}-[0-9]{{4}}')
          OR soc = '99-9999' OR origin_soc = '99-9999' THEN 'occupation_missing'
        WHEN gap_months = 0 THEN 'employer_change_same_month'
        WHEN gap_months = 1 THEN 'employer_change_adjacent'
        WHEN gap_months > 1 THEN 'employer_change_gap'
        ELSE 'overlapping_history_ambiguous' END AS transition_class,
   CASE WHEN gap_months IS NULL THEN 'unknown'
        WHEN gap_months < 0 THEN 'overlap'
        WHEN gap_months = 0 THEN 'same_month'
        WHEN gap_months = 1 THEN 'adjacent_month'
        WHEN gap_months <= 3 THEN 'two_to_three_months'
        WHEN gap_months <= 12 THEN 'four_to_twelve_months'
        ELSE 'over_twelve_months' END AS gap_class
 FROM sequenced
)"""


def profile_query(config):
    start, end = config["first_year"], config["last_year"]
    primary = ",".join("'" + x + "'" for x in PRIMARY_TRANSITIONS)
    return profile_cte(config) + f"""
 SELECT 'transition' AS record_type, transition_year, origin_soc,
   soc AS destination_soc, 'US' AS geography, transition_class,gap_class,
   COUNT(*) AS flow_count, SUM(source_rows) AS source_row_count,
   'observed_us_job_transition' AS coverage_status
 FROM classified WHERE transition_year BETWEEN {start} AND {end}
   AND transition_class IN ({primary})
 GROUP BY ALL
 UNION ALL
 SELECT 'transition_state',transition_year,origin_soc,soc,
   COALESCE(state_raw,'UNLOCATED'),transition_class,gap_class,
   COUNT(*),SUM(source_rows),'reported_destination_state_raw'
 FROM classified WHERE transition_year BETWEEN {start} AND {end}
   AND transition_class IN ({primary})
 GROUP BY ALL
 UNION ALL
 SELECT 'episode_audit',transition_year,NULL,NULL,'US',transition_class,gap_class,
   COUNT(*),SUM(source_rows),'classified_dated_episode'
 FROM classified GROUP BY ALL
 UNION ALL
 SELECT 'coverage_start',YEAR(start_date),NULL,soc,'US','episode_start','not_applicable',
   COUNT(*),SUM(source_rows),'observed_source_episode'
 FROM flagged WHERE nation='USA' AND start_date IS NOT NULL AND YEAR(start_date) BETWEEN {start} AND {end}
 GROUP BY ALL
 UNION ALL
 SELECT 'coverage_end',YEAR(end_date),soc,NULL,'US','episode_end','not_applicable',
   COUNT(*),SUM(source_rows),'observed_source_episode'
 FROM flagged WHERE nation='USA' AND end_date IS NOT NULL AND YEAR(end_date) BETWEEN {start} AND {end}
 GROUP BY ALL
 UNION ALL
 SELECT 'raw_audit',NULL,NULL,NULL,'US',
   CASE WHEN person_id IS NULL THEN 'missing_person_id'
        WHEN start_date IS NULL THEN 'missing_start_date'
        WHEN start_date >= '{end+1}-01-01'::DATE THEN 'after_analysis_cutoff'
        ELSE 'dated_in_scope' END,'not_applicable',COUNT(*),SUM(source_rows),'source_row_accounting'
 FROM flagged GROUP BY ALL
 UNION ALL
 SELECT 'worker_audit',transition_year,NULL,NULL,'US',transition_class,'not_applicable',
   COUNT(DISTINCT person_id),SUM(source_rows),'distinct_people_by_class_not_additive'
 FROM classified GROUP BY ALL
 UNION ALL
 SELECT 'worker_audit',NULL,NULL,NULL,'US','all_supplied_people','not_applicable',
   COUNT(DISTINCT person_id),SUM(source_rows),'distinct_source_people'
 FROM flagged
 UNION ALL
 SELECT 'country_audit',NULL,NULL,NULL,COALESCE(raw_job_nation,'UNKNOWN'),COALESCE(nation,'UNKNOWN'),'not_applicable',
   COUNT(*),SUM(source_rows),'source_country_codes'
 FROM flagged GROUP BY ALL
"""


def posting_cte(config):
    cutoff = str(config["last_year"] + 1) + "-01-01"
    return f"""WITH source_rows AS (
 SELECT ID,POSTED,EXPIRED,LAST_UPDATED_TIMESTAMP,SOC_2021_5 AS soc,
   STATE,COUNTY,NAICS2,REMOTE_TYPE,COMPANY_IS_STAFFING,DUPLICATES,
   COUNT(*) OVER(PARTITION BY ID) AS source_id_rows,
   ROW_NUMBER() OVER(PARTITION BY ID ORDER BY LAST_UPDATED_TIMESTAMP DESC,
     POSTED DESC,EXPIRED DESC,SOC_2021_5,STATE,COUNTY,NAICS2,REMOTE_TYPE) AS id_rank
 FROM {SOURCE}.US_POSTINGS WHERE POSTED < '{cutoff}'::DATE OR POSTED IS NULL
), deduplicated AS (
 SELECT *, COALESCE(REMOTE_TYPE,'UNKNOWN') AS remote_code,
   CASE WHEN REMOTE_TYPE = '1' THEN 'REMOTE'
        WHEN TRY_TO_NUMBER(STATE) BETWEEN 1 AND 99 THEN LPAD(STATE,2,'0')
        ELSE 'UNLOCATED' END AS state_fips,
   CASE WHEN REMOTE_TYPE = '1' THEN 'REMOTE'
        WHEN TRY_TO_NUMBER(COUNTY) BETWEEN 1001 AND 99999 THEN LPAD(COUNTY,5,'0')
        ELSE 'UNLOCATED' END AS county_fips,
   COALESCE(NAICS2,'UNKNOWN') AS industry,
   CASE WHEN ID IS NULL THEN 'missing_id'
        WHEN POSTED IS NULL THEN 'missing_posted_date'
        WHEN EXPIRED < POSTED THEN 'invalid_interval'
        WHEN EXPIRED IS NULL THEN 'open_interval'
        ELSE 'closed_interval' END AS lifecycle_status
 FROM source_rows WHERE id_rank=1
), valid AS (
 SELECT * FROM deduplicated WHERE lifecycle_status IN ('open_interval','closed_interval')
), events AS (
 SELECT LAST_DAY(POSTED) AS month,soc,state_fips,industry,remote_code,
   COUNT(*) AS new_ads,0 AS expired_ads,COUNT(*) AS ad_delta
 FROM valid GROUP BY ALL
 UNION ALL
 SELECT LAST_DAY(EXPIRED),soc,state_fips,industry,remote_code,
   0,COUNT(*),-COUNT(*)
 FROM valid WHERE EXPIRED IS NOT NULL AND EXPIRED < '{cutoff}'::DATE GROUP BY ALL
)"""


def posting_query(config):
    ref = config["reference_month"]
    return posting_cte(config) + f"""
 SELECT 'event' AS record_type,month,soc AS destination_soc,state_fips,
   NULL AS county_fips,industry AS naics2,remote_code AS remote_type,
   SUM(new_ads) AS new_ads,SUM(expired_ads) AS expired_ads,SUM(ad_delta) AS active_ads,
   'lifecycle_event' AS coverage_status
 FROM events GROUP BY ALL
 UNION ALL
 SELECT 'reference_county','{ref}'::DATE,soc,state_fips,county_fips,industry,remote_code,
   0,0,COUNT(*),'reconstructed_active_ad_not_position'
 FROM valid WHERE POSTED <= '{ref}'::DATE AND (EXPIRED > '{ref}'::DATE OR EXPIRED IS NULL)
 GROUP BY ALL
 UNION ALL
 SELECT 'audit',NULL,NULL,NULL,NULL,NULL,NULL,COUNT(*),SUM(source_id_rows),
   SUM(COALESCE(DUPLICATES,0)),lifecycle_status
 FROM deduplicated GROUP BY lifecycle_status
 UNION ALL
 SELECT 'audit',NULL,NULL,NULL,NULL,NULL,NULL,COUNT(*),0,0,'long_interval_over_365_days'
 FROM valid WHERE DATEDIFF('day',POSTED,COALESCE(EXPIRED,'{ref}'::DATE)) > 365
"""


def skill_query(config):
    return f"""WITH profiles AS (
      SELECT ID,SOC_2021_5 AS source_soc,ARRAY_DISTINCT(SKILLS) AS skills
      FROM {SOURCE}.US_PROFILES
      QUALIFY ROW_NUMBER() OVER(PARTITION BY ID ORDER BY PROFILE_LAST_SEEN_DATE DESC,
        LAST_PROFILE_UPDATE_DATE DESC,SOC_2021_5)=1
    )
    SELECT 'skill' AS record_type,source_soc,f.value::STRING AS skill_id,
      COUNT(*) AS profile_count,'latest_profile_cross_section' AS coverage_status
    FROM profiles,LATERAL FLATTEN(input=>skills) f GROUP BY ALL
    UNION ALL
    SELECT 'coverage',source_soc,NULL,COUNT(*),'all_profiles_in_source'
    FROM profiles GROUP BY source_soc
    UNION ALL
    SELECT 'coverage_missing_skills',source_soc,NULL,COUNT(*),'skills_missing_or_empty'
    FROM profiles WHERE skills IS NULL OR ARRAY_SIZE(skills)=0 GROUP BY source_soc
    """


def connect(name, tag, config):
    import snowflake.connector
    print("Connecting to Snowflake; use browser sign-in if requested.", flush=True)
    with contextlib.redirect_stdout(io.StringIO()):
        return snowflake.connector.connect(
            connection_name=name,warehouse=WAREHOUSE,database=DB,
            schema=SCHEMA,login_timeout=180,network_timeout=120,
            socket_timeout=120,client_prefetch_threads=2,
            session_parameters={"QUERY_TAG":tag,
                "STATEMENT_TIMEOUT_IN_SECONDS":config["statement_timeout_seconds"],
                "STATEMENT_QUEUED_TIMEOUT_IN_SECONDS":30})


def execute_panel(conn, run, label, sql):
    import pyarrow.parquet as pq
    entry={"label":label,"sql":sql,"started_at":now()}
    run.manifest["queries"].append(entry)
    run.flush()
    path=run.path/(label+".parquet")
    partial=path.with_suffix(".parquet.part")
    writer=None
    count=0
    start=time.monotonic()
    try:
        with conn.cursor() as cur:
            cur.execute_async(sql)
            entry["query_id"]=cur.sfqid
            entry["status"]="running"
            run.flush()
            print(label+" query_id="+cur.sfqid,flush=True)
            while conn.is_still_running(conn.get_query_status_throw_if_error(cur.sfqid)):
                time.sleep(5)
            cur.get_results_from_sfqid(cur.sfqid)
            for table in cur.fetch_arrow_batches():
                table=table.rename_columns([n.lower() for n in table.column_names])
                if writer is None: writer=pq.ParquetWriter(partial,table.schema,compression="zstd")
                writer.write_table(table)
                count+=table.num_rows
        if writer is None: raise ValueError("empty_panel_result")
        writer.close();writer=None
        partial.replace(path)
        entry.update(status="complete",rows=count)
        run.manifest["files"].append({"path":path.name,"rows":count,
            "bytes":path.stat().st_size,"sha256":checksum(path)})
        print(label+" rows="+str(count),flush=True)
        return path
    except BaseException as exc:
        entry.update(status="failed",error_type=type(exc).__name__,
            error_code=getattr(exc,"errno",None),error_message=str(exc)[:2000])
        raise
    finally:
        if writer is not None: writer.close()
        entry.update(finished_at=now(),elapsed_seconds=time.monotonic()-start)
        run.flush()


def write_frame(run, frame, name):
    path=run.path/(name+".parquet")
    frame.to_parquet(path,index=False,compression="zstd")
    run.manifest["files"].append({"path":path.name,"rows":len(frame),
       "bytes":path.stat().st_size,"sha256":checksum(path)})
    run.flush()


def local_connection(run):
    import duckdb
    conn=duckdb.connect()
    conn.execute("SET memory_limit='2GB'")
    conn.execute("SET threads=2")
    temp=str(run.path/'local_spill').replace("'","''")
    conn.execute("SET temp_directory='"+temp+"'")
    return conn


def copy_panel(run, conn, sql, name):
    path=run.path/(name+".parquet")
    partial=path.with_suffix(".parquet.part")
    target=str(partial).replace("'","''")
    conn.execute("COPY ("+sql+") TO '"+target+"' (FORMAT PARQUET,COMPRESSION ZSTD)")
    partial.replace(path)
    rows=conn.execute("SELECT COUNT(*) FROM read_parquet(?)",[str(path)]).fetchone()[0]
    run.manifest["files"]=[x for x in run.manifest["files"] if x["path"]!=path.name]
    run.manifest["files"].append({"path":path.name,"rows":rows,
       "bytes":path.stat().st_size,"sha256":checksum(path)})
    run.flush()


def unpack_profiles(run,path):
    with local_connection(run) as conn:
        source=str(path).replace("'","''")
        conn.execute("CREATE VIEW panel AS SELECT * FROM read_parquet('"+source+"')")
        for kind,name in (("transition","transition_counts"),("transition_state","transition_counts_state"),
                          ("episode_audit","profile_episode_audit"),("raw_audit","profile_raw_audit"),
                          ("worker_audit","profile_worker_audit"),("country_audit","profile_country_audit")):
            copy_panel(run,conn,"SELECT * EXCLUDE(record_type) FROM panel WHERE record_type='"+kind+"'",name)
        copy_panel(run,conn,"SELECT COALESCE(destination_soc,origin_soc) source_soc,transition_year,"
          "REPLACE(record_type,'coverage_','') coverage_basis,flow_count episode_count,"
          "source_row_count,coverage_status FROM panel WHERE record_type IN ('coverage_start','coverage_end')",
          "profile_flow_coverage")


def reconstruct_postings(events, config):
    import pandas as pd
    keys=["destination_soc","state_fips","naics2","remote_type"]
    events=events.copy()
    events["month"]=pd.to_datetime(events.month)
    for key in keys: events[key]=events[key].fillna("UNKNOWN")
    events=events.groupby(keys+["month"],dropna=False,observed=True)[["new_ads","expired_ads","active_ads"]].sum()
    months=pd.date_range(f'{config["first_year"]}-01-01',f'{config["last_year"]}-12-31',freq="ME")
    output=[]
    for values,part in events.groupby(level=keys,observed=True,sort=False):
        part=part.droplevel(keys).sort_index()
        balance=part["active_ads"].cumsum()
        if (balance < 0).any(): raise ValueError("negative_reconstructed_ad_stock")
        result=part.reindex(months,fill_value=0)
        result["active_ads"]=balance.reindex(balance.index.union(months)).sort_index().ffill().reindex(months).fillna(0)
        result=result.loc[(result!=0).any(axis=1)].copy()
        for key,value in zip(keys,values): result[key]=value
        result.index.name="month"
        output.append(result.reset_index())
    combined=pd.concat(output,ignore_index=True)
    for col in ("new_ads","expired_ads","active_ads"): combined[col]=combined[col].astype("int64")
    combined["coverage_status"]="reconstructed_active_ad_not_position"
    return combined


def unpack_postings(run,path,config):
    with local_connection(run) as conn:
        source=str(path).replace("'","''")
        conn.execute("CREATE VIEW panel AS SELECT * FROM read_parquet('"+source+"')")
        copy_panel(run,conn,"SELECT * EXCLUDE(record_type,county_fips,coverage_status) FROM panel WHERE record_type='event'",
                   "postings_events")
        conn.execute("CREATE VIEW events AS SELECT month::DATE AS month,COALESCE(destination_soc,'UNKNOWN') destination_soc,"
            "state_fips,naics2,remote_type,new_ads::BIGINT new_ads,expired_ads::BIGINT expired_ads,"
            "active_ads::BIGINT ad_delta FROM panel WHERE record_type='event'")
        conn.execute("CREATE VIEW spans AS SELECT *,SUM(ad_delta) OVER w active_ads,LEAD(month) OVER w next_month "
            "FROM events WINDOW w AS (PARTITION BY destination_soc,state_fips,naics2,remote_type ORDER BY month)")
        if conn.execute("SELECT COUNT(*) FROM spans WHERE active_ads<0").fetchone()[0]:
            raise ValueError("negative_reconstructed_ad_stock")
        start=str(config['first_year'])+'-01-31'
        end=str(config['last_year'])+'-12-31'
        sql=f"""SELECT LAST_DAY(t.month)::DATE AS month,destination_soc,state_fips,naics2,remote_type,
          active_ads::BIGINT active_ads,CASE WHEN LAST_DAY(t.month)=s.month THEN new_ads ELSE 0 END::BIGINT new_ads,
          CASE WHEN LAST_DAY(t.month)=s.month THEN expired_ads ELSE 0 END::BIGINT expired_ads,
          'reconstructed_active_ad_not_position' coverage_status
          FROM spans s, LATERAL generate_series(
            GREATEST(DATE_TRUNC('month',s.month),DATE_TRUNC('month','{start}'::DATE)),
            LEAST(COALESCE(DATE_TRUNC('month',next_month)-INTERVAL '1 month',DATE_TRUNC('month','{end}'::DATE)),
                  DATE_TRUNC('month','{end}'::DATE)),INTERVAL '1 month') t(month)
          WHERE active_ads<>0 OR LAST_DAY(t.month)=s.month"""
        copy_panel(run,conn,sql,"postings_monthly")
        monthly=str(run.path/'postings_monthly.parquet').replace("'","''")
        copy_panel(run,conn,"SELECT month,destination_soc,SUM(active_ads)::BIGINT active_ads,"
            "SUM(new_ads)::BIGINT new_ads,SUM(expired_ads)::BIGINT expired_ads,"
            "'reconstructed_active_ad_not_position' coverage_status FROM read_parquet('"+monthly+"') GROUP BY ALL",
            "postings_monthly_national")
        copy_panel(run,conn,"SELECT * EXCLUDE(record_type) FROM panel WHERE record_type='reference_county'",
            "postings_reference_county")
        copy_panel(run,conn,"SELECT * EXCLUDE(record_type) FROM panel WHERE record_type='audit'","postings_stock_audit")


def enforce_budget(conn,run,config,label):
    rows=run.query(conn,"budget_"+label,"f"SHOW RESOURCE MONITORS LIKE '{MONITOR}'"")
    if len(rows)!=1: raise ValueError("monitor_unavailable")
    current=float(rows[0]["used_credits"])
    limit=float(rows[0]["credit_quota"])
    initial=run.manifest.setdefault("initial_used_credits",current)
    if current-initial>=config["maximum_monitor_credit_delta"] or limit-current<config["minimum_remaining_credits"]:
        raise ValueError("research_execution_budget_reached")
    run.flush()


def validate_resume(path,manifest,config):
    saved_config=path/"config.json"
    if saved_config.exists() and json.loads(saved_config.read_text())!=config:
        raise ValueError("resume_config_changed_requires_new_release")
    builders={"profile_panel":profile_query,"posting_panel":posting_query,
              "profile_skill_counts":skill_query}
    for entry in manifest.get("queries",[]):
        label=entry.get("label")
        if entry.get("status")=="complete" and label in builders:
            if entry.get("sql")!=builders[label](config):
                raise ValueError("resume_source_query_changed_requires_new_release")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=ROOT/"config/lightcast_thesis.json")
    parser.add_argument("--connection",default=CONNECTION)
    parser.add_argument("--run-id",default=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    parser.add_argument("--only",choices=["all","profiles","postings"],default="all")
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--render-sql",type=Path)
    parser.add_argument("--with-skills",action="store_true")
    parser.add_argument("--await-acceptance-file",type=Path)
    args=parser.parse_args()
    config=json.loads(args.config.read_text());validate_config(config)
    if not re.fullmatch(r"[A-Za-z0-9_-]+",args.run_id): parser.error("invalid run id")
    if args.render_sql:
        args.render_sql.mkdir(parents=True,exist_ok=True)
        (args.render_sql/"profiles.sql").write_text(profile_query(config))
        (args.render_sql/"postings.sql").write_text(posting_query(config))
        return 0
    path=ROOT/"raw_data/lightcast/releases"/args.run_id
    if args.resume:
        manifest=json.loads((path/"manifest.json").read_text())
        if manifest["status"]=="complete": raise ValueError("completed_release_is_immutable")
        validate_resume(path,manifest,config)
        run=Run.__new__(Run);run.path=path;run.manifest=manifest
        run.manifest["status"]="running"
    else:
        run=Run(path,"full_eligible_thesis_derived_inputs")
    save_json(path/"config.json",config)
    run.manifest.update(started_at=run.manifest.get("started_at",now()),
        source_soc_version=config["source_soc_version"],
        population="all_supplied_source_histories",
        analysis_population="us_job_to_us_job_transitions",
        job_country_basis="NATION_RAW",
        limitations=["profile_selection_not_probability_sample","monthly_episode_dates",
            "unobserved_main_job_conservative_nonoverlap_rule","current_revision_not_historical_vintages",
            "advertisements_not_positions","license_redistribution_terms_not_supplied",
            "lifecycle_interval_assumes_no_unobserved_reactivation"])
    run.manifest["implemented_source_rules"]={
        "job_country":"NATION_RAW_explicit_US_both_ends_after_full_sequence",
        "country_missing":"transition_unknown_not_person_exclusion",
        "current_profile_country":"not_used_as_historical_job_country",
        "profile_dates":"month_intervals_overlap_and_tie_flags",
        "posting_stock":"unique_ID_lifecycle_event_differences",
        "local_materialization":"duckdb_2GB_sparse_event_spans"}
    try:
        with connect(args.connection,"lightcast_thesis_"+args.run_id,config) as conn:
            if not (path/"tables_before.json").exists(): discover(conn,run)
            for label,builder,unpack in (("profile_panel",profile_query,unpack_profiles),
                                         ("posting_panel",posting_query,unpack_postings)):
                if args.only!="all" and ((args.only=="profiles") != (label=="profile_panel")): continue
                if any(x.get("label")==label and x.get("status")=="complete" for x in run.manifest["queries"]):
                    panel=path/(label+".parquet")
                else:
                    enforce_budget(conn,run,config,label)
                    sql=builder(config)
                    (path/(label+".sql")).write_text(sql)
                    run.query(conn,label+"_explain","EXPLAIN USING JSON "+sql)
                    panel=execute_panel(conn,run,label,sql)
                if label=="profile_panel": unpack(run,panel)
                else: unpack(run,panel,config)
            if args.with_skills:
                enforce_budget(conn,run,config,"skills")
                execute_panel(conn,run,"profile_skill_counts",skill_query(config))
            finish_evidence(conn,run)
            run.manifest.update(status="complete" if args.only=="all" else "partial_complete",finished_at=now())
            run.flush()
            if args.await_acceptance_file:
                print("Inputs complete; connection retained for final source-marker check.",flush=True)
                deadline=time.monotonic()+7200
                while not args.await_acceptance_file.exists() and time.monotonic()<deadline:
                    time.sleep(5)
                if args.await_acceptance_file.exists():
                    acceptance_path=ROOT/"raw_data/lightcast/acceptances"/(args.run_id+"_"+
                        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
                    acceptance=Run(acceptance_path,"final_source_marker_check")
                    discover(conn,acceptance)
                    from acquire_lightcast import table_markers,metadata_markers
                    stable=table_markers(json.loads((run.path/"tables_after.json").read_text()))==table_markers(
                        json.loads((acceptance.path/"tables_before.json").read_text()))
                    for table in ("us_profiles_meta","us_postings_meta"):
                        stable=stable and metadata_markers(json.loads((run.path/(table+"_after.json")).read_text()))==metadata_markers(
                            json.loads((acceptance.path/(table+"_before.json")).read_text()))
                    acceptance.manifest.update(status="complete",source_release_id=args.run_id,
                        source_release_manifest_sha256=checksum(run.path/"manifest.json"),
                        source_markers_unchanged=stable,
                        freshness_status="same_source_markers_not_atomic" if stable else "source_changed_refresh_required",
                        finished_at=now())
                    acceptance.flush()
                    print("Final source-marker check unchanged="+str(stable),flush=True)
        print("Completed derived release "+str(path),flush=True)
        return 0
    except BaseException as exc:
        if run.manifest.get("status")!="complete":
            run.manifest.update(status="failed",finished_at=now(),error_type=type(exc).__name__,
                                error_message=str(exc)[:2000])
        print("Stopped "+type(exc).__name__+": "+str(exc)[:1000],file=sys.stderr,flush=True)
        return 1
    finally: run.flush()


if __name__=="__main__":
    raise SystemExit(main())
