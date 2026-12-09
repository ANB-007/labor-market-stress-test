"""Bounded read-only all-occupation local advertising update, Jan2025-Aug2026.

Preserves the accepted ad lifecycle and remote-location semantics. Opening and
closing stocks permit exact local reconstruction. Ads are not filled positions.
"""
from pathlib import Path
import json
import os
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'scripts'))
from acquire_lightcast import Run, checksum, discover, finish_evidence, now, save_json
from build_lightcast_thesis import connect, enforce_budget

SQL = """WITH source_rows AS (
 SELECT ID,POSTED,EXPIRED,LAST_UPDATED_TIMESTAMP,SOC_2021_5 AS soc,
   STATE,COUNTY,NAICS2,REMOTE_TYPE,DUPLICATES,
   COUNT(*) OVER(PARTITION BY ID) AS source_id_rows,
   ROW_NUMBER() OVER(PARTITION BY ID ORDER BY LAST_UPDATED_TIMESTAMP DESC,
     POSTED DESC,EXPIRED DESC,SOC_2021_5,STATE,COUNTY,NAICS2,REMOTE_TYPE) AS id_rank
 FROM {SOURCE}.US_POSTINGS
 WHERE POSTED < '2026-09-01'::DATE OR POSTED IS NULL
), deduplicated AS (
 SELECT *,COALESCE(REMOTE_TYPE,'UNKNOWN') AS remote_code,
   CASE WHEN REMOTE_TYPE='1' THEN 'REMOTE'
        WHEN TRY_TO_NUMBER(STATE) BETWEEN 1 AND 99 THEN LPAD(STATE,2,'0')
        ELSE 'UNLOCATED' END AS state_fips,
   CASE WHEN REMOTE_TYPE='1' THEN 'REMOTE'
        WHEN TRY_TO_NUMBER(COUNTY) BETWEEN 1001 AND 99999 THEN LPAD(COUNTY,5,'0')
        ELSE 'UNLOCATED' END AS county_fips,
   CASE WHEN ID IS NULL THEN 'missing_id'
        WHEN POSTED IS NULL THEN 'missing_posted_date'
        WHEN EXPIRED < POSTED THEN 'invalid_interval'
        WHEN EXPIRED IS NULL THEN 'open_interval'
        ELSE 'closed_interval' END AS lifecycle_status
 FROM source_rows WHERE id_rank=1
), valid AS (
 SELECT * FROM deduplicated WHERE lifecycle_status IN ('open_interval','closed_interval')
), events AS (
 SELECT LAST_DAY(POSTED) AS month,soc,state_fips,county_fips,remote_code,
   COUNT(*) AS new_ads,0 AS expired_ads,COUNT(*) AS ad_delta
 FROM valid WHERE POSTED >= '2025-01-01'::DATE GROUP BY ALL
 UNION ALL
 SELECT LAST_DAY(EXPIRED),soc,state_fips,county_fips,remote_code,
   0,COUNT(*),-COUNT(*)
 FROM valid WHERE EXPIRED >= '2025-01-01'::DATE AND EXPIRED < '2026-09-01'::DATE GROUP BY ALL
)
 SELECT 'event' AS record_type,month,soc AS destination_soc,state_fips,county_fips,
   remote_code AS remote_type,SUM(new_ads) AS new_ads,SUM(expired_ads) AS expired_ads,
   SUM(ad_delta) AS ad_delta,'unique_ad_lifecycle_event' AS coverage_status
 FROM events GROUP BY ALL
 UNION ALL
 SELECT 'opening','2024-12-31'::DATE,soc,state_fips,county_fips,remote_code,
   0,0,COUNT(*),'direct_opening_active_ads'
 FROM valid WHERE POSTED<='2024-12-31'::DATE AND (EXPIRED>'2024-12-31'::DATE OR EXPIRED IS NULL)
 GROUP BY ALL
 UNION ALL
 SELECT 'reference','2026-08-31'::DATE,soc,state_fips,county_fips,remote_code,
   0,0,COUNT(*),'direct_reference_active_ads'
 FROM valid WHERE POSTED<='2026-08-31'::DATE AND (EXPIRED>'2026-08-31'::DATE OR EXPIRED IS NULL)
 GROUP BY ALL
 UNION ALL
 SELECT 'audit',NULL,NULL,NULL,NULL,NULL,COUNT(*),SUM(source_id_rows),
   SUM(COALESCE(DUPLICATES,0)),lifecycle_status
 FROM deduplicated GROUP BY lifecycle_status
"""


def execute_bounded(conn, run, sql, config):
    import pyarrow.parquet as pq
    label = 'recent_county_posting_events'
    entry = dict(label=label, sql=sql, started_at=now())
    run.manifest['queries'].append(entry)
    run.flush()
    path = run.path / (label + '.parquet')
    partial = path.with_suffix('.parquet.part')
    writer = None
    count = 0
    start = time.monotonic()
    checked = start
    try:
        with conn.cursor() as cur:
            cur.execute_async(sql)
            entry.update(query_id=cur.sfqid, status='running')
            run.flush()
            print(label + ' query_id=' + cur.sfqid, flush=True)
            while conn.is_still_running(conn.get_query_status_throw_if_error(cur.sfqid)):
                time.sleep(5)
                if time.monotonic() - checked >= 30:
                    try:
                        enforce_budget(conn, run, config, 'during_' + str(round(time.monotonic() - start)))
                    except BaseException:
                        with conn.cursor() as cancel:
                            cancel.execute('SELECT SYSTEM$CANCEL_QUERY(%s)', (cur.sfqid,))
                        raise
                    checked = time.monotonic()
            cur.get_results_from_sfqid(cur.sfqid)
            for table in cur.fetch_arrow_batches():
                table = table.rename_columns([n.lower() for n in table.column_names])
                if writer is None:
                    writer = pq.ParquetWriter(partial, table.schema, compression='zstd')
                writer.write_table(table)
                count += table.num_rows
        if writer is None:
            raise ValueError('empty_panel_result')
        writer.close()
        writer = None
        partial.replace(path)
        entry.update(status='complete', rows=count, finished_at=now(), elapsed_seconds=time.monotonic()-start)
        run.manifest['files'].append(dict(path=path.name, rows=count, bytes=path.stat().st_size, sha256=checksum(path)))
        run.flush()
    finally:
        if writer is not None:
            writer.close()


def main():
    config = dict(statement_timeout_seconds=900, maximum_monitor_credit_delta=2,
        minimum_remaining_credits=10, maximum_explain_GiB=500,
        opening_date='2024-12-31', final_month='2026-08-31', first_month='2025-01-31',
        source_population='all SOCs/counties; no AI, wage, industry, or occupation gate',
        row_level_export=False, read_only_source=True,
        posting_interval='posted_inclusive_expired_exclusive',
        remote_allocation='retain_remote_national_unallocated')
    path = ROOT / 'raw_data/lightcast/releases/recent_county_postings_20261022_v1'
    if path.exists():
        run = Run.__new__(Run)
        run.path = path
        run.manifest = json.loads((path/'manifest.json').read_text())
        if run.manifest['status'] != 'failed' or run.manifest.get('queries'):
            raise ValueError('only_connection_failure_can_resume_automatically')
        if json.loads((path/'config.json').read_text()) != config:
            raise ValueError('resume_config_changed')
        for key in ['error_type', 'error_code', 'finished_at']:
            run.manifest.pop(key, None)
    else:
        run = Run(path, 'recent_all_occupation_county_advertising_2025_2026')
    save_json(path/'config.json', config)
    (path/'recent_county_posting_events.sql').write_text(SQL, encoding='ascii')
    run.manifest.update(status='running', producer_sha256=checksum(Path(__file__)), source_row_sampling=False)
    run.flush()
    try:
        with connect(os.environ.get('LIGHTCAST_SNOWFLAKE_CONNECTION', 'LIGHTCAST_READER'), 'lightcast_recent_county_postings_20261022_v1', config) as conn:
            discover(conn, run)
            enforce_budget(conn, run, config, 'before_recent_postings')
            explain = run.query(conn, 'recent_postings_explain', 'EXPLAIN USING JSON ' + SQL)
            stats = json.loads(next(iter(explain[0].values()))).get('GlobalStats', {})
            print(json.dumps(dict(explain_global_stats=stats)), flush=True)
            if float(stats.get('bytesAssigned', 0)) > 500 * 1024**3:
                raise ValueError('planned_scan_exceeds_500_GiB')
            execute_bounded(conn, run, SQL, config)
            finish_evidence(conn, run)
            if run.manifest['source_consistency'] != 'no_change_detected_not_atomic':
                raise ValueError('source_changed_during_extract')
            enforce_budget(conn, run, config, 'after_recent_postings')
        monitor = json.loads((path/'monitor_after.json').read_text())[0]
        run.manifest['execution_summary'] = dict(used_credits=float(monitor['used_credits']),
            remaining_credits=float(monitor['remaining_credits']),
            account_monitor_credit_delta=float(monitor['used_credits'])-run.manifest['initial_used_credits'],
            credit_scope='account monitor, may lag and include other work')
        run.manifest.update(status='complete', finished_at=now())
        run.flush()
        print(json.dumps(dict(status='complete', **run.manifest['execution_summary'])), flush=True)
    except BaseException as exc:
        run.manifest.update(status='failed', error_type=type(exc).__name__, error_code=getattr(exc,'errno',None), finished_at=now())
        run.flush()
        print('Acquisition failed: '+type(exc).__name__, flush=True)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
