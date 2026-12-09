"""Bounded aggregate local ending and occupied-stock acquisition, no person export."""
from pathlib import Path
import argparse
import json
import os
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from acquire_lightcast import Run, checksum, discover, finish_evidence, now, save_json
from build_lightcast_thesis import connect, enforce_budget

RELEASE = ROOT / 'raw_data/lightcast/releases/economy_wide_city_flows_20261023_v1'
ORIGINAL = ROOT / 'raw_data/lightcast/releases/historical_city_quality_20261004_v1/historical_city_recovery_quality_counts.sql'


def queries():
    original = ORIGINAL.read_text(encoding='ascii')
    prefix = original.split(' SELECT end_month AS event_month,origin_soc,origin_state_raw,origin_city_raw,')[0]
    ends = prefix + """ SELECT end_month AS event_month,origin_soc,origin_state_raw,origin_city_raw,
   origin_city_value_count,origin_nation,eligibility,first_end_in_year,observation_band,
   COUNT(*) AS all_endings,
   SUM(IFF(next_start IS NOT NULL AND DATEDIFF('month',island_end,next_start)=0,1,0)) AS immediate_any_endings,
   SUM(IFF(next_start IS NULL OR DATEDIFF('month',island_end,next_start)>0,1,0)) AS positive_gap_endings,
   SUM(IFF(next_start IS NULL,1,0)) AS no_any_return_by_cutoff,
   SUM(IFF(earliest_known_us_start_month IS NULL,1,0)) AS no_US_return_by_cutoff,
   SUM(IFF(earliest_known_us_start_month IS NULL OR DATEDIFF('month',end_month,earliest_known_us_start_month)>3,1,0)) AS no_US_return_h3,
   SUM(IFF(earliest_known_us_start_month IS NULL OR DATEDIFF('month',end_month,earliest_known_us_start_month)>6,1,0)) AS no_US_return_h6
 FROM classified WHERE end_month BETWEEN '2022-01-01'::DATE AND '2026-08-31'::DATE
 GROUP BY ALL
"""
    # Retain the exact source canonicalization and undated-history rule. The
    # only added stock classification is unambiguous historical city support.
    stock = original.split('),ordered AS (')[0] + """),stock_roles AS (
 SELECT * FROM dated WHERE start_date<'2026-09-01'::DATE
   AND COALESCE(end_date,'9999-12-01'::DATE)>'2022-01-01'::DATE
),points AS (
 SELECT person_id,GREATEST(start_date,'2022-01-01'::DATE) AS point FROM stock_roles
 UNION SELECT person_id,LEAST(COALESCE(end_date,'9999-12-01'::DATE),'2026-09-01'::DATE) FROM stock_roles
),segments AS (
 SELECT person_id,point AS segment_start,LEAD(point) OVER(PARTITION BY person_id ORDER BY point) AS segment_end
 FROM points
),classified AS (
 SELECT s.person_id,s.segment_start,s.segment_end,
   CASE WHEN COUNT(DISTINCT COALESCE(m.soc,'UNKNOWN'))=1 THEN MIN(m.soc) END AS soc,
   CASE WHEN COUNT(DISTINCT m.nation)=1 THEN MIN(m.nation) ELSE 'AMBIGUOUS' END AS nation,
   CASE WHEN COUNT(DISTINCT COALESCE(m.state_raw,'UNKNOWN'))=1 THEN MIN(m.state_raw) ELSE 'UNKNOWN' END AS state_raw,
   CASE WHEN MAX(m.canonical_city_value_count)=1 AND COUNT(DISTINCT COALESCE(m.city_raw,'UNKNOWN'))=1
     THEN MIN(m.city_raw) ELSE 'UNKNOWN' END AS city_raw,
   GREATEST(MAX(m.canonical_city_value_count),COUNT(DISTINCT COALESCE(m.city_raw,'UNKNOWN'))) AS city_value_count,
   CASE WHEN MAX(h.undated_possible_end)>=s.segment_start THEN 'undated_history_ambiguous'
        WHEN COUNT(DISTINCT m.nation)>1 OR MIN(m.nation)<>'USA' THEN 'outside_US_or_unknown'
        WHEN COUNT(DISTINCT COALESCE(m.soc,'UNKNOWN'))>1 OR MIN(m.soc) IS NULL
          OR NOT REGEXP_LIKE(MIN(m.soc),'[0-9]{2}-[0-9]{4}') OR MIN(m.soc)='99-9999'
          THEN 'occupation_unknown_or_concurrent_ambiguous'
        ELSE 'eligible' END AS eligibility
 FROM segments s JOIN stock_roles m ON s.person_id=m.person_id AND m.start_date<=s.segment_start
   AND COALESCE(m.end_date,'9999-12-01'::DATE)>s.segment_start
 JOIN history_flags h ON s.person_id=h.person_id
 WHERE s.segment_end>s.segment_start
 GROUP BY s.person_id,s.segment_start,s.segment_end
)
 SELECT 'stock_start' AS record_type,DATE_TRUNC('month',segment_start)::DATE AS month,
   soc,state_raw,city_raw,city_value_count,eligibility,COUNT(*) AS event_count
 FROM classified GROUP BY ALL
 UNION ALL
 SELECT 'stock_end',DATE_TRUNC('month',segment_end)::DATE,soc,state_raw,city_raw,city_value_count,eligibility,COUNT(*)
 FROM classified GROUP BY ALL
"""
    return {'city_monthly_endings': ends, 'city_monthly_stock_events': stock}


def extract(conn, run, label, sql, config):
    import pyarrow.parquet as pq
    entry = {'label': label, 'sql': sql, 'started_at': now()}
    run.manifest['queries'].append(entry); run.flush()
    path = RELEASE / (label + '.parquet'); partial = path.with_suffix('.parquet.part')
    writer = None; count = 0; start = time.monotonic(); checked = start
    try:
        with conn.cursor() as cur:
            cur.execute_async(sql); entry.update(query_id=cur.sfqid, status='running'); run.flush()
            print(label + ' query_id=' + cur.sfqid, flush=True)
            while conn.is_still_running(conn.get_query_status_throw_if_error(cur.sfqid)):
                time.sleep(5)
                if time.monotonic() - checked >= 30:
                    try:
                        enforce_budget(conn, run, config, label + '_during_' + str(round(time.monotonic()-start)))
                    except BaseException:
                        with conn.cursor() as cancel:
                            cancel.execute('SELECT SYSTEM$CANCEL_QUERY(%s)', (cur.sfqid,))
                        raise
                    checked = time.monotonic()
            cur.get_results_from_sfqid(cur.sfqid)
            for batch in cur.fetch_arrow_batches():
                batch = batch.rename_columns([c.lower() for c in batch.column_names])
                if writer is None:
                    writer = pq.ParquetWriter(partial, batch.schema, compression='zstd')
                writer.write_table(batch); count += batch.num_rows
        if writer is None:
            raise ValueError('no_aggregate_result')
        writer.close(); writer = None; partial.replace(path)
        entry.update(status='complete', rows=count, finished_at=now(), elapsed_seconds=time.monotonic()-start)
        run.manifest['files'].append({'path': path.name, 'rows': count, 'bytes': path.stat().st_size, 'sha256': checksum(path)})
        run.flush(); print(label + ' exported rows=' + str(count), flush=True)
    finally:
        if writer is not None:
            writer.close()


def main():
    p = argparse.ArgumentParser(); p.add_argument('--execute', action='store_true'); args = p.parse_args()
    RELEASE.mkdir(parents=True, exist_ok=True)
    sqls = queries()
    for name, sql in sqls.items():
        (RELEASE / (name + '.sql')).write_text(sql, encoding='ascii')
    if not args.execute:
        return 0
    config = {'statement_timeout_seconds': 900, 'maximum_monitor_credit_delta': 2,
        'minimum_remaining_credits': 10, 'maximum_explain_GiB': 500,
        'source_cutoff': '2026-08-31', 'event_window': ['2022-01', '2026-08'],
        'source_row_sampling': False, 'person_ids_exported': False, 'read_only_source': True,
        'stock_rule': 'same canonical roles, undated-history exclusion, month-start/end segment counts',
        'endings_rule': 'all employment island endings; first_end_in_year retained separately'}
    if (RELEASE / 'manifest.json').exists():
        previous = json.loads((RELEASE / 'manifest.json').read_text())
        if previous['status'] != 'failed' or previous.get('queries'):
            raise ValueError('only_connection_failure_can_resume_automatically')
    run = Run.__new__(Run); run.path = RELEASE
    run.manifest = {'run_id': RELEASE.name, 'purpose': 'monthly_local_source_ending_rates_with_matching_stock',
        'source': f'{DB}.{SCHEMA}', 'started_at': now(), 'status': 'running', 'queries': [], 'files': [],
        'source_row_sampling': False, 'person_ids_exported': False}
    run.flush(); save_json(RELEASE / 'config.json', config)
    try:
        with connect(os.environ.get('LIGHTCAST_SNOWFLAKE_CONNECTION', 'LIGHTCAST_READER'), 'economy_wide_city_flows_20261023', config) as conn:
            discover(conn, run); enforce_budget(conn, run, config, 'before_flows')
            for name, sql in sqls.items():
                explain = run.query(conn, name + '_explain', 'EXPLAIN USING JSON ' + sql)
                stats = json.loads(next(iter(explain[0].values()))).get('GlobalStats', {})
                print(json.dumps({'query': name, 'explain_global_stats': stats}), flush=True)
                if float(stats.get('bytesAssigned', 0)) > 500*1024**3:
                    raise ValueError('planned_scan_exceeds_500_GiB')
                extract(conn, run, name, sql, config)
                enforce_budget(conn, run, config, 'after_' + name)
            finish_evidence(conn, run)
            if run.manifest['source_consistency'] != 'no_change_detected_not_atomic':
                raise ValueError('source_changed_during_extract')
            enforce_budget(conn, run, config, 'after_flows')
        monitor = json.loads((RELEASE / 'monitor_after.json').read_text())[0]
        run.manifest.update(status='complete', finished_at=now(), producer_sha256=checksum(Path(__file__)),
            account_monitor_credit_delta=float(monitor['used_credits'])-run.manifest['initial_used_credits'],
            remaining_credits=float(monitor['remaining_credits']))
        run.flush(); print(json.dumps({k: run.manifest[k] for k in ('status','account_monitor_credit_delta','remaining_credits')}), flush=True)
    except BaseException as exc:
        run.manifest.update(status='failed', error_type=type(exc).__name__, error_code=getattr(exc,'errno',None), finished_at=now())
        run.flush(); print('Acquisition failed: ' + type(exc).__name__, flush=True); return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
