"""Inspect the Lightcast share and measure a bounded local Parquet pilot.

Inputs:
    ~/.snowflake/connections.toml
    config/lightcast_pilot.json
Outputs:
    raw_data/lightcast/pilots/<run_id>/
"""

from __future__ import annotations

import argparse
import contextlib
from datetime import date, datetime, timezone
from decimal import Decimal
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
DB = os.environ.get("LIGHTCAST_SNOWFLAKE_DATABASE", "LIGHTCAST")
SCHEMA = os.environ.get("LIGHTCAST_SNOWFLAKE_SCHEMA", "YOUR_SCHEMA")
WAREHOUSE = os.environ.get("LIGHTCAST_SNOWFLAKE_WAREHOUSE", "YOUR_WAREHOUSE")
MONITOR = os.environ.get("LIGHTCAST_SNOWFLAKE_MONITOR", "YOUR_MONITOR")
CONNECTION = os.environ.get("LIGHTCAST_SNOWFLAKE_CONNECTION", "LIGHTCAST_READER")
SOURCE = f'"{DB}"."{SCHEMA}"'
TABLES = (
    "US_PROFILES", "US_PROFILES_JOBS", "US_PROFILES_EDUCATIONS", "US_POSTINGS",
    "US_PROFILES_SKILLS", "US_POSTINGS_SKILLS", "US_PROFILES_META", "US_POSTINGS_META",
)


def now():
    return datetime.now(timezone.utc).isoformat()


def json_value(value):
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, Decimal):
        return str(value)
    raise TypeError(type(value).__name__)


def save_json(path, data):
    partial = path.with_suffix(path.suffix + ".part")
    partial.write_text(json.dumps(data, indent=2, default=json_value, ensure_ascii=True) + "\n")
    partial.replace(path)


def identifier(name):
    if not re.fullmatch(r"[A-Z][A-Z0-9_]*", name):
        raise ValueError("invalid_identifier")
    return '"' + name + '"'


def checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class Run:
    def __init__(self, path, mode):
        self.path = path
        path.mkdir(parents=True, exist_ok=False)
        self.manifest = {
            "run_id": path.name, "purpose": mode, "status": "started",
            "started_at": now(), "source": f"{DB}.{SCHEMA}",
            "research_snapshot": False, "queries": [], "files": [],
        }
        self.flush()

    def flush(self):
        save_json(self.path / "manifest.json", self.manifest)

    def query(self, conn, label, sql, optional=False):
        entry = {"label": label, "sql": sql, "started_at": now()}
        start = time.monotonic()
        try:
            with conn.cursor() as cur:
                cur.execute(sql)
                entry["query_id"] = cur.sfqid
                names = [col.name.lower() for col in cur.description]
                rows = [dict(zip(names, row)) for row in cur.fetchall()]
            entry.update(status="complete", rows=len(rows))
            save_json(self.path / (label + ".json"), rows)
            return rows
        except Exception as exc:
            entry.update(status="unavailable" if optional else "failed",
                         error_type=type(exc).__name__,
                         error_code=getattr(exc, "errno", None),
                         sqlstate=getattr(exc, "sqlstate", None))
            if not optional:
                raise
            return None
        finally:
            entry.update(finished_at=now(), elapsed_seconds=time.monotonic() - start)
            self.manifest["queries"].append(entry)
            self.flush()


def discover(conn, run):
    queries = (
        ("session", "SELECT CURRENT_ACCOUNT() AS ACCOUNT, CURRENT_ROLE() AS ROLE, "
         "CURRENT_WAREHOUSE() AS WAREHOUSE, CURRENT_TIMESTAMP() AS OBSERVED_AT", False),
        ("database", "SHOW DATABASES LIKE 'LIGHTCAST'", False),
        ("tables_before", f"SHOW TABLES IN SCHEMA {SOURCE}", False),
        ("columns", f"SHOW COLUMNS IN SCHEMA {SOURCE}", False),
        ("warehouse", "f"SHOW WAREHOUSES LIKE '{WAREHOUSE}'"", False),
        ("monitor_before", "f"SHOW RESOURCE MONITORS LIKE '{MONITOR}'"", True),
    )
    for label, sql, optional in queries:
        run.query(conn, label, sql, optional)
        print("Recorded " + label, flush=True)
    for table in TABLES[-2:]:
        rows = run.query(conn, table.lower() + "_before",
                         f"SELECT * FROM {SOURCE}.{identifier(table)} LIMIT 1001")
        if len(rows) == 1001:
            raise ValueError("metadata_table_exceeds_expected_size")


def table_markers(rows):
    fields = ("name", "created_on", "rows", "bytes", "kind")
    markers = sorted(({key: row.get(key) for key in fields} for row in rows),
                     key=lambda row: row["name"])
    return json.loads(json.dumps(markers, default=json_value))


def metadata_markers(rows):
    return sorted(rows, key=lambda row: row["key"])


def finish_evidence(conn, run):
    comparisons = []
    after = run.query(conn, "tables_after", f"SHOW TABLES IN SCHEMA {SOURCE}")
    before = json.loads((run.path / "tables_before.json").read_text())
    comparisons.append(table_markers(before) == table_markers(after))
    for table in TABLES[-2:]:
        label = table.lower()
        after = run.query(conn, label + "_after",
                          f"SELECT * FROM {SOURCE}.{identifier(table)} LIMIT 1001")
        before = json.loads((run.path / (label + "_before.json")).read_text())
        comparisons.append(metadata_markers(before) == metadata_markers(after))
    run.query(conn, "monitor_after",
              "f"SHOW RESOURCE MONITORS LIKE '{MONITOR}'"", optional=True)
    run.manifest["source_consistency"] = (
        "no_change_detected_not_atomic" if all(comparisons) else "source_change_detected"
    )
    run.query(conn, "query_history", "SELECT QUERY_ID, QUERY_TYPE, START_TIME, END_TIME, "
              "QUERY_TAG, EXECUTION_STATUS, TOTAL_ELAPSED_TIME, BYTES_SCANNED, "
              "ROWS_PRODUCED, CREDITS_USED_CLOUD_SERVICES, "
              "QUERY_ACCELERATION_BYTES_SCANNED FROM TABLE("
              "LIGHTCAST.INFORMATION_SCHEMA.QUERY_HISTORY("
              "END_TIME_RANGE_START => DATEADD('hour', -2, CURRENT_TIMESTAMP()), "
              "RESULT_LIMIT => 10000, INCLUDE_CLIENT_GENERATED_STATEMENT => TRUE)) "
              "WHERE QUERY_TAG LIKE 'lightcast_%'", optional=True)


def select_expression(columns, schema):
    known = {row["column_name"]: json.loads(row["data_type"])["type"] for row in schema}
    if not columns or len(set(columns)) != len(columns) or "ID" not in columns:
        raise ValueError("invalid_column_selection")
    expressions = []
    for name in columns:
        quoted = identifier(name)
        if name not in known:
            raise ValueError("selected_column_not_in_source_schema:" + name)
        if known[name] in {"ARRAY", "OBJECT", "VARIANT"}:
            expressions.append("TO_JSON(" + quoted + ") AS " + quoted)
        else:
            expressions.append(quoted)
    return ", ".join(expressions)


def validate_config(config):
    if not 1 <= config["rows_per_query"] <= 100000:
        raise ValueError("pilot_row_cap_out_of_range")
    if not 1 <= len(config["seeds"]) <= 2:
        raise ValueError("pilot_requires_one_or_two_seeds")
    if any(type(seed) is not int or not 0 <= seed <= 2147483647 for seed in config["seeds"]):
        raise ValueError("invalid_seed")
    if not 0 < config["block_sample_percent"] <= 1:
        raise ValueError("pilot_sample_percent_out_of_range")
    if set(config["tables"]) != set(TABLES[:4]):
        raise ValueError("pilot_requires_four_core_tables")


def write_sample(conn, run, table, columns, schema, config, seed):
    import pyarrow as pa
    import pyarrow.parquet as pq

    expr = select_expression(columns, schema)
    sql = (f"SELECT {expr} FROM {SOURCE}.{identifier(table)} "
           f"SAMPLE SYSTEM ({config['block_sample_percent']}) SEED ({seed}) "
           f"LIMIT {config['rows_per_query']}")
    label = table.lower() + "_" + str(seed)
    entry = {"label": label, "sql": sql, "started_at": now(), "seed": seed}
    folder = run.path / table.lower()
    folder.mkdir(exist_ok=True)
    partial = folder / (str(seed) + ".parquet.part")
    final = folder / (str(seed) + ".parquet")
    rows = 0
    original_batches = []
    writer = None
    started = time.monotonic()
    nested = {r["column_name"] for r in schema
              if json.loads(r["data_type"])["type"] in {"ARRAY", "OBJECT", "VARIANT"}}
    try:
        with conn.cursor() as cur:
            cur.execute(sql)
            entry["query_id"] = cur.sfqid
            for batch in cur.fetch_arrow_batches():
                if batch is None or batch.num_rows == 0:
                    continue
                rows += batch.num_rows
                if rows > config["rows_per_query"]:
                    raise ValueError("pilot_returned_more_than_row_cap")
                if writer is None:
                    writer = pq.ParquetWriter(partial, batch.schema, compression="zstd")
                writer.write_table(batch)
                original_batches.append(batch)
        if writer:
            writer.close()
            writer = None
        if rows == 0:
            entry.update(status="empty_sample", rows=0)
            return
        restored = pq.read_table(partial)
        if restored.num_rows != rows or restored.column_names != columns:
            raise ValueError("parquet_roundtrip_shape_mismatch")
        if not restored.equals(pa.concat_tables(original_batches)):
            raise ValueError("parquet_roundtrip_value_mismatch")
        if not pa.types.is_string(restored.schema.field("ID").type):
            raise ValueError("id_not_preserved_as_string")
        for name in nested.intersection(columns):
            for value in restored[name].to_pylist():
                if value is not None:
                    json.loads(value)
        ids = restored["ID"].to_pylist()
        entry.update(status="complete", rows=rows, bytes=partial.stat().st_size,
                     distinct_ids=len(set(ids)), null_ids=sum(v is None for v in ids),
                     nested_encoding="json_string_with_sql_null_preserved",
                     columns=columns, arrow_schema=str(restored.schema))
        partial.rename(final)
        run.manifest["files"].append({"path": str(final.relative_to(run.path)),
                                      "rows": rows, "bytes": final.stat().st_size,
                                      "sha256": checksum(final)})
        print(f"{table}: {rows:,} rows, {final.stat().st_size / 2**20:.2f} MiB", flush=True)
    except Exception as exc:
        entry.update(status="failed", rows=rows, error_type=type(exc).__name__,
                     error_code=getattr(exc, "errno", None))
        raise
    finally:
        if writer:
            writer.close()
        entry.update(finished_at=now(), elapsed_seconds=time.monotonic() - started)
        run.manifest["queries"].append(entry)
        run.flush()


def pilot(conn, run, config, tables):
    validate_config(config)
    if shutil.disk_usage(run.path).free < 10 * 2**30:
        raise ValueError("pilot_requires_10_gib_free")
    save_json(run.path / "config.json", config)
    schema = json.loads((run.path / "columns.json").read_text())
    initial = json.loads((run.path / "monitor_before.json").read_text())
    if len(initial) != 1 or float(initial[0]["remaining_credits"]) < 10:
        raise ValueError("pilot_allowance_not_verified")
    used = float(initial[0]["used_credits"])
    budget = min(10, float(initial[0]["remaining_credits"]) * 0.05)
    run.manifest.update(monitored_pilot_budget=budget,
                        selected_tables=tables,
                        budget_note="lagged_monitor_excludes_query_acceleration_not_a_hard_cap")
    for table, columns in config["tables"].items():
        if table not in tables:
            continue
        current = run.query(conn, "monitor_" + table.lower(),
                            "f"SHOW RESOURCE MONITORS LIKE '{MONITOR}'"")
        if len(current) != 1 or float(current[0]["used_credits"]) - used >= budget:
            raise ValueError("pilot_monitor_budget_reached")
        for seed in config["seeds"]:
            write_sample(conn, run, table, columns,
                         [r for r in schema if r["table_name"] == table], config, seed)


def bounded_checks(conn, run, pilot_path):
    import pyarrow.parquet as pq

    candidates = [("posting_date_coverage",
                   f'SELECT MIN("POSTED") AS MIN_POSTED, MAX("POSTED") AS MAX_POSTED '
                   f'FROM {SOURCE}."US_POSTINGS"', 0)]
    profile_file = next((pilot_path / "us_profiles").glob("*.parquet"))
    ids = pq.read_table(profile_file, columns=["ID"])["ID"].to_pylist()[:10]
    quoted = ", ".join("'" + value.replace("'", "''") + "'" for value in ids)
    fields = '"ID", "START_DATE", "END_DATE", "IS_CURRENT", "TITLE_RAW", "COMPANY", "SOC_2021_5"'
    candidates.append(("complete_career_link_check",
                       f'SELECT {fields} FROM {SOURCE}."US_PROFILES_JOBS" '
                       f'WHERE "ID" IN ({quoted}) LIMIT 10001', 2 * 2**30))
    run.manifest["linked_pilot_run"] = pilot_path.name
    run.manifest["bounded_checks"] = []
    for label, sql, max_scan in candidates:
        explained = run.query(conn, label + "_explain", "EXPLAIN USING JSON " + sql, optional=True)
        estimate = None
        if explained:
            plan = next(iter(explained[0].values()))
            if isinstance(plan, str):
                plan = json.loads(plan)
            estimate = plan.get("GlobalStats", {}).get("bytesAssigned")
        check = {"label": label, "estimated_bytes_assigned": estimate,
                 "maximum_estimated_bytes": max_scan}
        if estimate is None or estimate > max_scan:
            check["status"] = "deferred_scan_budget"
        else:
            data = run.query(conn, label, sql)
            check.update(status="complete", rows=len(data))
            if label == "complete_career_link_check":
                check.update(requested_profiles=len(ids), matched_profiles=len({r["id"] for r in data}),
                             status="capped_incomplete" if len(data) == 10001 else "complete")
        run.manifest["bounded_checks"].append(check)
        run.flush()


def connect(name, tag):
    import snowflake.connector

    print("Connecting; complete Snowflake sign-in in the browser if it opens.", flush=True)
    # The connector may print an OAuth URL; keep it out of logs/manifests.
    with contextlib.redirect_stdout(io.StringIO()):
        return snowflake.connector.connect(
            connection_name=name, warehouse=WAREHOUSE, database=DB,
            schema=SCHEMA, login_timeout=180, network_timeout=60,
            socket_timeout=60, client_prefetch_threads=1, client_session_keep_alive=False,
            session_parameters={"QUERY_TAG": tag, "STATEMENT_TIMEOUT_IN_SECONDS": 60,
                                "STATEMENT_QUEUED_TIMEOUT_IN_SECONDS": 15},
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["discover", "pilot", "check"])
    parser.add_argument("--config", type=Path, default=ROOT / "config/lightcast_pilot.json")
    parser.add_argument("--tables", nargs="+", choices=TABLES[:4], default=list(TABLES[:4]))
    parser.add_argument("--sample-percent", type=float)
    parser.add_argument("--pilot-run", type=Path)
    parser.add_argument("--connection", default=CONNECTION)
    parser.add_argument("--run-id", default=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.run_id):
        parser.error("run-id must contain only letters, digits, underscores and hyphens")
    if args.mode == "check" and (args.pilot_run is None or not args.pilot_run.is_dir()):
        parser.error("check requires --pilot-run pointing to a completed pilot directory")
    config = None
    if args.mode == "pilot":
        config = json.loads(args.config.read_text())
        if args.sample_percent is not None:
            config["block_sample_percent"] = args.sample_percent
        validate_config(config)
    run = Run(ROOT / "raw_data/lightcast/pilots" / args.run_id, args.mode)
    try:
        with connect(args.connection, "lightcast_" + args.mode + "_" + args.run_id) as conn:
            discover(conn, run)
            if args.mode == "pilot":
                pilot(conn, run, config, args.tables)
                finish_evidence(conn, run)
            elif args.mode == "check":
                bounded_checks(conn, run, args.pilot_run)
                finish_evidence(conn, run)
        run.manifest.update(status="complete", finished_at=now())
        print("Complete: " + str(run.path), flush=True)
        return 0
    except (Exception, KeyboardInterrupt) as exc:
        run.manifest.update(status="failed", finished_at=now(),
                            error_type=type(exc).__name__,
                            error_code=getattr(exc, "errno", None))
        print("Stopped: " + type(exc).__name__ + "; see " + str(run.path / "manifest.json"),
              file=sys.stderr, flush=True)
        return 1
    finally:
        run.flush()


if __name__ == "__main__":
    raise SystemExit(main())
