"""Fit national Lightcast economic transition candidates from saved aggregates.

National estimation reuses valid history-derived pair events without recency or
state adjustment. Historical landing and skill stages remain explicit options.

Inputs:
    config/thesis/lightcast_routes.json
    raw_data/lightcast/releases/cohort_20261002_v1/transition_monthly.parquet
    raw_data/oews/2024/all_data_M_2024.xlsx
    raw_data/employment_projections/2024_34/occupation.xlsx
    outputs/foundation/crosswalks/occupation_bridge.csv

Outputs:
    outputs/stress_test/cohort/cohort_2025_v3_annual/routes/national_route.npz
    outputs/stress_test/cohort/cohort_2025_v3_annual/routes/route_parameters.json
    outputs/stress_test/cohort/cohort_2025_v3_annual/routes/route_model_comparison.csv
    outputs/stress_test/cohort/cohort_2025_v3_annual/routes/economic_coefficients.csv
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common import cohort_routes, licensed_landings, licensed_skill_imputation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/thesis/lightcast_routes.json")
    parser.add_argument("--output-dir", required=True,
                        help="New estimator output directory; existing files are never overwritten.")
    parser.add_argument("--stage", choices=["national", "landings", "skill-imputation"], default="national")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    config = json.loads(config_path.read_text())
    output = Path(args.output_dir)
    if not output.is_absolute():
        output = ROOT / output
    if output.exists() and any(output.iterdir()):
        raise SystemExit("Use a new empty output directory to preserve saved route fits.")
    if args.dry_run:
        route_settings = config.get("cohort_routes", config.get("licensed", {}))
        print(json.dumps({"stage": args.stage, "output_dir": str(output),
                          "release_dir": route_settings["release_dir"],
                          "source_queries": 0}, indent=2))
        return
    if args.stage in ('national', 'landings'):
        licensed_landings.validate_landing_windows(config)
    producer = {"national": cohort_routes, "landings": licensed_landings,
                "skill-imputation": licensed_skill_imputation}[args.stage]
    producer.run(config, output)


if __name__ == "__main__":
    main()
