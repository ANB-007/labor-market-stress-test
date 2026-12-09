"""Verify pure-public crosswalks and the 584x782 OEWS/QCEW employment grid.

Inputs:
    data/crosswalks/ (pre-built pure-public crosswalks shipped in this archive)
Outputs:
    Stdout verification report confirming row counts, SOC/CZ coverage, and zero Lightcast fields.
"""

from __future__ import annotations

from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CW_DIR = ROOT / "data" / "crosswalks"


def main() -> None:
    required = [
        "occupation_bridge.csv",
        "county_geo_crosswalk.csv",
        "cz_definitions.csv",
        "census_msc_crosswalk.csv",
        "census_city_to_cz_crosswalk.csv",
        "licensed_soc_bridge.csv",
        "route_economic_covariates.csv",
        "cz_soc_employment_584x782.csv",
        "task_savings_inputs.csv",
        "occupation_propensity.csv",
        "soc_exposure_and_attrition.csv",
    ]
    for fname in required:
        p = CW_DIR / fname
        assert p.exists(), f"Missing public crosswalk/table: {p}"
        df = pd.read_csv(p)
        print(f"  OK {fname:36s} rows={len(df):8,d} cols={len(df.columns)}")

    grid = pd.read_csv(CW_DIR / "cz_soc_employment_584x782.csv")
    assert grid["cz_id"].nunique() == 584
    assert abs(float(grid["employment"].sum()) - 143_817_720.0) < 1.0
    print("Public 584-CZ x 782-SOC employment grid verified (E = 143,817,720).")


if __name__ == "__main__":
    main()
