"""Clean smoke tests for LMSS public helpers and synthetic public-smoke mode."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def test_paths_and_public_crosswalks() -> None:
    from src.lmss.paths import resolve_crosswalk

    lbr = pd.read_csv(resolve_crosswalk("licensed_soc_bridge.csv"))
    assert lbr["soc_code"].nunique() == 782

    cz_emp = pd.read_csv(resolve_crosswalk("cz_soc_employment_584x782.csv"))
    assert cz_emp["cz_id"].nunique() == 584
    assert abs(float(cz_emp["employment"].sum()) - 143_817_720.0) < 1.0

    cw = pd.read_csv(resolve_crosswalk("lightcast_city_to_cz_crosswalk.csv"))
    assert len(cw) > 90_000


def test_weighting_helpers() -> None:
    from src.common.weighting import percentile_rank, weighted_quantile

    x = np.array([1.0, 2.0, 3.0, 4.0])
    w = np.array([1.0, 1.0, 1.0, 1.0])
    med = weighted_quantile(x, w, 0.5)
    assert 2.0 <= med <= 3.0
    pr = percentile_rank(x, w)
    assert np.all(np.diff(pr) > 0)


def test_public_smoke_pipeline_if_stubs_present() -> None:
    stub_dir = ROOT / "data" / "lightcast" / "stubs"
    if not (stub_dir / "transition_monthly.parquet").exists():
        return
    env = os.environ.copy()
    env["LMSS_MODE"] = "public-smoke"
    cmd = [sys.executable, str(ROOT / "src" / "lmss" / "run_all.py"), "--mode", "public-smoke"]
    proc = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"public-smoke failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
