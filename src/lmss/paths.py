"""Canonical path resolution for revised LMSS scripts across private and public layouts.

Supports both the full private research repository layout (raw_data/, outputs/foundation/,
outputs/stress_test/) and the standalone public JPAM replication package layout
(data/raw/, data/crosswalks/, data/lightcast/).
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT_ROOT = ROOT / "outputs" / "lmss"


def is_public_smoke_mode() -> bool:
    """Return True when running in synthetic public-smoke verification mode."""
    return os.environ.get("LMSS_MODE", "full").strip().lower() == "public-smoke"


def _first_existing(candidates: list[Path], label: str) -> Path:
    for p in candidates:
        if p.exists():
            return p
    joined = "\n  ".join(str(p) for p in candidates)
    raise FileNotFoundError(f"Missing required input ({label}). Checked:\n  {joined}")


def resolve_crosswalk(filename: str) -> Path:
    """Resolve a public crosswalk or derived public table."""
    candidates = [
        ROOT / "data" / "crosswalks" / filename,
        ROOT / "outputs" / "foundation" / "crosswalks" / filename,
        ROOT / "outputs" / "foundation" / "external_inputs" / filename,
        ROOT / "outputs" / "stress_test" / "cohort" / "cohort_2025_v4_collision" / "routes" / filename,
        ROOT / "outputs" / "stress_test" / "displacement" / filename,
        ROOT / "outputs" / "stress_test" / "cohort" / "bootstrap_savings_verified_20261004" / "savings" / filename,
    ]
    if filename == "lightcast_city_to_cz_crosswalk.csv":
        candidates.insert(0, ROOT / "data" / "crosswalks" / "census_city_to_cz_crosswalk.csv")
    return _first_existing(candidates, f"crosswalk/{filename}")


def resolve_raw(relpath: str) -> Path:
    """Resolve a public raw federal/research input file."""
    return _first_existing(
        [
            ROOT / "data" / "raw" / relpath,
            ROOT / "raw_data" / relpath,
        ],
        f"raw/{relpath}",
    )


def resolve_lightcast_parquet(relpath: str, flat_name: str | None = None) -> Path:
    """Resolve a licensed Lightcast parquet extract (or synthetic smoke stub)."""
    fname = flat_name or Path(relpath).name
    candidates: list[Path] = []
    if is_public_smoke_mode():
        candidates.extend(
            [
                ROOT / "data" / "lightcast" / "stubs" / fname,
                ROOT / "data" / "lightcast" / fname,
                ROOT / "data" / "lightcast" / "releases" / relpath,
            ]
        )
    else:
        candidates.extend(
            [
                ROOT / "data" / "lightcast" / fname,
                ROOT / "data" / "lightcast" / "releases" / relpath,
                ROOT / "raw_data" / "lightcast" / "releases" / relpath,
            ]
        )
    return _first_existing(candidates, f"lightcast/{relpath}")


def resolve_route_file(filename: str) -> Path:
    """Resolve an upstream Lightcast-fitted route NPZ or coefficient CSV."""
    candidates: list[Path] = []
    if is_public_smoke_mode():
        candidates.extend(
            [
                ROOT / "data" / "lightcast" / "stubs" / "routes" / filename,
                ROOT / "data" / "lightcast" / "routes" / filename,
            ]
        )
    else:
        candidates.extend(
            [
                ROOT / "data" / "lightcast" / "routes" / filename,
                ROOT / "outputs" / "stress_test" / "cohort" / "cohort_2025_v4_collision" / "routes" / filename,
                ROOT / "outputs" / "stress_test" / "cohort" / "reviews" / "temporal_recovery_20261003" / "gap_routes" / filename,
            ]
        )
    return _first_existing(candidates, f"route/{filename}")
