"""Download and SHA-256-verify public federal and research inputs for LMSS.

Inputs:
    Public HTTP endpoints (BLS, Census, O*NET, Anthropic Economic Index,
    Hatgis-Kessell, Manning-Aguirre).
Outputs:
    data/raw/ (or raw_data/ when --target raw_data is passed)
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]

PUBLIC_FILES: list[dict[str, object]] = [
    {
        "relpath": "aei/aei_1p_api_2026-06-26.csv",
        "url": "https://huggingface.co/datasets/Anthropic/EconomicIndex/resolve/main/release_2026_06_26/data/intermediate/aei_raw_1p_api_2026-06-26.csv",
        "sha256": "62197f003e001945ad130c2f26f5e07f3fda45ff41644df91444b04fd524a19f",
        "description": "Anthropic Economic Index 1P API task usage (2026-06-26 release)",
    },
    {
        "relpath": "aei/aei_claude_ai_2026-06-26.csv",
        "url": "https://huggingface.co/datasets/Anthropic/EconomicIndex/resolve/main/release_2026_06_26/data/intermediate/aei_raw_claude_ai_2026-06-26.csv",
        "sha256": "f974b358bce0e5a8417510c61da4342234cd0de9d9d0b62acf4c6dbcf8ec7b68",
        "description": "Anthropic Economic Index Claude.ai task usage (2026-06-26 release)",
    },
    {
        "relpath": "task_time/task_time_share_estimates.xlsx",
        "url": "https://raw.githubusercontent.com/Stephanehk/Estimating-Time-Spent-On-Work/main/task_time_share_estimates.xlsx",
        "sha256": "6e754906c5e7657a520645749221c1b7ac62b4d04deee23fda014aaebb8b6fc4",
        "description": "Hatgis-Kessell et al. (2026) O*NET task time-share estimates",
    },
    {
        "relpath": "onet/db_31_0_excel/Task Ratings.xlsx",
        "zip_url": "https://www.onetcenter.org/dl_files/database/db_31_0_excel.zip",
        "zip_member": "db_31_0_excel/Task Ratings.xlsx",
        "sha256": "6f67327fd5d9a24d1dc553d3b5bbb3278bc89896efac57aa90bbe713a65a3fab",
        "description": "O*NET 31.0 Task Ratings",
    },
    {
        "relpath": "onet/db_31_0_excel/Task Statements.xlsx",
        "zip_url": "https://www.onetcenter.org/dl_files/database/db_31_0_excel.zip",
        "zip_member": "db_31_0_excel/Task Statements.xlsx",
        "sha256": "afb7ba3bb00f0355d7d5f07e0a446ce880d72d15d4f3f2087973aa8c0dd102d4",
        "description": "O*NET 31.0 Task Statements",
    },
    {
        "relpath": "employment_projections/2025_35/occupation.xlsx",
        "url": "https://www.bls.gov/emp/ind-occ-matrix/occupation.xlsx",
        "sha256": "a7d060f0576f7d4f5b829b9a0bb4a6c11a12766d159ebb0e07aab5bd2e7583c5",
        "description": "BLS Employment Projections 2025-2035 occupational separations",
    },
    {
        "relpath": "manning_aguirre/adaptive_capacity_results.csv",
        "url": "https://raw.githubusercontent.com/sammanning/ai-adaptive-capacity/main/data/adaptive_capacity_results.csv",
        "sha256": "8e7c9a1937f3edaa6a1690703cd8d1763abb285580e15fd6408f06f119dda00e",
        "description": "Manning and Aguirre (2026) adaptive capacity replication table",
    },
    {
        "relpath": "geography/cb_2024_us_county_500k.zip",
        "url": "https://www2.census.gov/geo/tiger/GENZ2024/shp/cb_2024_us_county_500k.zip",
        "sha256": "da4051717caec55c75e3748c3608c2a3dbde8d1ff401bbaf4f952e3c3fb63ef1",
        "description": "Census 2024 1:500k county cartographic boundaries for Figure 1",
    },
]

MANUAL_OR_PREPARED_SPECS = {
    "laus/laus_county_monthly_2013_2026.csv": {
        "sha256": "48a94e2bab36bc5a1be0ef0459808de9a5d8d2679a2fc9fd1844421c189f66d3",
        "source": "https://download.bls.gov/pub/time.series/la/ (la.data.64.County filtered to 2013-2026, measures 04 and 06)",
        "columns": ["series_id", "year", "period", "value", "footnote_codes", "area_code", "measure_code", "seasonal"],
    },
    "jolts/jolts_monthly_2013_onward.csv": {
        "sha256": "215ab81944df61eefddeb206f4cda7df9f79b5a80e3abd7465b67f6bb38bd1d5",
        "source": "https://download.bls.gov/pub/time.series/jt/ (jt.data.1.AllItems joined to jt.series, 2013 onward)",
        "columns": [
            "series_id", "year", "period", "value", "footnote_codes", "seasonal",
            "industry_code", "state_code", "dataelement_code", "ratelevel_code",
        ],
    },
    "cps_monthly/cps_monthly_extract.csv": {
        "sha256": "user_ipums_extract",
        "source": "https://cps.ipums.org (free registration required; IPUMS ToS prohibits redistribution)",
        "samples": "All 24 monthly basic CPS samples from Jan 2024 through Dec 2025 (~0.7 GB CSV)",
        "variables": ["YEAR", "MONTH", "CPSIDP", "EMPSTAT", "OCC", "WTFINL", "LNKFW1MWT", "AGE"],
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_bytes(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "LMSS-JPAM-Replication/3.0"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        return resp.read()


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and verify public inputs for LMSS.")
    parser.add_argument(
        "--target",
        choices=["data/raw", "raw_data"],
        default="data/raw",
        help="Destination root relative to repository root (default: data/raw).",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Verify existing files and print status without downloading.",
    )
    args = parser.parse_args()

    raw_root = ROOT / args.target
    raw_root.mkdir(parents=True, exist_ok=True)
    zip_cache: dict[str, bytes] = {}
    results: list[dict[str, object]] = []

    for spec in PUBLIC_FILES:
        rel = str(spec["relpath"])
        dest = raw_root / rel
        expected = str(spec["sha256"])
        status = "missing"

        if not dest.exists() and not args.check_only:
            dest.parent.mkdir(parents=True, exist_ok=True)
            try:
                if "zip_url" in spec:
                    zurl = str(spec["zip_url"])
                    if zurl not in zip_cache:
                        print(f"Downloading zip: {zurl}")
                        zip_cache[zurl] = download_bytes(zurl)
                    with zipfile.ZipFile(io.BytesIO(zip_cache[zurl])) as zf:
                        dest.write_bytes(zf.read(str(spec["zip_member"])))
                else:
                    print(f"Downloading: {spec['url']}")
                    dest.write_bytes(download_bytes(str(spec["url"])))
            except Exception as exc:
                status = f"download_error:{type(exc).__name__}"

        if dest.exists():
            actual = sha256_file(dest)
            status = "verified" if actual == expected else f"checksum_mismatch:{actual[:12]}"
        results.append({"relpath": rel, "status": status, "description": spec["description"]})

    print("\nPublic direct-download file status:")
    for row in results:
        print(f"  [{row['status']:18s}] {row['relpath']} -- {row['description']}")

    print("\nPrepared BLS and IPUMS-CPS files (not redistributed in archive):")
    for rel, meta in MANUAL_OR_PREPARED_SPECS.items():
        dest = raw_root / rel
        present = dest.exists()
        if present and meta["sha256"] != "user_ipums_extract":
            actual = sha256_file(dest)
            st = "verified" if actual == meta["sha256"] else f"present_diff_hash:{actual[:12]}"
        elif present:
            st = "present_user_extract"
        else:
            st = "missing_manual_step"
        print(f"  [{st:22s}] {rel}")
        print(f"      Source: {meta['source']}")
        if "samples" in meta:
            print(f"      IPUMS samples:   {meta['samples']}")
            print(f"      IPUMS variables: {', '.join(meta['variables'])}")

    print("\nNote: To run end-to-end verification without proprietary Lightcast data or")
    print("      large raw downloads, run:")
    print("        python scripts/generate_lightcast_stubs.py --with-public-stubs")
    print("        python run_all.py --mode public-smoke")

    summary = {"target": str(raw_root), "public_files": results}
    if not args.check_only:
        (raw_root / "public_data_check.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
