"""
lightcast_geo.py

Shared geographic normalization and city-to-CZ lookup loader for Lightcast
job-ending and profile tables.

All callers share one ASCII-folded punctuation-normalized city key and one
canonical official-Census crosswalk so punctuation variants (such as
"St. Louis", "St. Paul", "Winston-Salem"), consolidated city-counties, minor
civil divisions, population-dominant multi-CZ places, and single-CZ
jurisdictions resolve identically across validation and robustness scripts.

Inputs:
    outputs/foundation/crosswalks/lightcast_city_to_cz_crosswalk.csv
    outputs/foundation/crosswalks/county_geo_crosswalk.csv
"""

from __future__ import annotations

from pathlib import Path
import re
import unicodedata

import pandas as pd

from src import PROJECT_ROOT

def _first_existing_geo(candidates: list[Path]) -> Path:
    for p in candidates:
        if p.exists():
            return p
    return candidates[-1]


CITY_TO_CZ_CROSSWALK_PATH = _first_existing_geo(
    [
        PROJECT_ROOT / "data" / "crosswalks" / "census_city_to_cz_crosswalk.csv",
        PROJECT_ROOT / "data" / "crosswalks" / "lightcast_city_to_cz_crosswalk.csv",
        PROJECT_ROOT / "outputs" / "foundation" / "crosswalks" / "lightcast_city_to_cz_crosswalk.csv",
    ]
)
COUNTY_GEO_CROSSWALK_PATH = _first_existing_geo(
    [
        PROJECT_ROOT / "data" / "crosswalks" / "county_geo_crosswalk.csv",
        PROJECT_ROOT / "outputs" / "foundation" / "crosswalks" / "county_geo_crosswalk.csv",
    ]
)

STATE_NAME_TO_ABBR: dict[str, str] = {
    "alabama": "AL", "alaska": "AK", "arizona": "AZ", "arkansas": "AR",
    "california": "CA", "colorado": "CO", "connecticut": "CT", "delaware": "DE",
    "district of columbia": "DC", "florida": "FL", "georgia": "GA", "hawaii": "HI",
    "idaho": "ID", "illinois": "IL", "indiana": "IN", "iowa": "IA",
    "kansas": "KS", "kentucky": "KY", "louisiana": "LA", "maine": "ME",
    "maryland": "MD", "massachusetts": "MA", "michigan": "MI", "minnesota": "MN",
    "mississippi": "MS", "missouri": "MO", "montana": "MT", "nebraska": "NE",
    "nevada": "NV", "new hampshire": "NH", "new jersey": "NJ", "new mexico": "NM",
    "new york": "NY", "north carolina": "NC", "north dakota": "ND", "ohio": "OH",
    "oklahoma": "OK", "oregon": "OR", "pennsylvania": "PA", "rhode island": "RI",
    "south carolina": "SC", "south dakota": "SD", "tennessee": "TN", "texas": "TX",
    "utah": "UT", "vermont": "VT", "virginia": "VA", "washington": "WA",
    "west virginia": "WV", "wisconsin": "WI", "wyoming": "WY",
}

FIPS_TO_ABBR: dict[int, str] = {
    1: "AL", 2: "AK", 4: "AZ", 5: "AR", 6: "CA", 8: "CO", 9: "CT", 10: "DE",
    11: "DC", 12: "FL", 13: "GA", 15: "HI", 16: "ID", 17: "IL", 18: "IN", 19: "IA",
    20: "KS", 21: "KY", 22: "LA", 23: "ME", 24: "MD", 25: "MA", 26: "MI", 27: "MN",
    28: "MS", 29: "MO", 30: "MT", 31: "NE", 32: "NV", 33: "NH", 34: "NJ", 35: "NM",
    36: "NY", 37: "NC", 38: "ND", 39: "OH", 40: "OK", 41: "OR", 42: "PA", 44: "RI",
    45: "SC", 46: "SD", 47: "TN", 48: "TX", 49: "UT", 50: "VT", 51: "VA", 53: "WA",
    54: "WV", 55: "WI", 56: "WY",
}

VALID_US_STATE_ABBRS: frozenset[str] = frozenset(FIPS_TO_ABBR.values())

_STATE_TOKEN_TO_ABBR: dict[str, str] = {
    **STATE_NAME_TO_ABBR,
    **{abbr.lower(): abbr for abbr in VALID_US_STATE_ABBRS},
}


def normalize_name(value: object) -> str:
    """Fold Unicode to ASCII, lowercase, replace punctuation with spaces, and collapse."""
    if value is None or pd.isna(value):
        return ""
    folded = unicodedata.normalize("NFKD", str(value)).encode("ascii", "ignore").decode("ascii").lower()
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", folded)).strip()


def normalize_series(values: pd.Series) -> pd.Series:
    """Normalize a pandas Series of place or city strings via unique-value memoization."""
    uniques = values.dropna().unique()
    mapping = {u: normalize_name(u) for u in uniques}
    return values.map(mapping).fillna("")


def normalize_state_series(values: pd.Series) -> pd.Series:
    """Map full US state names or 2-letter abbreviations to uppercase USPS codes."""
    uniques = values.dropna().unique()
    mapping = {u: _STATE_TOKEN_TO_ABBR.get(str(u).lower().strip(), "") for u in uniques}
    return values.map(mapping).fillna("")


def load_single_cz_states(
    county_crosswalk_path: Path = COUNTY_GEO_CROSSWALK_PATH,
) -> dict[str, str]:
    """Return {state_abbr: cz_id} for US jurisdictions mapped to exactly one CZ."""
    cg = pd.read_csv(county_crosswalk_path, dtype={"county_fips": str, "cz_id": str})
    cg_us = cg[cg["state_abbr"].isin(VALID_US_STATE_ABBRS)]
    counts = cg_us.groupby("state_abbr")["cz_id"].nunique()
    single = counts[counts == 1].index
    return {
        str(st): str(cg_us.loc[cg_us["state_abbr"] == st, "cz_id"].iloc[0])
        for st in sorted(single)
    }


def load_city_to_cz_lookup(
    crosswalk_path: Path = CITY_TO_CZ_CROSSWALK_PATH,
) -> dict[str, str]:
    """Load resolved {STATE|city_key: cz_id} pairs from the canonical Census crosswalk."""
    lu = pd.read_csv(crosswalk_path, dtype=str, keep_default_na=False)
    resolved = lu[lu["cz_id"] != ""].copy()
    keys = resolved["state"].str.upper().str.strip() + "|" + resolved["city_key"].str.strip()
    return dict(zip(keys, resolved["cz_id"].str.strip()))


def map_state_city_to_cz(
    state_raw: pd.Series,
    city_raw: pd.Series,
    city_to_cz: dict[str, str] | None = None,
    single_cz_states: dict[str, str] | None = None,
) -> pd.Series:
    """Map raw Lightcast (state, city) columns to canonical CZ IDs using shared normalization."""
    if city_to_cz is None:
        city_to_cz = load_city_to_cz_lookup()
    if single_cz_states is None:
        single_cz_states = load_single_cz_states()

    st_abbr = normalize_state_series(state_raw)
    city_key = normalize_series(city_raw)
    full_key = st_abbr + "|" + city_key
    cz = full_key.map(city_to_cz)

    if single_cz_states:
        fallback = st_abbr.map(single_cz_states)
        cz = cz.where(cz.notna(), fallback)
    return cz
