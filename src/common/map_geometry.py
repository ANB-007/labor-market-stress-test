"""
map_geometry.py

County geometry for the stress-test map figures: the plotted US frame, with Alaska,
Hawaii and (optionally) Puerto Rico rescaled into insets inside the CONUS frame, plus
the county -> commuting-zone key the choropleths join on. Kept out of figure_style so
the style module stays free of data and file access - style is imported by every figure
script, this is imported only by the ones that draw maps - the stress-test map
figures and the vulnerability-index map figures, which previously carried two
copies of this code between them.

Projections: CONUS EPSG:5070, Alaska EPSG:3338, Hawaii EPSG:32604, Puerto Rico
EPSG:32161; each inset is fitted then re-stamped with the CONUS CRS so the whole frame
plots as one layer.

Inputs:
    raw_data/geography/cb_2024_us_county_500k.zip
    raw_data/geography/list1_2023.xlsx
    outputs/foundation/crosswalks/county_geo_crosswalk.csv

Outputs:
    (none - imported by the map figure scripts in both pipelines and by the atlas)
"""

from __future__ import annotations

import geopandas as gpd
import pandas as pd
import shapely.affinity as affinity
import shapely.geometry as geometry

from src import PROJECT_ROOT

CONTIGUOUS_STATE_FIPS = {
    "01", "04", "05", "06", "08", "09", "10", "11", "12", "13", "16", "17", "18",
    "19", "20", "21", "22", "23", "24", "25", "26", "27", "28", "29", "30", "31",
    "32", "33", "34", "35", "36", "37", "38", "39", "40", "41", "42", "44", "45",
    "46", "47", "48", "49", "50", "51", "53", "54", "55", "56",
}
ALL_US_STATE_FIPS = CONTIGUOUS_STATE_FIPS | {"02", "15"}
from pathlib import Path

def _first_existing_map(candidates: list[Path]) -> Path:
    for p in candidates:
        if p.exists():
            return p
    return candidates[-1]

COUNTY_SHAPE_PATH = _first_existing_map(
    [
        PROJECT_ROOT / "data" / "raw" / "geography" / "cb_2024_us_county_500k.zip",
        PROJECT_ROOT / "raw_data" / "geography" / "cb_2024_us_county_500k.zip",
    ]
)
COUNTY_GEO_CROSSWALK_PATH = _first_existing_map(
    [
        PROJECT_ROOT / "data" / "crosswalks" / "county_geo_crosswalk.csv",
        PROJECT_ROOT / "outputs" / "foundation" / "crosswalks" / "county_geo_crosswalk.csv",
    ]
)
CBSA_DELINEATION_PATH = _first_existing_map(
    [
        PROJECT_ROOT / "data" / "raw" / "geography" / "list1_2023.xlsx",
        PROJECT_ROOT / "raw_data" / "geography" / "list1_2023.xlsx",
    ]
)


INSET_LAYOUT = {
    "AK": (0.2552, -0.0176, 0.0505),
    "HI": (0.0814, 0.2412, 0.1098),
    "PR": (0.0659, 0.2412, 0.0335),
}


def fit_inset(gdf, target_minx, target_miny, target_width, conus_crs):
    bounds = gdf.total_bounds
    scale = target_width / (bounds[2] - bounds[0])
    gdf = gdf.copy()
    gdf.geometry = gdf.geometry.apply(
        lambda g: affinity.translate(
            affinity.scale(g, xfact=scale, yfact=scale, origin=(bounds[0], bounds[1])),
            xoff=target_minx - bounds[0],
            yoff=target_miny - bounds[1],
        )
    )
    return gdf.set_crs(conus_crs, allow_override=True)


def load_county_shapes(include_pr=False):
    counties = gpd.read_file(COUNTY_SHAPE_PATH)
    counties.columns = [c.lower() for c in counties.columns]
    counties["statefp"] = counties["statefp"].astype(str).str.zfill(2)
    counties["countyfp"] = counties["countyfp"].astype(str).str.zfill(3)
    counties["county_fips"] = counties["statefp"] + counties["countyfp"]
    keep = ALL_US_STATE_FIPS | ({"72"} if include_pr else set())
    counties = counties[counties["statefp"].isin(keep)]

    conus = counties[counties["statefp"].isin(CONTIGUOUS_STATE_FIPS)].to_crs("EPSG:5070")
    cb = conus.total_bounds
    cw, ch = cb[2] - cb[0], cb[3] - cb[1]

    def place(gdf, key):
        width, minx, miny = INSET_LAYOUT[key]
        return fit_inset(gdf, cb[0] + minx * cw, cb[1] + miny * ch, width * cw, conus.crs)

    alaska = counties[counties["statefp"] == "02"].to_crs("EPSG:3338")
    alaska = place(alaska, "AK")

    hawaii = counties[counties["statefp"] == "15"]
    hawaii = gpd.clip(hawaii, geometry.box(-160.6, 18.8, -154.5, 22.4)).to_crs("EPSG:32604")
    hawaii = place(hawaii, "HI")

    parts = [conus, alaska, hawaii]
    if include_pr:
        pr = counties[counties["statefp"] == "72"].to_crs("EPSG:32161")
        parts.append(place(pr, "PR"))

    return gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), crs=conus.crs)


def load_county_to_cz():
    raw = pd.read_csv(COUNTY_GEO_CROSSWALK_PATH, dtype=str)
    raw.columns = [c.lower() for c in raw.columns]
    out = raw[["county_fips", "cz_id"]].copy()
    out["county_fips"] = out["county_fips"].str.strip().str.zfill(5)
    out["cz_id"] = out["cz_id"].str.strip()
    return out.drop_duplicates()


def load_county_to_cbsa():
    """County FIPS -> CBSA code, title and type, from the OMB 2023 delineation.

    Counties absent from the returned frame lie outside every metropolitan and
    micropolitan statistical area - the rural remainder an index reported by area
    cannot cover. OEWS publishes only the metropolitan CBSAs (its other areas are
    nonmetropolitan balances), so this file is the only source of micropolitan
    membership. The published workbook puts its header on the third row and closes
    with source notes, which the 5-digit CBSA-code filter drops.
    """
    raw = pd.read_excel(CBSA_DELINEATION_PATH, dtype=str, header=2)
    raw.columns = [c.strip().lower().replace("/", "_").replace(" ", "_")
                   for c in raw.columns]
    out = raw[raw["cbsa_code"].fillna("").str.fullmatch(r"\d{5}")].copy()
    out["county_fips"] = (
        out["fips_state_code"].str.zfill(2) + out["fips_county_code"].str.zfill(3)
    )
    out["cbsa_type"] = out["metropolitan_micropolitan_statistical_area"].str.replace(
        " Statistical Area", "", regex=False
    )
    return out[["county_fips", "cbsa_code", "cbsa_title", "cbsa_type"]].drop_duplicates()
