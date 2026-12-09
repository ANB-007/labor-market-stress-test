# Lightcast Data Access and Snowflake Extraction Guide

## 1. Data Product and Vintage

- **Vendor:** Lightcast (`https://lightcast.io`; academic/commercial inquiries: `https://lightcast.io/contact`)
- **Products:** U.S. Job Postings (`US_POSTINGS`) and U.S. Career Profiles (`US_PROFILES`, `US_PROFILES_JOBS`)
- **Delivery:** Lightcast Snowflake Data Share (pipeline version `2026-10`, SOC taxonomy `soc_2021` / `2018.2021.0`, O*NET `onet_2019`, NAICS `naics_std_2022`)
- **Licensing boundary:** Under Lightcast's commercial terms, raw, derived, and machine-readable Lightcast elements are not redistributed in this archive.

## 2. Environment Variables Required

Configure these environment variables before running the Snowflake extraction scripts:

```bash
export LIGHTCAST_SNOWFLAKE_CONNECTION="YOUR_CONNECTION_NAME"
export LIGHTCAST_SNOWFLAKE_DATABASE="LIGHTCAST"
export LIGHTCAST_SNOWFLAKE_SCHEMA="YOUR_ASSIGNED_SCHEMA"
export LIGHTCAST_SNOWFLAKE_WAREHOUSE="YOUR_WAREHOUSE"
export LIGHTCAST_SNOWFLAKE_MONITOR="YOUR_RESOURCE_MONITOR"
```

## 3. Six Required Aggregated Parquet Extracts (`data/lightcast/`)

All queries aggregate inside Snowflake; zero person IDs or posting URLs are exported.

1. `postings_monthly_national.parquet` (`US_POSTINGS`, `POSTED < 2026-01-01`, 2010-2025):
   `month (date32), destination_soc (string), active_ads (int64), new_ads (int64), expired_ads (int64), coverage_status (string)`
2. `transition_monthly.parquet` (`US_PROFILES_JOBS`, explicit-US spells, different employer, destination start 2010-2025):
   `transition_month (date32), origin_end_month (date32), origin_soc, destination_soc, origin_state_raw, destination_state_raw, origin_naics3, destination_naics3, transition_class, gap_class, gap_months, origin_duration_months, flow_count (int64), source_row_count, coverage_status`
3. `recent_county_posting_events.parquet` (`US_POSTINGS`, `2024-12-31` opening stock + monthly events 2025-01 to 2026-08):
   `record_type, month (date32), destination_soc, state_fips, county_fips, remote_type, new_ads, expired_ads, ad_delta, coverage_status`
4. `historical_city_recovery_quality_counts.parquet` (`US_PROFILES` + `US_PROFILES_JOBS`, ending months 2021-01 to 2024-12, cutoff 2026-08-31):
   `event_month, origin_soc, origin_state_raw, origin_city_raw, origin_city_value_count, origin_nation, eligibility, first_end_in_year, earliest_any_start_month, first_any_nation, earliest_known_us_start_month, earliest_known_us_destination_soc, tenure_band, observation_band, person_fold, profile_layoff_text, profile_search_text, profile_retirement_text, event_count`
5. `destination_city_outcomes.parquet` (`US_PROFILES` + `US_PROFILES_JOBS`, ending window 2025-01 to 2026-02, cutoff 2026-08-31):
   `event_month, origin_soc, origin_state_raw, origin_city_raw, origin_city_value_count, origin_nation, eligibility, first_end_in_year, earliest_any_start_month, earliest_known_us_start_month, earliest_known_us_destination_soc, destination_state_raw, destination_city_raw, destination_city_value_count, person_fold, event_count`
6. `city_monthly_endings.parquet` (local DuckDB rollup via `build_city_monthly_endings_v2.py` combining #4 and the 2025-2026 release):
   `event_month, origin_soc, origin_state_raw, origin_city_raw, origin_city_value_count, origin_nation, eligibility, first_end_in_year, observation_band, all_endings, immediate_any_endings, positive_gap_endings, no_any_return_by_cutoff, no_us_return_by_cutoff, no_us_return_h3, no_us_return_h6, posgap_no_us_return_h6, posgap_no_us_return_h3, posgap_no_any_return_h6, all_no_any_return_h6, all_no_any_return_h3, posgap_us_confirmed_endings, immediate_us_endings, immediate_non_us_or_unknown_endings, posgap_no_us_return_by_cutoff, layoff_text_endings, search_text_endings, retirement_text_endings`

## 4. Upstream Route Fitting (`data/lightcast/routes/`)

After extracting the 6 tables above, fit the national PPML economic priors and gap-return matrices via `fit_lightcast_routes.py` and `fit_gap_recovery_routes.py` (preserving diagonal retention for 1-to-many source codes such as `25-1099 -> 25-1099`) and place the resulting `.npz` matrices and `economic_coefficients.csv` in `data/lightcast/routes/`.
