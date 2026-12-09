# A Labor Market Stress Test for Triaging and Training Displaced Workers in the AI Era

Replication package for the Labor Market Stress Test (LMSS) pipeline:
`displacement -> transition -> absorption -> triage and retraining`.

## 1. Environment Setup (All Users)

```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements.lock
pip install --no-deps -e .
```

## 2. Public Data Setup (All Users)

Public crosswalks and the May 2025 OEWS / 2025 QCEW 584 x 782 employment
grid are already included in `data/crosswalks/`. To obtain the remaining
public inputs:

1. **Download public federal and research datasets:**
   ```bash
   python scripts/download_public_data.py
   ```
2. **Download free IPUMS-CPS microdata:** Register at `https://cps.ipums.org`,
   download the 24 monthly basic CPS samples for 2024--2025 (~0.7 GB CSV) with
   variables `YEAR, MONTH, CPSIDP, EMPSTAT, OCC, WTFINL, LNKFW1MWT, AGE`, and
   save the extract to `data/raw/cps_monthly/cps_monthly_extract.csv`. (IPUMS
   terms prohibit redistributing raw microdata.)

With these public inputs alone, Stage 1 (`src/lmss/stage1_displacement.py`)
reproduces the paper's AI exposure scores and displacement scenarios
identically.

## 3. Running the Pipeline

### Option A -- Full Empirical Replication (Lightcast License Required)

Proprietary U.S. Career Profiles and U.S. Job Postings data (Lightcast
Snowflake Data Share, pipeline version `2026-10`, SOC `soc_2021`) cannot be
redistributed under license.

1. License U.S. Career Profiles and U.S. Job Postings directly from Lightcast.
2. Follow `scripts/lightcast_queries/README_LIGHTCAST_ACCESS.md` to extract
   the 6 aggregated Lightcast tables into `data/lightcast/` and fit the
   upstream route matrices into `data/lightcast/routes/`.
3. Run the full pipeline, figure builder, and audit (~6--8 minutes):
   ```bash
   python run_all.py --mode full --with-figures
   ```
   Confirm `all_independent_checks_passed: true` in
   `outputs/lmss/FINAL_RESULTS_MANIFEST.json`.

### Option B -- Code Verification (No Lightcast License Required)

To verify that Stages 1--5, robustness checks, and structural audits execute
end-to-end without a Lightcast license (using dummy tables matching the
Lightcast column format):

```bash
python scripts/generate_lightcast_stubs.py --with-public-stubs
python run_all.py --mode public-smoke
pytest tests/test_pipeline_smoke.py
```

## 4. Custom Displacement Scenarios

After running Stage 3 (under Option A or Option B), you can simulate
arbitrary annual displacement wave sizes (`--target-x`), concentration
curvatures (`--beta`), and matching elasticities (`--eta`) without editing
source files:

```bash
python scripts/run_custom_scenario.py --target-x 2000000 --beta 6 --eta 0.5
```

Outputs are written to `outputs/lmss/custom_scenarios/`.

## 5. Exhibit Map

| Exhibit | Producing Script (`src/lmss/`) | Primary Output (`outputs/lmss/`) |
| --- | --- | --- |
| Table 1 (Validation horse-race) | `stage4c_lightcast_2023_2025_validation.py` | `stage4/lightcast_2023_2025_validation_regressions.csv` |
| Table 2 (National severity ladder) | `stage3_absorption.py` | `stage3/scenario_absorption_summary.csv` |
| Table 3 (Crowding decomposition) | `stage3_absorption.py` | `stage3/scenario_absorption_summary.csv` |
| Table 4 (Concentration & equal-CZ control) | `stage3_absorption.py` | `stage3/scenario_absorption_summary.csv`, `stage3/soc_summary_primary.csv` |
| Table 5 (Geographic distribution across CZs) | `stage3_absorption.py` | `stage3/cz_summary_primary.csv` |
| Table 6 (Representative CZ profiles) | `stage3_absorption.py` | `stage3/cz_summary_primary.csv` |
| Table 7 (Priority-pool reallocation vs. Manning--Aguirre) | `stage4_validation_and_manning.py` | `stage4/manning_reallocation_grid.csv` |
| Table 8 (Liquid-wealth triage audit) | `stage5_distributional_wealth_audit.py` | `stage4/distributional_wealth_audit.csv` |
| Table 9 (Cook County retraining filter) | `stage3_absorption.py` | `stage3/cook_bookkeeping_deep_dive.csv` |
| Table 10 (WIOA transition coverage) | `stage4b_wioa_shortlist_benchmark.py` | `stage4/wioa_shortlist_benchmark_2025.csv` |
| Table A1 (PPML gravity prior) | `referee_robustness_checks.py` | `referee_checks/ppml_economic_fe_coefficients.csv` |
| Table A2 (Structural sensitivity & vacancy contraction) | `stage3_absorption.py`, `referee_robustness_checks.py` | `referee_checks/table_a4_ge_bracket_additions.csv` |
| Figures 1--4 | `build_figures.py` | `outputs/lmss/figures/fig{4,5,7,8}_*.png` |

## 6. Data Inventory

- **Included (`data/crosswalks/`):** `occupation_bridge.csv`,
  `county_geo_crosswalk.csv`, `cz_definitions.csv`, `census_msc_crosswalk.csv`,
  `census_city_to_cz_crosswalk.csv`, `licensed_soc_bridge.csv`,
  `route_economic_covariates.csv`, `cz_soc_employment_584x782.csv`,
  `task_savings_inputs.csv`, and `soc_exposure_and_attrition.csv`.
- **Downloaded (`scripts/download_public_data.py`):** Anthropic Economic
  Index (2026-06-26), Hatgis-Kessell et al. (2026) task time shares, O*NET
  31.0, BLS Employment Projections 2025--2035, BLS LAUS monthly (2013--2026),
  BLS JOLTS monthly (2013 onward), Manning and Aguirre (2026)
  `adaptive_capacity_results.csv`, and Census TIGER 2024 county boundaries.
- **Not redistributed:** IPUMS-CPS microdata (free registration) and
  proprietary Lightcast data (licensed directly from Lightcast).
