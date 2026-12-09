"""Estimate economic pair routes for positive-gap recorded US job returns.

Inputs:
    raw_data/lightcast/releases/aligned_events_20261003_v2/aligned_employment_endings.parquet
    outputs/stress_test/cohort/cohort_2025_v4_collision/routes/licensed_soc_bridge.csv
    outputs/stress_test/cohort/cohort_2025_v4_collision/routes/route_economic_covariates.csv
    outputs/foundation/thesis_2025/public_2025_v1_d73b0a227315/soc_domain_features.csv

Outputs:
    outputs/stress_test/cohort/reviews/temporal_recovery_20261003/gap_routes/
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src import PROJECT_ROOT
from src.common.dynamic_io import fingerprint, write_csv, write_json
from src.common.licensed_landings import (
    DOMAINS, _fit_payload, domain_features, economic_pair_features, fit_ppml,
    source_observation_scores,
)


def read_matrix(path):
    with np.load(path) as saved:
        codes = saved['soc_codes'].astype(str)
        matrix = np.asarray(saved['national_matrix'], float)
    if (matrix.shape != (len(codes), len(codes)) or not np.isfinite(matrix).all()
            or (matrix < 0).any() or not np.allclose(matrix.sum(axis=1), 1.)):
        raise ValueError('gap_route_fallback_matrix_invalid')
    return codes, matrix


def extract_counts(path, observation_end='2026-08-31'):
    """Select completed first-year positive gaps before occupation mapping."""
    import duckdb
    with duckdb.connect() as db:
        db.execute('SET threads=4')
        raw = db.execute("SELECT YEAR(event_month) AS ending_year,origin_soc,destination_soc,"
            "SUM(event_count) AS event_count FROM read_parquet(?) "
            "WHERE eligibility='eligible' AND first_end_in_year AND calendar_mature_12 "
            "AND gap_months>0 AND gap_months<=12 AND destination_nation='USA' "
            "AND event_month>=DATE '2022-01-01' AND event_month<DATE '2026-01-01' "
            "AND next_start_month<=CAST(? AS DATE) "
            "GROUP BY ending_year,origin_soc,destination_soc",
            [str(path), observation_end]).fetchdf()
        audit = db.execute("SELECT YEAR(event_month) AS ending_year,eligibility,"
            "destination_nation,CASE WHEN gap_months=0 THEN 'same_month_handoff' "
            "WHEN gap_months>0 AND gap_months<=12 THEN 'positive_gap_within_12' "
            "WHEN gap_months>12 THEN 'positive_gap_beyond_12' ELSE 'no_next_record' END AS gap_status,"
            "SUM(event_count) AS event_count FROM read_parquet(?) "
            "WHERE first_end_in_year AND calendar_mature_12 "
            "AND event_month>=DATE '2022-01-01' AND event_month<DATE '2026-01-01' "
            "GROUP BY ending_year,eligibility,destination_nation,gap_status", [str(path)]).fetchdf()
    return raw, audit


def allocate_counts(raw, bridge, codes):
    """Apply both licensed SOC weights once and report every mapping residual."""
    required = {'source_soc', 'soc_code', 'weight'}
    if not required.issubset(bridge) or bridge.duplicated(['source_soc', 'soc_code']).any():
        raise ValueError('gap_route_bridge_identity_invalid')
    weight = bridge.weight.to_numpy(float)
    if (not np.isfinite(weight).all() or (weight < 0).any()
            or bridge.groupby('source_soc').weight.sum().gt(1 + 1e-10).any()):
        raise ValueError('gap_route_bridge_weights_invalid')
    relation = bridge.loc[bridge.soc_code.isin(codes), ['source_soc', 'soc_code', 'weight']]
    work = raw.copy()
    values = work.event_count.to_numpy(float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError('gap_route_counts_invalid')
    multi_sources = set(relation.groupby('source_soc').size().loc[lambda s: s > 1].index)
    same_multi_mask = work.origin_soc.eq(work.destination_soc) & work.origin_soc.isin(multi_sources)
    same_multi = work.loc[same_multi_mask].copy()
    other = work.loc[~same_multi_mask].copy()
    for side in ['origin', 'destination']:
        renamed = relation.rename(columns={'source_soc': side + '_soc',
            'soc_code': side + '_target', 'weight': side + '_weight'})
        other = other.merge(renamed, on=side + '_soc', how='inner', validate='m:m')
    other['allocated_count'] = other.event_count * other.origin_weight * other.destination_weight
    if not same_multi.empty:
        # Preserve within-discipline diagonal retention for 1-to-many source codes
        # (e.g., 25-1099 -> 25-1099) rather than outer-product smearing across children.
        rel = relation.rename(columns={'source_soc': 'origin_soc',
            'soc_code': 'origin_target', 'weight': 'origin_weight'})
        same_multi = same_multi.merge(rel, on='origin_soc', how='inner', validate='m:m')
        same_multi['destination_target'] = same_multi['origin_target']
        same_multi['destination_weight'] = 1.0
        same_multi['allocated_count'] = same_multi.event_count * same_multi.origin_weight
        same_multi = same_multi[other.columns]
        work = pd.concat([other, same_multi], ignore_index=True)
    else:
        work = other
    counts = work.groupby(['ending_year', 'origin_target', 'destination_target'], as_index=False).allocated_count.sum()
    panels, audits = {}, []
    for year in sorted(raw.ending_year.unique()):
        part = counts.loc[counts.ending_year.eq(year)]
        matrix = part.pivot(index='origin_target', columns='destination_target', values='allocated_count')
        matrix = matrix.reindex(index=codes, columns=codes).fillna(0.).to_numpy(float)
        original = float(raw.loc[raw.ending_year.eq(year), 'event_count'].sum())
        allocated = float(matrix.sum())
        if allocated > original + 1e-9 * max(original, 1.):
            raise ValueError('gap_route_bridge_inflates_source_mass')
        panels[int(year)] = matrix
        audits.append({'ending_year': int(year), 'eligible_source_return_events': original,
            'allocated_supported_return_events': allocated,
            'unresolved_SOC_return_events': original - allocated,
            'allocated_fraction': allocated / original if original else 0.,
            'positive_origin_count': int((matrix.sum(axis=1) > 0).sum()),
            'positive_destination_count': int((matrix.sum(axis=0) > 0).sum())})
    return panels, pd.DataFrame(audits)


def fit_gap_matrix(counts, features, fallback):
    """Fit positive origin margins and retain declared all-move fallback rows."""
    counts = np.asarray(counts, float)
    fallback = np.asarray(fallback, float)
    if counts.shape != fallback.shape or features.shape[:2] != counts.shape:
        raise ValueError('gap_route_fit_alignment_invalid')
    supported = counts.sum(axis=1) > 0
    if not supported.any():
        raise ValueError('gap_route_no_positive_origins')
    fit = fit_ppml(counts[supported], features[supported])
    matrix = fallback.copy()
    matrix[supported] = fit.probabilities
    return matrix, fit, supported


def frequency_prior(counts, fallback, strength=50.):
    """Use an explicitly declared predictive prior; it is not observed counts."""
    if not np.isfinite(strength) or strength <= 0:
        raise ValueError('gap_route_frequency_prior_strength_invalid')
    numerator = np.asarray(counts, float) + strength * np.asarray(fallback, float)
    return numerator / numerator.sum(axis=1)[:, None]


def economic_backoff_prior(counts, economic, fallback):
    """Use economic estimates where supported and declared all-move mass elsewhere."""
    counts, economic, fallback = map(lambda value: np.asarray(value, float),
        [counts, economic, fallback])
    if not counts.shape == economic.shape == fallback.shape:
        raise ValueError('gap_economic_prior_alignment_invalid')
    known = counts.sum(axis=0) > 0
    residual = fallback[:, ~known].sum(axis=1)
    prior = np.where(known[None, :], economic, 0.)
    total = prior.sum(axis=1)
    prior = np.divide(prior, total[:, None], out=np.zeros_like(prior), where=total[:, None] > 0)
    prior *= (1 - residual)[:, None]
    prior[:, ~known] = fallback[:, ~known]
    if (total == 0).any():
        prior[total == 0] = fallback[total == 0]
    if not np.allclose(prior.sum(axis=1), 1.) or (prior < 0).any():
        raise ValueError('gap_economic_prior_probability_invalid')
    return prior, residual


def source_cross_scores(raw_counts, mapping, codes, candidates, year=2023):
    """Score observed cross-category returns without inventing teacher child outcomes."""
    location = {str(code): i for i, code in enumerate(codes)}
    valid = mapping.groupby('source_soc').apply(lambda part:
        part.soc_code.isin(location).all() and np.isclose(part.weight.sum(), 1.), include_groups=False)
    relation = mapping.loc[mapping.source_soc.isin(valid.index[valid])].copy()
    sources = sorted(relation.source_soc.unique())
    source_location = {code: i for i, code in enumerate(sources)}
    parent = np.arange(len(codes))

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    origin = np.zeros((len(sources), len(codes)))
    for source, part in relation.groupby('source_soc'):
        indexes = [location[code] for code in part.soc_code]
        for index, weight in zip(indexes, part.weight):
            origin[source_location[source], index] += weight
            parent[find(index)] = find(indexes[0])
    components = sorted({find(i) for i in range(len(codes))})
    component_location = {component: i for i, component in enumerate(components)}
    destination = np.zeros((len(codes), len(components)))
    for i in range(len(codes)):
        destination[i, component_location[find(i)]] = 1.
    source_component = {source: component_location[find(location[part.soc_code.iloc[0]])]
        for source, part in relation.groupby('source_soc')}
    eligible = raw_counts.loc[raw_counts.ending_year.eq(year)
        & raw_counts.origin_soc.isin(source_location)
        & raw_counts.destination_soc.isin(source_component)].copy()
    eligible['oi'] = eligible.origin_soc.map(source_location)
    eligible['di'] = eligible.destination_soc.map(source_component)
    eligible = eligible.loc[eligible.origin_soc.map(source_component).ne(eligible.di)]
    y = np.zeros((len(sources), len(components)))
    np.add.at(y, (eligible.oi.to_numpy(int), eligible.di.to_numpy(int)), eligible.event_count.to_numpy(float))
    rows = []
    source_own_component = np.array([source_component[source] for source in sources])
    total = float(y.sum())
    if total <= 0:
        raise ValueError('gap_no_source_cross_category_returns')
    for name, matrix in candidates.items():
        probability = origin @ matrix @ destination
        probability[np.arange(len(sources)), source_own_component] = 0.
        probability = np.divide(probability, probability.sum(axis=1)[:, None],
            out=np.zeros_like(probability), where=probability.sum(axis=1)[:, None] > 0)
        positive = y > 0
        bad = positive & (probability <= 0)
        rows.append({'candidate_id': name, 'scope': 'source_taxonomy_cross_category_2023',
            'conditional_log_score': None if bad.any() else
                float(np.sum(y[positive] * np.log(probability[positive])) / total),
            'log_score_status': 'negative_infinity' if bad.any() else 'finite',
            'return_event_count': total, 'zero_prediction_event_count': float(y[bad].sum()),
            'observed_destination_categories': len(components),
            'source_teacher_children_are_observed_outcomes': False})
    return pd.DataFrame(rows)


def run_shrinkage(release, base, out, strengths=(10, 50, 100, 250, 500, 1000, 2500, 5000, 10000)):
    """Tune empirical/economic shrinkage before any 2025 recovery assessment."""
    release, base, out = map(Path, [release, base, out])
    out.mkdir(parents=True, exist_ok=True)
    codes, fallback = read_matrix(base / 'routes/candidate_ppml_four_domains_economic_fe.npz')
    deployment_codes, deployment_fallback = read_matrix(base / 'routes/national_route.npz')
    if not np.array_equal(codes, deployment_codes):
        raise ValueError('gap_shrinkage_fallback_code_mismatch')
    bridge_path = base / 'routes/licensed_soc_bridge.csv'
    bridge = pd.read_csv(bridge_path, dtype={'source_soc': str, 'soc_code': str})
    source_path = release / 'aligned_employment_endings.parquet'
    raw, _ = extract_counts(source_path)
    panels, mapping_audit = allocate_counts(raw, bridge, codes)
    selection_codes, economic = read_matrix(out / 'gap_2022_selection.npz')
    if not np.array_equal(codes, selection_codes):
        raise ValueError('gap_shrinkage_economic_code_mismatch')
    train, tune = panels[2022], panels[2023]
    prior, backoff_mass = economic_backoff_prior(train, economic, fallback)
    candidates = {'all_move_economic_PPML': fallback,
        'gap_economic_unseen_destination_backoff': prior,
        'gap_frequency_all_move_prior_50': frequency_prior(train, fallback, 50.)}
    name_to_strength = {}
    for strength in strengths:
        name = 'gap_empirical_economic_kappa_' + str(int(strength))
        candidates[name] = frequency_prior(train, prior, float(strength))
        name_to_strength[name] = float(strength)
        candidates['gap_frequency_all_move_kappa_' + str(int(strength))] = frequency_prior(
            train, fallback, float(strength))
    source_raw = raw.rename(columns={'ending_year': 'transition_year', 'event_count': 'flow_count'})
    source_scores = source_observation_scores(source_raw, bridge, codes, candidates,
        {'selection_2023': [2023]}).rename(columns={'split_id': 'scope', 'transition_count': 'return_event_count'})
    source_scores['scope'] = 'source_taxonomy_full_2023'
    cross_scores = source_cross_scores(raw, bridge, codes, candidates)
    detailed_rows = []
    origin_common, destination_common = train.sum(axis=1) > 0, train.sum(axis=0) > 0
    for name, matrix in candidates.items():
        detailed_rows.append(conditional_score(tune, matrix, name, 'full_detailed_2023'))
        detailed_rows.append(conditional_score(tune, matrix, name, 'common_2022_detailed_support',
            origin_common, destination_common))
        detailed_rows.append(conditional_score(tune, matrix, name, 'common_2022_detailed_cross_SOC',
            origin_common, destination_common, ~np.eye(len(codes), dtype=bool)))
    all_scores = pd.concat([source_scores, cross_scores, pd.DataFrame(detailed_rows)], ignore_index=True)
    write_csv(all_scores, out / 'empirical_economic_selection_2023_scores.csv')
    eligible_scores = source_scores.loc[source_scores.candidate_id.isin(name_to_strength)
        & source_scores.log_score_status.eq('finite')].copy()
    cross_finite = set(cross_scores.loc[cross_scores.log_score_status.eq('finite'), 'candidate_id'])
    eligible_scores = eligible_scores.loc[eligible_scores.candidate_id.isin(cross_finite)]
    if eligible_scores.empty:
        raise ValueError('no_full_source_finite_empirical_economic_candidate')
    eligible_scores['strength'] = eligible_scores.candidate_id.map(name_to_strength)
    selected = eligible_scores.sort_values(['conditional_log_score', 'strength'], ascending=[False, True]).iloc[0]
    frequency_grid = source_scores.loc[source_scores.candidate_id.str.startswith('gap_frequency_all_move_kappa_')
        & source_scores.log_score_status.eq('finite')].sort_values('conditional_log_score', ascending=False)
    if frequency_grid.empty:
        raise ValueError('no_finite_tuned_frequency_comparator')
    best_frequency = frequency_grid.iloc[0]
    name, strength = selected.candidate_id, float(selected.strength)
    selected_matrix = candidates[name]
    np.savez_compressed(out / 'gap_empirical_economic_2022_selection.npz',
        soc_codes=codes, national_matrix=selected_matrix)
    frequency_strength = float(best_frequency.candidate_id.rsplit('_', 1)[1])
    np.savez_compressed(out / 'gap_frequency_tuned_2022_selection.npz',
        soc_codes=codes, national_matrix=candidates[best_frequency.candidate_id])
    chosen_scores = all_scores.loc[all_scores.candidate_id.eq(name)].copy()
    write_csv(chosen_scores, out / 'empirical_economic_selected_2023_scores.csv')
    index = source_scores.set_index('candidate_id')
    cross_index = cross_scores.set_index('candidate_id')
    contract = {'status': 'selection_complete', 'selected_candidate': name,
        'selected_strength': strength, 'strength_grid': list(map(float, strengths)),
        'selection_criterion': 'highest_full_source_taxonomy_2023_log_score_with_finite_full_and_cross_scores',
        'selection_source_taxonomy_log_score': float(selected.conditional_log_score),
        'selection_source_cross_category_log_score': float(cross_index.loc[name, 'conditional_log_score']),
        'improvement_vs_all_move_economic': float(selected.conditional_log_score
            - index.loc['all_move_economic_PPML', 'conditional_log_score']),
        'improvement_vs_frequency_all_move_prior_50': float(selected.conditional_log_score
            - index.loc['gap_frequency_all_move_prior_50', 'conditional_log_score']),
        'best_same_grid_frequency_comparator': best_frequency.candidate_id,
        'best_same_grid_frequency_log_score': float(best_frequency.conditional_log_score),
        'best_same_grid_frequency_strength': frequency_strength,
        'economic_prior_improvement_vs_tuned_frequency': float(selected.conditional_log_score
            - best_frequency.conditional_log_score),
        'PPML_pseudocounts': False,
        'posterior_equation': '(observed_gap_pair_counts+kappa*economic_backoff_prior)/(observed_origin_count+kappa)',
        'prior_is_observed_additional_workers': False,
        'known_destination_prior': 'fitted_four_domain_wage_education_PPML_with_occupation_effects',
        'unobserved_destination_prior': 'explicit_all_move_PPML_probability_mass',
        'unsupported_origin_prior': 'explicit_all_move_PPML_row',
        'assessment_training_ending_years': [2022, 2023],
        'assessment_outcome_cutoff': '2024-12-31',
        'selection_or_assessment_scored_2025': False,
        'verified_AI_layoff_routes': False,
        'applications_identified': False,
        'raw_source_categories_scored': True,
        'teacher_crosswalk_children_treated_as_outcomes': False,
        'state_or_recency_weighting': False,
        'selection_route_path': str((out / 'gap_empirical_economic_2022_selection.npz').resolve()),
        'sources': [fingerprint(p) for p in [source_path, release / 'manifest.json', bridge_path,
            base / 'routes/candidate_ppml_four_domains_economic_fe.npz', base / 'routes/national_route.npz',
            out / 'gap_2022_selection.npz', out / 'gap_pre2025_assessment.npz',
            out / 'gap_2026_deployment.npz', PROJECT_ROOT / 'src/common/licensed_landings.py', Path(__file__)]]}
    write_json(out / 'empirical_economic_route_contract.json', contract)
    print(chosen_scores.to_string(index=False), flush=True)
    print(json.dumps({k: v for k, v in contract.items() if k != 'sources'}, indent=2), flush=True)
    origin_audits = []
    for label, years, fallback_matrix, economic_path in [
            ('gap_empirical_economic_pre2025_assessment', [2022, 2023], fallback, out / 'gap_pre2025_assessment.npz'),
            ('gap_empirical_economic_2026_deployment', sorted(panels), deployment_fallback, out / 'gap_2026_deployment.npz')]:
        counts = np.sum([panels[year] for year in years], axis=0)
        matched_codes, economic_matrix = read_matrix(economic_path)
        if not np.array_equal(codes, matched_codes):
            raise ValueError('gap_shrinkage_refit_code_mismatch')
        fitted_prior, missing_mass = economic_backoff_prior(counts, economic_matrix, fallback_matrix)
        matrix = frequency_prior(counts, fitted_prior, strength)
        path = out / (label + '.npz')
        np.savez_compressed(path, soc_codes=codes, national_matrix=matrix)
        frequency_path = out / (label.replace('gap_empirical_economic', 'gap_frequency_tuned') + '.npz')
        np.savez_compressed(frequency_path, soc_codes=codes,
            national_matrix=frequency_prior(counts, fallback_matrix, frequency_strength))
        origin_audits.append(pd.DataFrame({'fit_id': label, 'soc_code': codes,
            'observed_gap_return_count': counts.sum(axis=1),
            'economic_prior_weight': strength / (counts.sum(axis=1) + strength),
            'unseen_destination_all_move_prior_mass': missing_mass,
            'unsupported_origin_uses_all_move_fallback': counts.sum(axis=1) == 0}))
        key = 'assessment_route_path' if 'assessment' in label else 'deployment_route_path'
        contract[key] = str(path.resolve())
        contract['tuned_frequency_' + key] = str(frequency_path.resolve())
        contract[label + '_training_events'] = float(counts.sum())
        contract[label + '_training_ending_years'] = years
    selection_audit = pd.DataFrame({'fit_id': 'gap_empirical_economic_2022_selection', 'soc_code': codes,
        'observed_gap_return_count': train.sum(axis=1),
        'economic_prior_weight': strength / (train.sum(axis=1) + strength),
        'unseen_destination_all_move_prior_mass': backoff_mass,
        'unsupported_origin_uses_all_move_fallback': train.sum(axis=1) == 0})
    write_csv(pd.concat([selection_audit, *origin_audits], ignore_index=True), out / 'empirical_economic_origin_prior_weights.csv')
    write_csv(mapping_audit, out / 'empirical_economic_count_support.csv')
    contract.update(status='complete', deployment_calendar_maturity_rule='all_twelve_months_observed_by_2026_08_31')
    write_json(out / 'empirical_economic_route_contract.json', contract)
    return contract


def conditional_score(counts, probabilities, candidate_id, scope, origin_mask=None,
                      destination_mask=None, pair_mask=None):
    """Compare identical observed cells and report excluded/unpredicted mass."""
    y, p = np.asarray(counts, float), np.asarray(probabilities, float)
    if y.shape != p.shape or not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError('gap_route_scoring_alignment_invalid')
    origins = np.ones(len(y), dtype=bool) if origin_mask is None else np.asarray(origin_mask, bool)
    destinations = np.ones(y.shape[1], dtype=bool) if destination_mask is None else np.asarray(destination_mask, bool)
    yy, pp = y[np.ix_(origins, destinations)], p[np.ix_(origins, destinations)]
    if pair_mask is not None:
        pair_mask = np.asarray(pair_mask, bool)
        if pair_mask.shape != y.shape:
            raise ValueError('gap_route_pair_mask_alignment_invalid')
        keep = pair_mask[np.ix_(origins, destinations)]
        yy, pp = np.where(keep, yy, 0.), np.where(keep, pp, 0.)
    denominator = pp.sum(axis=1)
    pp = np.divide(pp, denominator[:, None], out=np.zeros_like(pp), where=denominator[:, None] > 0)
    total = float(yy.sum())
    if total <= 0:
        raise ValueError('gap_route_empty_scoring_scope')
    positive = yy > 0
    failure = positive & (pp <= 0)
    log_score = (None if failure.any() else float(np.sum(yy[positive] * np.log(pp[positive])) / total))
    expected = yy.sum(axis=1) @ pp / total
    actual = yy.sum(axis=0) / total
    return {'candidate_id': candidate_id, 'scope': scope, 'return_event_count': total,
        'excluded_return_event_count': float(y.sum() - total),
        'origin_count': int(origins.sum()), 'destination_count': int(destinations.sum()),
        'conditional_log_score': log_score,
        'log_score_status': 'negative_infinity' if failure.any() else 'finite',
        'zero_prediction_event_count': float(yy[failure].sum()),
        'zero_prediction_positive_pairs': int(failure.sum()),
        'destination_total_variation': float(.5 * np.abs(expected - actual).sum())}


def save_fit(out, name, codes, matrix, fit, supported, names, counts, years):
    np.savez_compressed(out / (name + '.npz'), soc_codes=np.asarray(codes), national_matrix=matrix)
    payload = _fit_payload(fit, names)
    payload.update({'training_ending_years': years, 'training_return_events': float(counts.sum()),
        'supported_origin_codes': np.asarray(codes)[supported].tolist(),
        'unsupported_origin_rule': 'published_all_move_economic_PPML_fallback_no_pseudocounts'})
    write_json(out / (name + '_parameters.json'), payload)
    origin_effect = np.full(len(codes), np.nan)
    origin_effect[supported] = fit.origin_effect
    write_csv(pd.DataFrame({'soc_code': codes, 'gap_origin_supported': supported,
        'origin_effect': origin_effect, 'destination_effect': fit.destination_effect,
        'gap_training_origin_return_count': counts.sum(axis=1),
        'gap_training_destination_return_count': counts.sum(axis=0)}),
        out / (name + '_occupation_effects.csv'))
    write_csv(pd.DataFrame({'feature_id': names, 'coefficient': fit.beta}),
        out / (name + '_coefficients.csv'))


def run(release, base_directory, output_directory, prior_strength=50., selection_only=False):
    release, base, out = Path(release), Path(base_directory), Path(output_directory)
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = release / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    if manifest.get('status') != 'complete':
        raise ValueError('gap_route_source_release_incomplete')
    config = json.loads((base / 'config.json').read_text())
    foundation = Path(config['foundation_dir'])
    if not foundation.is_absolute():
        foundation = PROJECT_ROOT / foundation
    feature_path = foundation / 'soc_domain_features.csv'
    covariate_path = base / 'routes/route_economic_covariates.csv'
    bridge_path = base / 'routes/licensed_soc_bridge.csv'
    fallback_path = base / 'routes/candidate_ppml_four_domains_economic_fe.npz'
    deployment_fallback_path = base / 'routes/national_route.npz'
    source_path = release / 'aligned_employment_endings.parquet'
    codes, fallback = read_matrix(fallback_path)
    deployment_codes, deployment_fallback = read_matrix(deployment_fallback_path)
    if not np.array_equal(codes, deployment_codes):
        raise ValueError('gap_route_deployment_fallback_code_mismatch')
    features = pd.read_csv(feature_path, dtype={'soc_code': str})
    covariates = pd.read_csv(covariate_path, dtype={'soc_code': str})
    bridge = pd.read_csv(bridge_path, dtype={'source_soc': str, 'soc_code': str})
    base_features, domain_audit = domain_features(features, codes)
    economic, economic_names, _, _, economic_contract = economic_pair_features(covariates, codes)
    stack = np.concatenate([base_features['ppml_four_domains_fe'], economic], axis=2)
    names = ['distance_' + domain for domain in DOMAINS] + ['same_soc_employer_change'] + economic_names
    raw, source_audit = extract_counts(source_path)
    panels, mapping_audit = allocate_counts(raw, bridge, codes)
    write_csv(source_audit, out / 'source_population_audit.csv')
    write_csv(mapping_audit, out / 'count_support.csv')
    write_csv(domain_audit, out / 'domain_normalization.csv')
    write_json(out / 'economic_feature_contract.json', economic_contract)
    train, tune = panels[2022], panels[2023]
    print('Fitting gap economic PPML on 2022 completed positive gaps', flush=True)
    with threadpool_limits(limits=1):
        gap, fit, supported = fit_gap_matrix(train, stack, fallback)
        freq = frequency_prior(train, fallback, prior_strength)
        rows = []
        origin_common, destination_common = train.sum(axis=1) > 0, train.sum(axis=0) > 0
        for name, matrix in [('gap_economic_PPML', gap), ('all_move_economic_PPML', fallback),
                ('gap_frequency_all_move_prior', freq)]:
            rows.append(conditional_score(tune, matrix, name, 'full_2023_gap_return_universe'))
            rows.append(conditional_score(tune, matrix, name, 'common_2022_origin_destination_support',
                origin_common, destination_common))
            rows.append(conditional_score(tune, matrix, name, 'common_2022_support_cross_SOC_returns',
                origin_common, destination_common, ~np.eye(len(codes), dtype=bool)))
        scores = pd.DataFrame(rows)
        common = scores.loc[scores.scope.eq('common_2022_origin_destination_support')].set_index('candidate_id')
        gap_score, all_score = common.loc['gap_economic_PPML', 'conditional_log_score'], common.loc['all_move_economic_PPML', 'conditional_log_score']
        improves = bool(np.isfinite(gap_score) and gap_score > all_score)
        finite = common.loc[common.log_score_status.eq('finite')].sort_values('conditional_log_score', ascending=False)
        best = str(finite.index[0]) if len(finite) else None
        write_csv(scores, out / 'selection_2023_scores.csv')
        save_fit(out, 'gap_2022_selection', codes, gap, fit, supported, names, train, [2022])
        np.savez_compressed(out / 'gap_frequency_2022_prior.npz', soc_codes=codes, national_matrix=freq)
        status = {'status': 'selection_complete', 'economic_gap_routes_improve_all_move_2023': improves,
            'best_selection_candidate': best, 'gap_vs_all_move_log_score_improvement': float(gap_score - all_score),
            'selection_year': 2023, 'selection_outcome_cutoff': '2024-12-31',
            'selection_is_independent_of_2025_assessment': True,
            'common_support_selection_excluded_events': float(common.excluded_return_event_count.iloc[0]),
            'selection_universe_events': float(tune.sum()), 'training_2022_events': float(train.sum()),
            'frequency_prior_strength': prior_strength, 'PPML_pseudocount_added': False,
            'training_weights': 'unit_first_eligible_ending_per_person_year_SOC_bridge_only',
            'source_population': 'positive_recorded_employment_gap_first_US_return_within_twelve_months',
            'verified_AI_displaced_workers': False,
            'source_is_probability_sample_of_US_workforce': False,
            'route_semantics': 'conditional_successful_US_destination_not_observed_applications',
            'state_effects_or_recency_weights': False,
            'economic_covariates': 'unchanged_four_domains_asymmetric_wage_education_and_occupation_effects',
            'employment_treatment': 'origin_and_destination_occupation_fixed_effects',
            'structural_feature_vintage': 'frozen_ONET_30_2_and_2024_wage_education_covariates',
            'real_time_2023_forecast_claim': False,
            'source_fingerprints': [fingerprint(p) for p in [source_path, manifest_path, feature_path,
                covariate_path, bridge_path, fallback_path, deployment_fallback_path, base / 'config.json',
                PROJECT_ROOT / 'src/common/licensed_landings.py', Path(__file__)]],
            'forecast_deployment_uses_2025': False,
            'assessment_uses_2025_training_returns': False}
        write_json(out / 'gap_route_contract.json', status)
        print(scores.to_string(index=False), flush=True)
        print(json.dumps({k: v for k, v in status.items() if k != 'source_fingerprints'}, indent=2), flush=True)
        if improves and not selection_only:
            before_assessment = train + tune
            assessment, assessment_fit, assessment_supported = fit_gap_matrix(before_assessment, stack, fallback)
            save_fit(out, 'gap_pre2025_assessment', codes, assessment, assessment_fit,
                assessment_supported, names, before_assessment, [2022, 2023])
            deployment_years = sorted(year for year in panels if 2022 <= year <= 2025)
            deployment_counts = np.sum([panels[year] for year in deployment_years], axis=0)
            deployment, deployment_fit, deployment_supported = fit_gap_matrix(deployment_counts, stack, deployment_fallback)
            save_fit(out, 'gap_2026_deployment', codes, deployment, deployment_fit,
                deployment_supported, names, deployment_counts, deployment_years)
            status.update(status='complete', assessment_route_path=str((out / 'gap_pre2025_assessment.npz').resolve()),
                deployment_route_path=str((out / 'gap_2026_deployment.npz').resolve()),
                deployment_ending_years=deployment_years,
                deployment_2025_ending_limit='2025-08_source_calendar_mature_twelve_months',
                deployment_observation_end='2026-08-31',
                forecast_deployment_uses_2025=True,
                deployment_return_events=float(deployment_counts.sum()),
                assessment_return_events=float(before_assessment.sum()))
        elif not improves:
            status.update(status='complete_economic_gap_candidate_not_selected')
        write_json(out / 'gap_route_contract.json', status)
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--release', default='raw_data/lightcast/releases/aligned_events_20261003_v2')
    parser.add_argument('--base-directory', default='outputs/stress_test/cohort/cohort_2025_v4_collision')
    parser.add_argument('--output-directory', default='outputs/stress_test/cohort/reviews/temporal_recovery_20261003/gap_routes')
    parser.add_argument('--frequency-prior-strength', type=float, default=50.)
    parser.add_argument('--selection-only', action='store_true')
    parser.add_argument('--shrinkage-only', action='store_true')
    args = parser.parse_args()
    resolve = lambda value: Path(value) if Path(value).is_absolute() else PROJECT_ROOT / value
    if args.shrinkage_only:
        run_shrinkage(resolve(args.release), resolve(args.base_directory), resolve(args.output_directory))
    else:
        run(resolve(args.release), resolve(args.base_directory), resolve(args.output_directory),
            args.frequency_prior_strength, args.selection_only)


if __name__ == '__main__':
    main()
