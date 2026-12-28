"""Deformation regimes and the regime-aware E2 / E4 experiment stages."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest
import rasterio
import yaml

from conftest import project_config
from subsystems.map.pipelines.experiment_pipeline import load_plan, run_experiments
from subsystems.map.pipelines.experiment_pipeline import _select_winner
from subsystems.map.utils.regimes import (
    assign_regimes,
    merge_small_regions,
    pixel_rates,
    smooth_rate,
)


def test_pixel_rates_slope_per_year_and_valid_fraction() -> None:
    dates = ('2020-01-01', '2020-01-13', '2020-01-25', '2020-02-06', '2020-02-18')
    days = np.array([0, 12, 24, 36, 48], dtype=float)
    stack = np.zeros((5, 1, 3))
    stack[:, 0, 0] = -0.1 * days  # -0.1 mm/day
    stack[:, 0, 1] = 5.0 + 0.02 * days
    stack[:, 0, 1][2] = np.nan
    stack[:, 0, 2] = np.nan
    stack[0, 0, 2] = 1.0  # a single valid value: no rate
    stack[4] = 99.0  # outside the period [0, 4)
    rate, fraction = pixel_rates(stack, dates, 0, 4)
    assert rate[0, 0] == pytest.approx(-0.1 * 365.25)
    assert rate[0, 1] == pytest.approx(0.02 * 365.25)
    assert np.isnan(rate[0, 2])
    assert fraction[0].tolist() == pytest.approx([1.0, 0.75, 0.25])


def test_assign_regimes_terciles_of_absolute_rate() -> None:
    rate = np.array([[-9.0, 1.0, 2.0], [-5.0, 6.0, 0.5], [7.0, np.nan, 3.0]])
    fraction = np.ones(rate.shape)
    fraction[2, 2] = 0.5  # too few valid values
    mask = np.ones(rate.shape, dtype=bool)
    mask[0, 1] = False
    group, summary, classified = assign_regimes(rate, fraction, mask, 0.8)
    # Eligible |rate|: 9, 2, 5, 6, 0.5, 7 -> G1 {0.5, 2}, G2 {5, 6}, G3 {7, 9}.
    assert group.tolist() == [[3, 0, 1], [2, 2, 1], [3, 0, 0]]
    assert summary['eligible_pixels'] == 6
    assert [g['pixels'] for g in summary['groups'].values()] == [2, 2, 2]
    assert np.array_equal(classified, np.where(group > 0, rate, np.nan), equal_nan=True)
    with pytest.raises(ValueError):
        assign_regimes(rate, fraction, mask, quantiles=(0.6, 0.3))


def test_smooth_rate_median_of_eligible_neighbours() -> None:
    rate = np.full((5, 5), 2.0)
    rate[2, 2] = 50.0  # isolated outlier
    rate[0, 0] = 1000.0  # not eligible: must not leak into the median
    eligible = np.ones(rate.shape, dtype=bool)
    eligible[0, 0] = False
    smoothed = smooth_rate(rate, eligible, 1)
    assert smoothed[2, 2] == pytest.approx(2.0)
    assert smoothed[1, 1] == pytest.approx(2.0)
    assert np.isnan(smoothed[0, 0])
    assert np.array_equal(smooth_rate(rate, eligible, 0), np.where(eligible, rate, np.nan), equal_nan=True)


def test_merge_small_regions_to_neighbour_majority() -> None:
    group = np.ones((6, 6), dtype=np.int8)
    group[:, 3:] = 3
    group[1, 1] = 2  # one-pixel island inside G1
    group[4, 4] = 1  # one-pixel island inside G3
    group[0, 5] = 0  # outside the mask stays 0
    merged = merge_small_regions(group, 4)
    expected = np.ones((6, 6), dtype=np.int8)
    expected[:, 3:] = 3
    expected[0, 5] = 0
    assert merged.tolist() == expected.tolist()
    assert merge_small_regions(group, 0).tolist() == group.tolist()


def test_assign_regimes_spatial_strata_reduce_regions() -> None:
    rng = np.random.default_rng(0)
    # Three bands with rates 1, 6 and 20 per year plus pixel noise.
    rate = np.repeat([1.0, 6.0, 20.0], 10)[None, :].repeat(20, axis=0)
    rate = rate + rng.normal(0, 3, rate.shape)
    ones = np.ones(rate.shape)
    mask = np.ones(rate.shape, dtype=bool)
    raw, raw_summary, _ = assign_regimes(rate, ones, mask)
    strata, summary, _ = assign_regimes(rate, ones, mask, smoothing_radius=2, min_region_pixels=20)
    raw_regions = sum(g['regions'] for g in raw_summary['groups'].values())
    regions = sum(g['regions'] for g in summary['groups'].values())
    assert regions < raw_regions and regions <= 6
    assert summary['smoothing_radius_pixels'] == 2
    # Bands recovered: the left band is G1, the right band G3.
    assert np.mean(strata[:, :8] == 1) > 0.9 and np.mean(strata[:, -8:] == 3) > 0.9


def test_e1_selection_prefers_smallest_gap_within_tolerance() -> None:
    records = [
        {'name': 'best', 'validation_gain': 0.12, 'train_gain': 0.31},
        {'name': 'stable', 'validation_gain': 0.105, 'train_gain': 0.12},
        {'name': 'poor', 'validation_gain': 0.05, 'train_gain': 0.05},
    ]
    assert _select_winner(records, {})['name'] == 'best'
    assert _select_winner(records, {'tolerance': 0.02})['name'] == 'stable'
    assert _select_winner(records, {'tolerance': 0.1})['name'] == 'poor'
    per_model = {'tolerance': {'trf': 0.0, 'lstm': 0.02}}
    assert _select_winner(records, per_model, 'trf')['name'] == 'best'
    assert _select_winner(records, per_model, 'lstm')['name'] == 'stable'
    with pytest.raises(KeyError):
        _select_winner(records, per_model, 'constant')
    with pytest.raises(ValueError):
        _select_winner(records, {'tolerance': -1})


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def test_e2_regimes_common_origins_and_e4(slope_project: Path, tmp_path: Path) -> None:
    base = project_config(slope_project, 'slope_dataset', 'trf')
    base.pop('_config_path')
    base['plotting']['enabled'] = False
    base.setdefault('explainability', {})['enabled'] = False
    (tmp_path / 'map.yaml').write_text(yaml.safe_dump(base))
    plan_path = tmp_path / 'plan.yaml'
    plan_path.write_text(
        yaml.safe_dump(
            {
                'name': 'regimes',
                'base_config': 'map.yaml',
                'dataset': 'slope_dataset',
                'models': ['trf'],
                'regimes': {'min_valid_fraction': 0.8, 'smoothing_radius_m': 0},
                'e1_model_optimisation': {
                    'horizon': 3,
                    'search': {'trf': {'look_back': [1], 'max_depth': [3]}},
                },
                'e2_benchmark': {
                    'horizon': 3,
                    'common_origins': True,
                    'baselines': {'linear_trend': {'window': 4}},
                    'exploratory_horizon': 5,
                },
                'e3_uncertainty': {
                    'interval_levels': [0.5, 0.9],
                    'calibration': 'test',
                    'figure': {'history': 4},
                    'anomaly': {'lead': [1, 3], 'false_positive_rate': 0.1, 'scale': 'mad'},
                },
                'e4_added_value': {
                    'references': ['constant', 'linear_trend'],
                    'colour_limits': [-1, 1],
                },
            }
        )
    )
    run_experiments(load_plan(plan_path), ('e1', 'e2', 'e3', 'e4'))
    output = slope_project / 'results' / 'experiments' / 'regimes'

    summary = json.loads((output / 'regimes' / 'regimes.json').read_text())
    assert set(summary['groups']) == {'G1', 'G2', 'G3'}
    assert summary['eligible_pixels'] == 19  # 20 pixels, one outside the mask
    with rasterio.open(output / 'regimes' / 'regimes.tif') as source:
        group = source.read(1)
    assert group[0, 0] == 0 and set(np.unique(group[group > 0])) == {1, 2, 3}
    assert (output / 'regimes' / 'regimes.png').is_file()

    benchmark = _rows(output / 'e2_benchmark' / 'benchmark.csv')
    assert {row['regime'] for row in benchmark} == {'all', 'G1', 'G2', 'G3'}
    assert {row['model'] for row in benchmark} == {'constant', 'trf', 'linear_trend'}
    for evaluation in ('test', 'monitoring'):
        own = [r for r in benchmark if r['evaluation'] == evaluation]
        # Common origins: every lead scored on the same rows.
        counts = {r['valid_count'] for r in own if r['regime'] == 'all'}
        assert len(counts) == 1 and counts != {'0'}
        for lead in ('1', '2', '3'):
            by_regime = {
                r['regime']: int(r['valid_count'])
                for r in own
                if r['lead'] == lead and r['model'] == 'constant'
            }
            assert by_regime['all'] == by_regime['G1'] + by_regime['G2'] + by_regime['G3']
        trend = [r for r in own if r['model'] == 'linear_trend']
        assert all(float(r['gain_vs_trend']) == pytest.approx(0.0) for r in trend)
    assert (output / 'e2_benchmark' / 'mae_by_regime.png').is_file()

    # Exploratory pass: own folder, leads 1..5, every observed row per lead;
    # the main benchmark keeps leads 1..3.
    exploratory = _rows(output / 'e2_benchmark' / 'exploratory_h5' / 'benchmark.csv')
    assert {r['lead'] for r in exploratory} == {'1', '2', '3', '4', '5'}
    assert {r['lead'] for r in benchmark} == {'1', '2', '3'}
    test_counts = [
        int(r['valid_count'])
        for r in exploratory
        if r['evaluation'] == 'test' and r['regime'] == 'all' and r['model'] == 'constant'
    ]
    assert test_counts[0] > test_counts[-1]  # no common origins: fewer rows at longer leads

    # E3: offsets per regime and lead from the test split, evaluated on
    # monitoring only; nested levels give nested intervals.
    offsets = _rows(output / 'e3_uncertainty' / 'interval_offsets.csv')
    assert {r['regime'] for r in offsets} == {'all', 'G1', 'G2', 'G3'}
    assert {r['calibration'] for r in offsets} == {'test'}
    width = {
        (r['model'], r['regime'], r['lead'], r['nominal_level']): float(r['width'])
        for r in offsets
        if int(r['residuals'])
    }
    for (model, regime, lead, level), value in width.items():
        if level == '0.5':
            assert value <= width[(model, regime, lead, '0.9')]
    intervals = _rows(output / 'e3_uncertainty' / 'intervals.csv')
    assert {r['evaluation'] for r in intervals} == {'monitoring'}
    assert {r['regime'] for r in intervals} == {'all', 'G1', 'G2', 'G3'}
    assert {r['model'] for r in intervals} == {'constant', 'trf'}
    for name in ('reliability.png', 'interval_width.png', 'forecast_intervals.png'):
        assert (output / 'e3_uncertainty' / name).is_file()

    anomalies = _rows(output / 'e3_uncertainty' / 'anomalous_fraction.csv')
    assert {r['area'] for r in anomalies} == {'all', 'G1', 'G2', 'G3'}
    assert {r['segment'] for r in anomalies} == {'test', 'monitoring'}
    assert {r['lead'] for r in anomalies} == {'1', '3'}
    assert all(0.0 <= float(r['fraction']) <= 1.0 for r in anomalies)
    thresholds = _rows(output / 'e3_uncertainty' / 'anomaly_thresholds_lead3.csv')
    assert {r['regime'] for r in thresholds} == {'all', 'G1', 'G2', 'G3'}
    assert {r['scale'] for r in thresholds} == {'mad'}
    for row in thresholds:  # one |z| threshold per model; sigma > 0
        assert float(row['z_threshold']) > 0 and float(row['sigma']) > 0
        flagged = float(row['calibration_flag_rate']) if row['calibration_flag_rate'] else None
        if row['regime'] == 'all' and flagged is not None:
            assert flagged <= 0.15  # ~ false-positive rate 0.1 (19 pixels: coarse quantile)
    for name in ('anomalous_fraction_lead1.png', 'anomalous_fraction_lead3.png', 'anomalous_fraction_leads.png'):
        assert (output / 'e3_uncertainty' / name).is_file()

    gain = _rows(output / 'e4_added_value' / 'gain.csv')
    assert {(r['model'], r['reference']) for r in gain} == {
        ('trf', 'constant'),
        ('trf', 'linear_trend'),
    }
    assert {r['regime'] for r in gain} == {'G1', 'G2', 'G3'}
    mae = {
        (r['evaluation'], r['regime'], r['lead'], r['model']): float(r['mae'])
        for r in benchmark
    }
    for row in gain:
        expected = 1 - (
            mae[(row['evaluation'], row['regime'], row['lead'], 'trf')]
            / mae[(row['evaluation'], row['regime'], row['lead'], row['reference'])]
        )
        assert float(row['gain']) == pytest.approx(expected)
    assert (output / 'e4_added_value' / 'gain_heatmaps_test.png').is_file()
