"""Research experiments E1-E3 end to end on the synthetic slope fixture."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from conftest import DATES, project_config
from subsystems.map.pipelines.experiment_pipeline import (
    _TargetStack,
    alert_metrics,
    baseline_forecasts,
    load_plan,
    run_experiments,
)
from subsystems.map.plugins.models.trf import TemporalRandomForestModel


def test_trf_look_back_flattens_windows() -> None:
    rng = np.random.default_rng(0)
    windows = rng.normal(size=(50, 3, 2))
    targets = rng.normal(size=(50, 2))
    model = TemporalRandomForestModel({'n_estimators': 5, 'look_back': 3}, horizon=2)
    assert model.look_back() == 3
    model.train(windows, targets)
    assert model.predict(windows).shape == (50, 2)
    assert TemporalRandomForestModel({'n_estimators': 5}).look_back() is None
    with pytest.raises(ValueError):
        TemporalRandomForestModel({'look_back': 0})


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def _write_plan(slope_project: Path, tmp_path: Path, plan: dict) -> Path:
    base = project_config(slope_project, 'slope_dataset', 'trf')
    base.pop('_config_path')
<<<<<<< HEAD
    base['plotting']['enabled'] = False
    base.setdefault('explainability', {})['enabled'] = False
    (tmp_path / 'map.yaml').write_text(yaml.safe_dump(base))
    plan_path = tmp_path / 'plan.yaml'
    plan_path.write_text(
        yaml.safe_dump(
            {
                'name': 'synthetic',
                'base_config': 'map.yaml',
                'dataset': 'slope_dataset',
                'models': ['trf', 'lstm'],
                'e1_model_optimisation': {
                    'horizon': 3,
                    'search': {
                        'trf': {'look_back': [1, 3], 'max_depth': [2, None]},
                        'lstm': {'look_back': [1, 3], 'hidden_size': [2, 4]},
                    },
                    'fixed': {
                        'lstm': {
                            'training.epochs': 4,
                            'training.early_stopping_patience': 1,
                        }
                    },
                    'complexity_axis': {'trf': 'max_depth', 'lstm': 'hidden_size'},
                    'early_stopping_holdout': {'fraction': 0.25, 'block_pixels': 2},
                },
                'e2_benchmark': {
                    'horizon': 3,
                    'baselines': {
                        'trailing_mean': {'window': 3},
                        'linear_trend': {'window': 4},
                    },
                },
                'e3_uncertainty': {'interval_levels': [0.5, 0.9]},
            }
=======
    (tmp_path / 'map.yaml').write_text(yaml.safe_dump(base))
    path = tmp_path / 'plan.yaml'
    path.write_text(yaml.safe_dump({'base_config': 'map.yaml', **plan}))
    return path


def _sectors_csv(path: Path, dates: list[str], severity: list[int]) -> None:
    """A minimal ALE ``sectors.csv`` (one 'tsf' sector)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        'date,sector_id,level,severity,valid_pixels,pixels_no_data,'
        'pixels_severity_0,pixels_severity_1,pixels_severity_2,pixels_severity_3,'
        'coherent_pixels_ge_1,coherent_pixels_ge_2,coherent_pixels_ge_3'
    ]
    for day, level in zip(dates, severity):
        counts = [10 if level == k else 0 for k in range(4)]
        coherent = [5 if level >= k else 0 for k in (1, 2, 3)]
        lines.append(
            ','.join(map(str, [day, 'tsf', level, level, 10, 0, *counts, *coherent]))
>>>>>>> b3828fa28d79a7cfa55b729eea261d8106f3a6c2
        )
    path.write_text('\n'.join(lines) + '\n')


def test_experiments_e1_to_e4(slope_project: Path, tmp_path: Path) -> None:
    pytest.importorskip('torch')
    plan_path = _write_plan(
        slope_project,
        tmp_path,
        {
            'name': 'synthetic',
            'dataset': 'slope_dataset',
            'models': ['trf', 'lstm'],
            'overrides': {
                'datasets.slope_dataset.split.temporal_assignment': 'target',
                'datasets.slope_dataset.origin_relative_features': [
                    'cumulative_los_current'
                ],
            },
            'e1_model_optimisation': {
                'horizon': 3,
                'search': {
                    'trf': {'look_back': [1, 3], 'max_depth': [2, None]},
                    'lstm': {'look_back': [1, 3], 'hidden_size': [2, 4]},
                },
                'fixed': {
                    'lstm': {
                        'training.epochs': 4,
                        'training.early_stopping_patience': 1,
                    }
                },
                'complexity_axis': {'trf': 'max_depth', 'lstm': 'hidden_size'},
            },
            'e2_benchmark': {
                'horizons': [1, 3],
                'evaluations': ['test', 'monitoring'],
                'baselines': {
                    'trailing_mean': {'window': 3},
                    'linear_trend': {'window': 4},
                },
            },
            'e3_uncertainty': {'interval_levels': [0.5, 0.9]},
            'e4_early_warning': {
                'lead': 3,
                'calibration_roles': ['validation', 'test'],
                'site': {'site_id': 'synthetic', 'failure_date': DATES[36]},
                'threshold_calibration': {'direction': 'negative', 'exceedance': 0.1},
                'alert': {'level': 2, 'sustained': 2, 'warning_window_days': 30},
            },
        },
    )
    plan = load_plan(plan_path)
    run_experiments(plan)
    output = slope_project / 'results' / 'experiments' / 'synthetic'

    summary = _rows(output / 'e1_model_optimisation' / 'summary.csv')
    assert len(summary) == 2 * 2 * 2  # models x grid
    # Common samples: the persistence score is identical for every candidate.
    assert len({row['constant_validation_mae'] for row in summary}) == 1
    for row in summary:
        assert float(row['validation_gain']) <= 1.0
    lstm_epochs = [float(r['epochs_run']) for r in summary if r['model'] == 'lstm']
    assert max(lstm_epochs) <= 4
    best = json.loads((output / 'e1_model_optimisation' / 'best.json').read_text())
    assert set(best['best']) == {'trf', 'lstm'}
    best_gain = max(
        float(r['validation_gain']) for r in summary if r['model'] == 'trf'
    )
    assert best['best']['trf']['validation_gain'] == pytest.approx(best_gain)
    assert best['best']['lstm']['params']['training.early_stopping_patience'] == 1
    assert best['early_stopping_holdout'] == {'fraction': 0.25, 'block_pixels': 2}
    journal_records = [
        json.loads(line)
        for line in (output / 'e1_model_optimisation' / 'candidates.jsonl')
        .read_text()
        .splitlines()
    ]
    for record in journal_records:
        if record['model'] == 'lstm':  # early stopping on held-out pixel blocks
            assert record['early_stopping']['block_pixels'] == 2
            assert record['key'].endswith('|stop=blocks:0.25:2')
        else:  # TRF does not stop early: fits the whole window, key unchanged
            assert record['early_stopping'] is None
            assert '|stop=' not in record['key']
    for name in ('gain_vs_look_back.png', 'gain_vs_complexity.png'):
        assert (output / 'e1_model_optimisation' / name).is_file()

    # Rerunning E1 resumes from the journal instead of refitting.
    journal = output / 'e1_model_optimisation' / 'candidates.jsonl'
    before = journal.read_text()
    run_experiments(plan, ('e1',))
    assert journal.read_text() == before

    trained = json.loads(
        (
            slope_project / 'results/models/synthetic_e2_trf_h03/experiment.json'
        ).read_text()
    )
    assert trained['look_back'] == best['best']['trf']['params']['look_back']
    assert trained['temporal_assignment'] == 'target'
    # No leakage: training targets end before validation targets start, and
    # validation before test.
    ranges = trained['split_date_ranges']
    assert (
        ranges['train']['target_end_date'] < ranges['validation']['target_start_date']
    )
    assert ranges['validation']['target_end_date'] < ranges['test']['target_start_date']

    runs = _rows(output / 'e2_benchmark' / 'runs.csv')
    assert [row['run_id'] for row in runs] == [
        'E2-C-H03',
        'E2-T-H01',
        'E2-T-H03',
        'E2-L-H01',
        'E2-L-H03',
    ]
    benchmark = _rows(output / 'e2_benchmark' / 'benchmark.csv')
    for evaluation in ('test', 'monitoring'):
        rows = [row for row in benchmark if row['evaluation'] == evaluation]
        curve = [row for row in rows if row['comparison'] == 'lead_curve']
        assert {row['model'] for row in curve} == {
            'constant',
            'trf',
            'lstm',
            'trailing_mean',
            'linear_trend',
        }
        for lead in ('1', '2', '3'):  # identical rows for every model and run
            counts = {row['valid_count'] for row in rows if row['lead'] == lead}
            assert len(counts) == 1 and counts != {'0'}
        specific = [row for row in rows if row['comparison'] == 'horizon_specific']
        assert {(row['run_id'], row['lead']) for row in specific} == {
            ('E2-T-H01', '1'),
            ('E2-L-H01', '1'),
        }
    test_rows = [r for r in benchmark if r['evaluation'] == 'test']
    for row in test_rows:
        if row['model'] == 'constant':
            assert float(row['fss']) == pytest.approx(0.0)
        # Every lead is scored on the whole test block (target-date split).
        assert row['target_date_count'] == test_rows[0]['target_date_count']
        assert float(row['duration_days_mean']) == pytest.approx(12 * int(row['lead']))
    assert (output / 'e2_benchmark' / 'mae_fss_by_lead_test.png').is_file()
    table = _rows(output / 'e2_benchmark' / 'results_table.csv')
    assert {'trf_mae', 'lstm_fss', 'constant_mae', 'trf_h01_mae'} <= set(table[0])

    intervals = _rows(output / 'e3_uncertainty' / 'intervals.csv')
    # (constant + 2 models at h3) x 3 leads + 2 models at h1 x 1 lead, x levels x sets
    assert len(intervals) == (3 * 3 + 2) * 2 * 2
    widths = {
        (r['evaluation'], r['run_id'], r['lead'], r['nominal_level']): float(r['mpiw'])
        for r in intervals
        if r['mpiw']
    }
    for (evaluation, run, lead, level), width in widths.items():
        assert width >= 0
        if level == '0.5':
            assert width <= widths[(evaluation, run, lead, '0.9')]
    assert (output / 'e3_uncertainty' / 'picp_mpiw_by_lead_test.png').is_file()

    calibration = json.loads(
        (output / 'e4_early_warning' / 'calibration.json').read_text()
    )
    assert set(calibration['models']) == {'constant', 'trf', 'lstm'}
    for entry in calibration['models'].values():
        assert entry['sigma'] > 0 and entry['zscore_threshold'] > 0
    assert calibration['models']['trf']['run_id'] == 'E2-T-H03'
    scores = np.load(output / 'e4_early_warning' / 'scores_trf.npz')
    assert set(scores['lead']) == {3}
    assert min(scores['forecast_origin_date']) >= DATES[28]  # frozen, monitoring only
    assert not (output / 'e4_early_warning' / 'evaluation.csv').exists()

    # ALE outputs (here a stand-in sectors.csv) are read back and evaluated.
    days = list(DATES[28:])
    severity = [0] * len(days)
    severity[2:4] = [2, 2]  # false alert, well before the failure
    severity[6:8] = [2, 3]  # warning inside the 30-day window
    for model in ('constant', 'trf', 'lstm'):
        _sectors_csv(
            output / 'e4_early_warning/ale' / model / 'run/three_level/sectors.csv',
            days,
            severity,
        )
    run_experiments(plan, ('e4',))
    evaluation = _rows(output / 'e4_early_warning' / 'evaluation.csv')
    assert {row['model'] for row in evaluation} == {'constant', 'trf', 'lstm'}
    row = evaluation[0]
    assert row['first_sustained_alert'] == DATES[31]
    assert row['first_warning'] == DATES[35]
    assert float(row['warning_lead_time_days']) == 12
    assert row['false_alert_episodes'] == '1'
    assert (output / 'e4_early_warning' / 'sequential_replay.png').is_file()


def test_e1_models_run_separately_keep_both_optima(
    slope_project: Path, tmp_path: Path
) -> None:
    pytest.importorskip('torch')
    base = project_config(slope_project, 'slope_dataset', 'trf')
    base.pop('_config_path')
    base['plotting']['enabled'] = False
    (tmp_path / 'map.yaml').write_text(yaml.safe_dump(base))
    plan_path = tmp_path / 'plan.yaml'
    plan_path.write_text(
        yaml.safe_dump(
            {
                'name': 'separate',
                'base_config': 'map.yaml',
                'dataset': 'slope_dataset',
                'e1_model_optimisation': {
                    'horizon': 3,
                    'search': {
                        'trf': {'look_back': [1, 3], 'max_depth': [2]},
                        'lstm': {'look_back': [1, 3], 'hidden_size': [2]},
                    },
                },
            }
        )
    )
    plan = load_plan(plan_path)
    best_path = (
        slope_project / 'results/experiments/separate/e1_model_optimisation/best.json'
    )
    run_experiments({**plan, 'models': ['trf']}, ('e1',))
    assert set(json.loads(best_path.read_text())['best']) == {'trf'}
    run_experiments({**plan, 'models': ['lstm']}, ('e1',))
    assert set(json.loads(best_path.read_text())['best']) == {'trf', 'lstm'}


def test_baseline_forecasts_mean_and_trend() -> None:
    # One pixel, 12-day spacing, y = 2 * index with one gap.
    dates = tuple(f'2020-01-{day:02d}' for day in (1, 13, 25)) + (
        '2020-02-06',
        '2020-02-18',
    )
    values = np.array([0.0, 2.0, np.nan, 6.0, 8.0])[:, None, None]
    target = _TargetStack(values, dates)
    series = np.array([0, 0, 0])
    origin = np.array(['2020-02-06', '2020-02-06', '2020-01-01'])
    future = np.array(['2020-02-18', '2020-03-01', '2020-01-13'])
    mean = baseline_forecasts(target, series, origin, future, 'trailing_mean', 3)
    np.testing.assert_allclose(mean[:2], [4.0, 4.0])  # mean of 2, (gap), 6
    assert mean[2] == 0.0  # only one valid value before the series start
    trend = baseline_forecasts(target, series, origin, future, 'linear_trend', 4)
    np.testing.assert_allclose(trend[:2], [8.0, 10.0])  # exact line, by date
    assert np.isnan(trend[2])  # a trend needs two valid values
    with pytest.raises(ValueError):
        baseline_forecasts(target, series, origin, future, 'linear_trend', 1)


<<<<<<< HEAD
def test_e2_selected_settings_override_e1_winner(
    slope_project: Path, tmp_path: Path
) -> None:
    base = project_config(slope_project, 'slope_dataset', 'trf')
    base.pop('_config_path')
    base['plotting']['enabled'] = False
    base.setdefault('explainability', {})['enabled'] = False
    (tmp_path / 'map.yaml').write_text(yaml.safe_dump(base))
    plan_path = tmp_path / 'plan.yaml'
    plan_path.write_text(
        yaml.safe_dump(
            {
                'name': 'selected',
                'base_config': 'map.yaml',
                'dataset': 'slope_dataset',
                'models': ['trf'],
                'e1_model_optimisation': {
                    'horizon': 1,
                    'search': {'trf': {'look_back': [1, 3], 'max_depth': [2, 4]}},
                    'fixed': {'trf': {'min_samples_leaf': 3}},
                },
                'e2_benchmark': {
                    'horizon': 1,
                    'selected': {'trf': {'look_back': 2, 'max_depth': 3}},
                },
            }
        )
    )
    plan = load_plan(plan_path)
    run_experiments(plan, ('e1',))
    output = slope_project / 'results' / 'experiments' / 'selected'
    best_path = output / 'e1_model_optimisation' / 'best.json'
    best_before = best_path.read_text()
    run_experiments(plan, ('e2',))

    assert best_path.read_text() == best_before  # E1 results untouched
    trained = json.loads(
        (slope_project / 'results/models/selected_e2_trf/experiment.json').read_text()
    )
    assert trained['look_back'] == 2
    used = json.loads((output / 'e2_benchmark' / 'settings.json').read_text())
    assert used['trf'] == {
        'source': 'e2_benchmark.selected',
        'params': {'min_samples_leaf': 3, 'look_back': 2, 'max_depth': 3},
    }
=======
def test_alert_metrics_failure_and_no_failure_sites() -> None:
    dates = np.array(
        [f'2018-01-{day:02d}' for day in (1, 13, 25)]
        + ['2018-02-06', '2018-02-18', '2018-03-02']
    )
    zeros = np.zeros(dates.size, dtype=int)
    series = {
        'dates': dates,
        'severity': np.array([2, 0, 2, 2, 2, 0]),
        **{f'pixels_ge_{k}': np.full(dates.size, 10) for k in (1, 2, 3)},
        **{f'coherent_ge_{k}': np.full(dates.size, 5) for k in (1, 2, 3)},
    }
    failed = alert_metrics(
        series, window=('2018-01-01', '2018-04-01'), failure_date='2018-03-09'
    )
    assert failed['first_alert'] == '2018-01-01'  # a single date is not sustained
    assert failed['first_sustained_alert'] == '2018-02-06'  # confirmed, 2nd date
    assert failed['warning_lead_time_days'] == 31
    assert failed['detection'] == 'detected'
    assert failed['false_alert_episodes'] == 0
    assert failed['alert_duration_days_mean'] == 24 + 12
    assert failed['spatial_coherence'] == 0.5
    stable = alert_metrics(
        series, window=('2018-01-01', '2018-04-01'), failure_date=None
    )
    # The window end is inclusive: an alert on the last date still counts.
    last = alert_metrics(
        {**series, 'severity': np.array([0, 0, 0, 0, 2, 2])},
        window=('2018-01-01', '2018-03-02'),
        failure_date=None,
    )
    assert last['first_sustained_alert'] == '2018-03-02'
    assert stable['detection'] == 'not_applicable'
    assert stable['false_alert_episodes'] == 1
    quiet = alert_metrics(
        {**series, 'severity': zeros},
        window=('2018-01-01', '2018-04-01'),
        failure_date='2018-03-09',
    )
    assert quiet['detection'] == 'missed' and quiet['warning_lead_time_days'] is None
>>>>>>> b3828fa28d79a7cfa55b729eea261d8106f3a6c2
