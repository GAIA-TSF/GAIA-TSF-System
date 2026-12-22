"""Research experiments E1-E3 end to end on the synthetic slope fixture."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from conftest import project_config
from subsystems.map.pipelines.experiment_pipeline import (
    _TargetStack,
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


def test_experiments_e1_to_e3(slope_project: Path, tmp_path: Path) -> None:
    pytest.importorskip('torch')
    base = project_config(slope_project, 'slope_dataset', 'trf')
    base.pop('_config_path')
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
        )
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
    assert (output / 'e1_model_optimisation' / 'best_config.yaml').is_file()

    # Rerunning E1 resumes from the journal instead of refitting.
    journal = output / 'e1_model_optimisation' / 'candidates.jsonl'
    before = journal.read_text()
    run_experiments(plan, ('e1',))
    assert journal.read_text() == before

    trained = json.loads(
        (
            slope_project / 'results/models/synthetic_e2_trf/experiment.json'
        ).read_text()
    )
    assert trained['look_back'] == best['best']['trf']['params']['look_back']
    benchmark = _rows(output / 'e2_benchmark' / 'benchmark.csv')
    for evaluation in ('test', 'monitoring'):
        rows = [row for row in benchmark if row['evaluation'] == evaluation]
        assert {row['model'] for row in rows} == {
            'constant',
            'trf',
            'lstm',
            'trailing_mean',
            'linear_trend',
        }
        for lead in ('1', '2', '3'):  # identical rows for every model
            counts = {row['valid_count'] for row in rows if row['lead'] == lead}
            assert len(counts) == 1 and counts != {'0'}

    intervals = _rows(output / 'e3_uncertainty' / 'intervals.csv')
    assert len(intervals) == 2 * 3 * 3 * 2  # evaluations x models x leads x levels
    for row in intervals:
        if row['interval_width']:
            assert float(row['interval_width']) >= 0
    widths = {
        (row['evaluation'], row['model'], row['lead'], row['nominal_level']): float(
            row['interval_width']
        )
        for row in intervals
        if row['interval_width']
    }
    for (evaluation, model, lead, level), width in widths.items():
        if level == '0.5':
            assert width <= widths[(evaluation, model, lead, '0.9')]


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
        slope_project
        / 'results/experiments/separate/e1_model_optimisation/best.json'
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
