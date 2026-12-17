"""Research experiments E1-E4 on one KV dataset, driven by an experiment plan.

Phase A, calibration period (normal deformation):

E1 model optimisation (RQ2 look-back, RQ4 complexity)
    Every candidate of the full ``search.<model>`` grid is fitted on the
    temporal train split and scored on the validation split (test unseen),
    or on expanding-window folds. By default all candidates use the same
    (origin, pixel) rows: those valid for the longest look-back. The score is
    the mean over leads of the Forecast Skill Score ``FSS = 1 - MAE_model /
    MAE_persistence``; train minus validation FSS is the generalisation gap.
    The highest mean validation FSS per model is the optimised setting.

E2 forecasting benchmark (RQ1 model, RQ3 horizon)
    Persistence once at the longest horizon and every E1-optimised model at
    every horizon (direct multi-step). Optional untrained statistical
    baselines (trailing mean, linear trend). MAE, RMSE, bias and FSS per lead
    on identical rows of the held-out test split: every lead of the
    longest-horizon models (error growth), and each shorter-horizon model at
    its own horizon. Durations are measured from the acquisition dates.

E3 forecasting uncertainty (RQ6)
    Per-lead intervals from validation residual quantiles, scored on the E2
    test rows: PICP, MPIW, coverage deviation, interval score, bias and
    residual temporal variability. No additional training.

Phase B, monitoring period:

E4 early-warning benchmark (RQ7)
    Frozen E2 models replay the monitoring period at one lead. MAP writes
    standardised residuals ``z = (e - mu_h) / sigma_h`` (calibration
    statistics), a model-specific L1 threshold calibrated to a common
    false-alert rate on normal residuals, and one ALE configuration per model.
    ALE's three-level engine (run separately) issues the alerts; MAP reads
    them back for first sustained alert, warning lead time, false-alert
    burden, alert duration and spatial coherence.
"""

from __future__ import annotations

import copy
import csv
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from subsystems.map.core.registry import MODEL_REGISTRY
from subsystems.map.dataset import ForecastSamples, rolling_origin_folds
from subsystems.map.pipelines.inference_pipeline import run_inference
from subsystems.map.pipelines.learning_pipeline import (
    LearningPipeline,
    load_kv_features,
    predict_values,
    run_learning,
)
from subsystems.map.pipelines.tuning_pipeline import (
    TuningPipeline,
    apply_params,
    candidate_grid,
)
from subsystems.map.utils.config_loader import MapContext, load_config
from subsystems.map.utils.forecasts import (
    error_metrics,
    interval_metrics,
    lead_metrics,
    read_table,
    row_keys,
    write_json,
)

LOGGER = logging.getLogger(__name__)
LEARNED = ('trf', 'lstm')
BASELINES = ('trailing_mean', 'linear_trend')
STAGES = ('e1', 'e2', 'e3', 'e4')


# --- plan ---------------------------------------------------------------------


def load_plan(path: str | Path) -> dict[str, Any]:
    """Read an experiment plan; ``base_config`` is relative to the plan file."""
    plan_path = Path(path).expanduser().resolve()
    plan = yaml.safe_load(plan_path.read_text(encoding='utf-8'))
    if not isinstance(plan, dict):
        raise ValueError('The experiment plan must be a YAML mapping.')
    for key in ('name', 'base_config', 'dataset'):
        if not plan.get(key):
            raise KeyError(f'Experiment plan requires {key!r}.')
    models = list(plan.get('models') or LEARNED)
    unknown = [model for model in models if model not in LEARNED]
    if unknown:
        raise ValueError(f'Plan models must be among {LEARNED}, not {unknown}.')
    plan['models'] = models
    plan['_plan_dir'] = str(plan_path.parent)
    base = Path(str(plan['base_config'])).expanduser()
    plan['base_config'] = str(base if base.is_absolute() else plan_path.parent / base)
    return plan


def stage_config(
    plan: dict[str, Any],
    stage: str,
    model: str,
    horizon: int,
    tag: str | None = None,
) -> dict[str, Any]:
    """MAP configuration for one stage and model; artefacts are namespaced
    ``<plan>_<stage>_<model>[_<tag>]``."""
    config = load_config(
        plan['base_config'],
        plan['dataset'],
        model,
        f'{plan["name"]}_{stage}_{model}' + (f'_{tag}' if tag else ''),
    )
    config['forecast']['horizon'] = int(horizon)
    for key, value in (plan.get('overrides') or {}).items():
        config = apply_params(config, {key: value})
    return config


def output_dir(plan: dict[str, Any]) -> Path:
    """``<experiment_dir>/results/experiments/<plan name>``."""
    ctx = MapContext.from_config(stage_config(plan, 'e1', 'constant', 1))
    return ctx.results_dir / 'experiments' / str(plan['name'])


# --- E1: model optimisation ------------------------------------------------------


def e1_candidates(spec: dict[str, Any], model_name: str) -> list[dict[str, Any]]:
    """Full grid of ``search.<model>``; every candidate needs a look_back."""
    space = (spec.get('search') or {}).get(model_name)
    if not space or 'look_back' not in space:
        raise KeyError(f'e1_model_optimisation.search.{model_name} needs look_back.')
    return candidate_grid(space, limit=10**9, seed=0)


def run_e1(plan: dict[str, Any]) -> dict[str, Any]:
    """Fit every grid candidate; select the highest mean validation skill.

    ``validation: split`` fits once on the configured temporal train split and
    scores the validation split (the test split stays unseen). ``validation:
    folds`` scores expanding-window folds of train + validation instead.
    Skill per lead is ``1 - MAE_model / MAE_constant`` on identical rows; a
    candidate's score is the mean over leads (and folds).
    """
    import subsystems.map.plugins.models  # noqa: F401

    spec = plan['e1_model_optimisation']
    horizon = int(spec['horizon'])
    mode = str(spec.get('validation', 'split'))
    if mode not in ('split', 'folds'):
        raise ValueError('e1_model_optimisation.validation must be split or folds.')
    fold_count = int(spec.get('folds', 3))
    common = bool(spec.get('common_samples', True))
    output = output_dir(plan) / 'e1_model_optimisation'
    output.mkdir(parents=True, exist_ok=True)
    journal = output / 'candidates.jsonl'
    done = _read_journal(journal)
    grids = {model: e1_candidates(spec, model) for model in plan['models']}
    look_backs = sorted(
        {int(params['look_back']) for grid in grids.values() for params in grid}
    )

    learning = LearningPipeline(stage_config(plan, 'e1', 'constant', horizon))
    loaded, windows, reference_mask, _ = learning.load_reference()
    pairs: dict[int, list[tuple[ForecastSamples, ForecastSamples]]] = {}
    for look_back in look_backs:
        samples, splits, _ = learning.build_splits(
            loaded, reference_mask, windows, look_back
        )
        if mode == 'split':
            pairs[look_back] = [(splits.train, splits.validation)]
        else:
            pairs[look_back] = TuningPipeline._without_test(samples, splits.test)
    if common:
        # Rows valid for the longest look-back, so look-backs differ only in
        # the history they see, not in the samples they are fitted and scored on.
        longest = pairs[look_backs[-1]]
        if mode == 'split':
            shared = [_sample_keys(subset) for subset in longest[0]]
            pairs = {
                lb: [
                    tuple(
                        subset.subset(np.isin(_sample_keys(subset), keys))
                        for subset, keys in zip(pair[0], shared)
                    )
                ]
                for lb, pair in pairs.items()
            }
        else:
            keys = _sample_keys(longest)
            pairs = {
                lb: s.subset(np.isin(_sample_keys(s), keys)) for lb, s in pairs.items()
            }
    if mode == 'folds':
        pairs = {lb: rolling_origin_folds(s, fold_count) for lb, s in pairs.items()}
    for look_back, folds in pairs.items():
        fit, validation = folds[-1]
        LOGGER.info(
            'E1 look_back=%d: %d fit origins (%d rows), %d validation origins',
            look_back,
            np.unique(fit.origin_indices).size,
            fit.origin_indices.size,
            np.unique(validation.origin_indices).size,
        )

    for model_name in plan['models']:
        ctx = MapContext.from_config(stage_config(plan, 'e1', model_name, horizon))
        fixed = (spec.get('fixed') or {}).get(model_name) or {}
        grid = grids[model_name]
        for number, params in enumerate(grid, 1):
            key = f'{model_name}|{json.dumps(params, sort_keys=True)}'
            if key in done:
                continue
            look_back = int(params['look_back'])
            model_config = apply_params(apply_params(ctx.model_config, fixed), params)
            rows, epochs = [], []
            for fold, (fit, validation) in enumerate(pairs[look_back], 1):
                model = MODEL_REGISTRY[model_name](model_config, horizon)
                model.set_random_seed(ctx.seed)
                model.set_validation_data(validation.features, validation.changes)
                model.train(fit.features, fit.changes)
                epochs.append(
                    {
                        'epochs_run': len(getattr(model, 'training_history', [])),
                        'best_epoch': getattr(model, 'best_epoch', None),
                    }
                )
                for split, subset in (('train', fit), ('validation', validation)):
                    for row in lead_metrics(subset, predict_values(model, subset)):
                        rows.append(
                            {
                                'fold': fold,
                                'split': split,
                                'lead': row['lead'],
                                'mae': row['mae'],
                                'constant_mae': row['constant_mae'],
                                'skill': row['mae_skill_vs_constant'],
                                'valid_count': row['valid_count'],
                            }
                        )
            record = {
                'key': key,
                'model': model_name,
                'params': params,
                'look_back': look_back,
                'model_config': model_config,
                'epochs': epochs,
                'rows': rows,
                **_candidate_scores(rows),
            }
            with journal.open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(record, default=float) + '\n')
            done[key] = record
            LOGGER.info(
                'E1 %s %d/%d %s: validation skill %.4f (MAE %.4g), train skill %.4f',
                model_name,
                number,
                len(grid),
                params,
                record['validation_skill'],
                record['validation_mae'],
                record['train_skill'],
            )

    # Report every model with finished runs, so models can be run separately
    # (--models trf, then --models lstm) without losing the other's results.
    reported = [
        model
        for model in LEARNED
        if model in (spec.get('search') or {})
        and (model in plan['models'] or any(r['model'] == model for r in done.values()))
    ]
    grids = {model: e1_candidates(spec, model) for model in reported}
    records = [
        done[key]
        for model, grid in grids.items()
        for params in grid
        if (key := f'{model}|{json.dumps(params, sort_keys=True)}') in done
    ]
    summary = [
        {
            'model': record['model'],
            **{name: record['params'].get(name) for name in _grid_names(grids)},
            **{
                name: record[name]
                for name in (
                    'validation_skill',
                    'train_skill',
                    'generalisation_gap',
                    'validation_mae',
                    'train_mae',
                    'constant_validation_mae',
                )
            },
            'epochs_run': _mean_or_none([e['epochs_run'] for e in record['epochs']]),
            'best_epoch': _mean_or_none([e['best_epoch'] for e in record['epochs']]),
        }
        for record in records
    ]
    _write_csv(output / 'summary.csv', summary)
    _write_csv(
        output / 'per_lead.csv',
        [
            {'model': record['model'], 'params': json.dumps(record['params']), **row}
            for record in records
            for row in record['rows']
        ],
    )
    best = {}
    for model_name in reported:
        own = [record for record in records if record['model'] == model_name]
        if len(own) < len(grids[model_name]):
            LOGGER.warning(
                'E1 %s: %d of %d candidates finished; no optimum selected.',
                model_name,
                len(own),
                len(grids[model_name]),
            )
            continue
        winner = max(own, key=lambda record: record['validation_skill'])
        best[model_name] = {
            'params': {
                **((spec.get('fixed') or {}).get(model_name) or {}),
                **winner['params'],
            },
            'model_config': winner['model_config'],
            **{
                name: winner[name]
                for name in (
                    'validation_skill',
                    'train_skill',
                    'validation_mae',
                    'constant_validation_mae',
                )
            },
        }
    result = {
        'horizon': horizon,
        'validation': mode,
        'folds': fold_count if mode == 'folds' else None,
        'common_samples': common,
        'score': 'mean over leads of validation skill 1 - MAE_model / MAE_constant',
        'candidates': {model: len(grid) for model, grid in grids.items()},
        'best': best,
    }
    write_json(output / 'best.json', result)
    (output / 'best_config.yaml').write_text(
        '# E1 optimal settings; input to E2 (or paste into config.yaml models).\n'
        + yaml.safe_dump(
            {'models': {m: entry['model_config'] for m, entry in best.items()}},
            sort_keys=False,
        ),
        encoding='utf-8',
    )
    _plot_e1(output, summary, list(best), spec)
    return result


def _candidate_scores(rows: list[dict[str, Any]]) -> dict[str, float | None]:
    def mean(split: str, name: str) -> float | None:
        values = [r[name] for r in rows if r['split'] == split and r[name] is not None]
        return float(np.mean(values)) if values else None

    validation, train = mean('validation', 'skill'), mean('train', 'skill')
    return {
        'validation_skill': validation,
        'train_skill': train,
        'generalisation_gap': None
        if validation is None or train is None
        else train - validation,
        'validation_mae': mean('validation', 'mae'),
        'train_mae': mean('train', 'mae'),
        'constant_validation_mae': mean('validation', 'constant_mae'),
    }


def _grid_names(grids: dict[str, list[dict[str, Any]]]) -> list[str]:
    return list(
        dict.fromkeys(name for grid in grids.values() for p in grid for name in p)
    )


def _mean_or_none(values: list[Any]) -> float | None:
    values = [value for value in values if value is not None]
    return float(np.mean(values)) if values else None


def _sample_keys(samples: ForecastSamples) -> np.ndarray:
    return samples.origin_indices.astype(np.int64) * (1 << 32) + samples.pixel_indices


def _read_journal(path: Path) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        return {}
    records = [json.loads(line) for line in path.read_text().splitlines() if line]
    return {record['key']: record for record in records}


# --- E2: forecasting benchmark -----------------------------------------------------


MODEL_CODES = {'constant': 'C', 'trf': 'T', 'lstm': 'L'}


@dataclass(frozen=True)
class Run:
    """One E2 configuration: a model trained at one horizon."""

    model: str
    horizon: int

    @property
    def tag(self) -> str:
        return f'h{self.horizon:02d}'

    @property
    def key(self) -> str:
        return f'{self.model}_{self.tag}'

    @property
    def run_id(self) -> str:
        return f'E2-{MODEL_CODES[self.model]}-H{self.horizon:02d}'


def e2_horizons(plan: dict[str, Any]) -> list[int]:
    """``e2_benchmark.horizons`` (or the single legacy ``horizon``), sorted."""
    spec = plan['e2_benchmark']
    values = spec.get('horizons') or [spec['horizon']]
    return sorted({int(value) for value in values})


def e2_runs(plan: dict[str, Any]) -> list[Run]:
    """Persistence once at ``constant_horizon`` (default: the longest), then
    every learned model at every horizon."""
    horizons = e2_horizons(plan)
    constant = int(plan['e2_benchmark'].get('constant_horizon', horizons[-1]))
    return [
        Run('constant', constant),
        *(Run(model, horizon) for model in plan['models'] for horizon in horizons),
    ]


def run_config(plan: dict[str, Any], run: Run) -> dict[str, Any]:
    return stage_config(plan, 'e2', run.model, run.horizon, run.tag)


def e1_best(plan: dict[str, Any]) -> dict[str, Any]:
    """E1 optima: this plan's, or ``e2_benchmark.optimised_from`` (a best.json
    of another site, e.g. Cadia settings reused at Western Platinum)."""
    source = plan['e2_benchmark'].get('optimised_from')
    if source:
        path = Path(str(source)).expanduser()
        if not path.is_absolute():
            path = Path(plan['_plan_dir']) / path
    else:
        path = output_dir(plan) / 'e1_model_optimisation' / 'best.json'
    if not path.is_file():
        raise FileNotFoundError(f'E1 optima not found: {path}. Run E1 first.')
    return json.loads(path.read_text())['best']


def run_e2(plan: dict[str, Any]) -> list[dict[str, Any]]:
    """Train and forecast every E2 run; compare per lead on common rows.

    Two comparisons share one population per lead (identical origins, target
    dates and pixels for every model that forecasts that lead):

    - ``lead_curve``: every lead of the longest-horizon models, with
      persistence and the statistical baselines (RQ3 error growth).
    - ``horizon_specific``: each shorter-horizon model at its own last lead.
    """
    spec = plan['e2_benchmark']
    runs = e2_runs(plan)
    learned = {run.model for run in runs if run.model != 'constant'}
    best = e1_best(plan) if learned else {}
    output = output_dir(plan) / 'e2_benchmark'
    output.mkdir(parents=True, exist_ok=True)
    registry = []
    for run in runs:
        config = run_config(plan, run)
        if run.model != 'constant':
            if run.model not in best:
                raise KeyError(f'E1 has no optimised setting for {run.model}.')
            config['models'][run.model] = apply_params(
                config['models'][run.model], best[run.model]['params']
            )
        ctx = MapContext.from_config(config)
        if spec.get('skip_existing', True) and _run_is_current(ctx):
            LOGGER.info('E2 %s: outputs are current, skipped', run.run_id)
        else:
            LOGGER.info('E2 %s: training and forecasting', run.run_id)
            run_learning(config)
            run_inference(config)
        registry.append(
            {
                'run_id': run.run_id,
                'model': run.model,
                'horizon': run.horizon,
                'experiment': ctx.experiment_name,
                'model_config': json.dumps(ctx.model_config, sort_keys=True),
            }
        )
    _write_csv(output / 'runs.csv', registry)

    rows = e2_metrics(plan)
    _write_csv(output / 'benchmark.csv', rows)
    _write_csv(output / 'results_table.csv', _e2_results_table(plan, rows))
    _plot_e2(output, rows)
    return rows


def _run_is_current(ctx: MapContext) -> bool:
    """Trained model and forecasts exist and match the configuration."""
    path = ctx.model_dir / 'experiment.json'
    if not path.is_file() or not (ctx.forecast_dir / 'residuals.npz').is_file():
        return False
    trained = json.loads(path.read_text())
    expected = {
        **ctx.identity(),
        'feature_names': ctx.feature_names,
        'model_config': ctx.model_config,
    }
    return all(trained.get(key) == value for key, value in expected.items())


@dataclass(frozen=True)
class _TargetStack:
    features: np.ndarray  # (time, height, width) target values
    dates: tuple[str, ...]


def evaluation_sets(
    plan: dict[str, Any],
) -> dict[str, dict[int, dict[str, dict[str, np.ndarray]]]]:
    """E2 residual tables on identical rows: ``{evaluation: {lead: {run: table}}}``.

    ``test``: held-out normal test split of the calibration window (the E2
    population). ``monitoring`` (optional, ``e2_benchmark.evaluations``):
    forecasts issued on or after the calibration end with targets in the
    monitoring window. At each lead, rows are intersected over every run
    that forecasts the lead, then over the defined baselines.
    """
    spec = plan['e2_benchmark']
    runs = e2_runs(plan)
    contexts = {run.key: MapContext.from_config(run_config(plan, run)) for run in runs}
    tables = {
        key: read_table(ctx.forecast_dir / 'residuals') for key, ctx in contexts.items()
    }
    constant = runs[0]
    calibration_end = str(
        contexts[constant.key].dataset['temporal_windows']['calibration']['end_date']
    )
    selectors = {
        'test': lambda table: table['sample_role'] == 'test',
        'monitoring': lambda table: (
            (table['period'] == 'monitoring')
            & (table['forecast_origin_date'] >= calibration_end)
        ),
    }
    evaluations = [str(name) for name in spec.get('evaluations') or ['test']]
    unknown = [name for name in evaluations if name not in selectors]
    if unknown:
        raise ValueError(f'e2_benchmark.evaluations must be among {list(selectors)}.')
    baselines = {
        str(name): int(settings['window'])
        for name, settings in (spec.get('baselines') or {}).items()
    }
    target = None
    if baselines:
        ctx = contexts[constant.key]
        loaded = load_kv_features(ctx)
        target = _TargetStack(loaded.features[ctx.target_feature], tuple(loaded.dates))
    horizon = max(run.horizon for run in runs)
    result: dict[str, dict[int, dict[str, dict[str, np.ndarray]]]] = {}
    for evaluation in evaluations:
        select = selectors[evaluation]
        chosen = {
            key: {name: values[select(table)] for name, values in table.items()}
            for key, table in tables.items()
        }
        result[evaluation] = {}
        for lead in range(1, horizon + 1):
            present = {
                run.key: _rows_where(chosen[run.key], chosen[run.key]['lead'] == lead)
                for run in runs
                if run.horizon >= lead
            }
            aligned = _align(present)
            if baselines and constant.key in aligned:
                aligned = _with_baselines(aligned, constant.key, target, baselines)
            if not aligned or next(iter(aligned.values()))['lead'].size == 0:
                LOGGER.warning('E2 %s lead %d has no common rows.', evaluation, lead)
            result[evaluation][lead] = aligned
    return result


def _rows_where(
    table: dict[str, np.ndarray], keep: np.ndarray
) -> dict[str, np.ndarray]:
    return {name: values[keep] for name, values in table.items()}


def _align(
    tables: dict[str, dict[str, np.ndarray]],
) -> dict[str, dict[str, np.ndarray]]:
    """Rows common to every table, in the same order."""
    common = None
    for table in tables.values():
        keys = row_keys(table)
        common = keys if common is None else np.intersect1d(common, keys)
    aligned = {}
    for name, table in tables.items():
        keys = row_keys(table)
        order = np.argsort(keys)
        position = order[np.searchsorted(keys[order], common)]
        aligned[name] = _rows_where(table, position)
    return aligned


def baseline_forecasts(
    target: Any,
    series_id: np.ndarray,
    origin_date: np.ndarray,
    target_date: np.ndarray,
    method: str,
    window: int,
) -> np.ndarray:
    """Untrained statistical forecasts from the target's own history.

    Both use the ``window`` acquisitions ending at the forecast origin
    (missing values skipped), so they are causal like the models:

    - ``trailing_mean``: mean of the window, the same for every lead.
    - ``linear_trend``: least-squares line through the window against
      acquisition time in days, evaluated at the target date.

    NaN where the window has too few valid values (1 for the mean, 2 for the
    trend).
    """
    if method not in BASELINES:
        raise ValueError(f'Unknown baseline {method!r}; use one of {BASELINES}.')
    if window < (2 if method == 'linear_trend' else 1):
        raise ValueError(f'{method} window is too short: {window}.')
    stack = target.features
    dates = np.asarray(target.dates, dtype='datetime64[D]')
    position = {value: index for index, value in enumerate(target.dates)}
    origin = np.asarray([position[value] for value in origin_date], dtype=np.int64)
    rows, cols = np.divmod(series_id.astype(np.int64), stack.shape[2])
    steps = origin[:, None] - np.arange(window - 1, -1, -1)[None, :]
    inside = steps >= 0
    steps = np.maximum(steps, 0)
    values = stack[steps, rows[:, None], cols[:, None]].astype(np.float64)
    values[~inside] = np.nan
    valid = np.isfinite(values)
    count = valid.sum(axis=1)
    with np.errstate(invalid='ignore', divide='ignore'):
        if method == 'trailing_mean':
            forecast = np.where(valid, values, 0.0).sum(axis=1) / count
            forecast[count < 1] = np.nan
            return forecast
        days = (dates[steps] - dates[origin][:, None]).astype(np.float64)
        ahead = (target_date.astype('datetime64[D]') - dates[origin]).astype(np.float64)
        t = np.where(valid, days, 0.0)
        v = np.where(valid, values, 0.0)
        mean_t = t.sum(axis=1) / count
        mean_v = v.sum(axis=1) / count
        dt = np.where(valid, days - mean_t[:, None], 0.0)
        slope = (dt * (v - mean_v[:, None])).sum(axis=1) / (dt**2).sum(axis=1)
        forecast = mean_v + slope * (ahead - mean_t)
    forecast[(count < 2) | ~np.isfinite(slope)] = np.nan
    return forecast


def _with_baselines(
    aligned: dict[str, dict[str, np.ndarray]],
    reference_key: str,
    target: Any,
    baselines: dict[str, int],
) -> dict[str, dict[str, np.ndarray]]:
    """Add baseline 'runs' and keep rows where every baseline is defined."""
    reference = aligned[reference_key]
    forecasts = {
        name: baseline_forecasts(
            target,
            reference['series_id'],
            reference['forecast_origin_date'],
            reference['target_date'],
            name,
            window,
        )
        for name, window in baselines.items()
    }
    keep = np.all([np.isfinite(values) for values in forecasts.values()], axis=0)
    if not np.all(keep):
        LOGGER.info(
            'Baselines undefined on %d of %d rows; those rows are dropped for '
            'every model.',
            int(np.count_nonzero(~keep)),
            keep.size,
        )
    result = {name: _rows_where(table, keep) for name, table in aligned.items()}
    for name, values in forecasts.items():
        table = _rows_where(reference, keep)
        table['predicted_value'] = values[keep]
        table['residual'] = table['observed_value'] - table['predicted_value']
        result[name] = table
    return result


def _population(table: dict[str, np.ndarray]) -> dict[str, Any]:
    """Size of the evaluation population and the actual forecast duration."""
    if table['lead'].size == 0:
        return {
            'origin_count': 0,
            'target_date_count': 0,
            'pixel_count': 0,
            'duration_days_mean': None,
            'duration_days_min': None,
            'duration_days_max': None,
        }
    days = (
        table['target_date'].astype('datetime64[D]')
        - table['forecast_origin_date'].astype('datetime64[D]')
    ).astype(np.float64)
    return {
        'origin_count': int(np.unique(table['forecast_origin_date']).size),
        'target_date_count': int(np.unique(table['target_date']).size),
        'pixel_count': int(np.unique(table['series_id']).size),
        'duration_days_mean': float(days.mean()),
        'duration_days_min': float(days.min()),
        'duration_days_max': float(days.max()),
    }


def e2_metrics(plan: dict[str, Any]) -> list[dict[str, Any]]:
    """MAE, RMSE, bias and FSS = 1 - MAE/MAE_persistence per run and lead."""
    runs = {run.key: run for run in e2_runs(plan)}
    longest = max(e2_horizons(plan))
    constant = next(iter(runs))
    rows = []
    for evaluation, leads in evaluation_sets(plan).items():
        for lead, tables in leads.items():
            if constant not in tables:
                continue
            reference = tables[constant]
            persistence = error_metrics(
                reference['observed_value'], reference['predicted_value']
            )['mae']
            population = _population(reference)
            for key, table in tables.items():
                run = runs.get(key)
                if run is None:  # statistical baseline
                    model, horizon, run_id, comparison = key, None, key, 'lead_curve'
                else:
                    model, horizon, run_id = run.model, run.horizon, run.run_id
                    comparison = (
                        'lead_curve'
                        if run.model == 'constant' or run.horizon == longest
                        else 'horizon_specific'
                    )
                    if comparison == 'horizon_specific' and lead != run.horizon:
                        continue
                metrics = error_metrics(
                    table['observed_value'], table['predicted_value']
                )
                rows.append(
                    {
                        'evaluation': evaluation,
                        'comparison': comparison,
                        'run_id': run_id,
                        'model': model,
                        'trained_horizon': horizon,
                        'lead': lead,
                        'mae': metrics['mae'],
                        'rmse': metrics['rmse'],
                        'bias': metrics['mean_signed_error'],
                        'fss': None
                        if not persistence or metrics['mae'] is None
                        else 1.0 - metrics['mae'] / persistence,
                        'valid_count': metrics['valid_count'],
                        **population,
                    }
                )
    return rows


def _e2_results_table(
    plan: dict[str, Any], rows: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """The manuscript table: MAE and FSS by model at the E2 horizons."""
    table = []
    evaluations = dict.fromkeys(row['evaluation'] for row in rows)
    for evaluation in evaluations:
        for lead in e2_horizons(plan):
            own = [
                r for r in rows if r['evaluation'] == evaluation and r['lead'] == lead
            ]
            if not own:
                continue
            entry: dict[str, Any] = {
                'evaluation': evaluation,
                'lead': lead,
                'duration_days_mean': own[0]['duration_days_mean'],
                'valid_count': own[0]['valid_count'],
            }
            for row in own:
                name = (
                    row['model']
                    if row['comparison'] == 'lead_curve'
                    else (f'{row["model"]}_h{lead:02d}')
                )
                entry[f'{name}_mae'] = row['mae']
                if row['model'] != 'constant':
                    entry[f'{name}_fss'] = row['fss']
            table.append(entry)
    return table


# --- E3: forecasting uncertainty ---------------------------------------------------


def run_e3(plan: dict[str, Any]) -> list[dict[str, Any]]:
    """Intervals from validation residual quantiles, scored on the E2 rows.

    For each E2 run and lead, ``[y_hat + Q_a/2(e), y_hat + Q_1-a/2(e)]`` with
    residual quantiles of the held-out validation split (never the test
    residuals), evaluated on the E2 evaluation population: PICP, MPIW,
    coverage deviation, Winkler interval score, bias and the temporal
    variability of the residual (standard deviation over target dates of the
    spatial mean residual).
    """
    spec = plan['e3_uncertainty']
    levels = [float(level) for level in spec['interval_levels']]
    primary = float(spec.get('primary_level', 0.9 if 0.9 in levels else levels[-1]))
    longest = max(e2_horizons(plan))
    output = output_dir(plan) / 'e3_uncertainty'
    sets = evaluation_sets(plan)
    rows, offsets = [], {}
    for run in e2_runs(plan):
        ctx = MapContext.from_config(run_config(plan, run))
        reference = read_table(ctx.model_dir / 'reference_forecasts')
        calibration = reference['sample_role'] == 'validation'
        comparison = (
            'lead_curve'
            if run.model == 'constant' or run.horizon == longest
            else 'horizon_specific'
        )
        for lead in range(1, run.horizon + 1):
            selected = calibration & (reference['lead'] == lead)
            residual = (
                reference['observed_value'][selected]
                - reference['predicted_value'][selected]
            )
            residual = residual[np.isfinite(residual)]
            for level in levels:
                alpha = 1.0 - level
                low, high = (
                    np.quantile(residual, [alpha / 2, 1 - alpha / 2])
                    if residual.size
                    else (np.nan, np.nan)
                )
                offsets[f'{run.key}|lead{lead}|{level}'] = {
                    'lower': float(low),
                    'upper': float(high),
                    'calibration_residuals': int(residual.size),
                }
                for evaluation, leads in sets.items():
                    table = leads.get(lead, {}).get(run.key)
                    if table is None:
                        continue
                    observed = table['observed_value']
                    predicted = table['predicted_value']
                    lower, upper = predicted + low, predicted + high
                    scores = interval_metrics(observed, lower, upper)
                    errors = error_metrics(observed, predicted)
                    rows.append(
                        {
                            'evaluation': evaluation,
                            'comparison': comparison,
                            'run_id': run.run_id,
                            'model': run.model,
                            'trained_horizon': run.horizon,
                            'lead': lead,
                            'nominal_level': level,
                            'picp': scores['interval_coverage'],
                            'mpiw': scores['interval_width'],
                            'coverage_deviation': None
                            if scores['interval_coverage'] is None
                            else scores['interval_coverage'] - level,
                            'interval_score': _interval_score(
                                observed, lower, upper, alpha
                            ),
                            'bias': errors['mean_signed_error'],
                            'residual_temporal_sd': _temporal_sd(table),
                            'calibration_residuals': int(residual.size),
                            'valid_count': errors['valid_count'],
                        }
                    )
    _write_csv(output / 'intervals.csv', rows)
    write_json(output / 'residual_quantiles.json', offsets)
    _write_csv(
        output / 'results_table.csv',
        _e3_results_table(plan, rows, primary),
    )
    _plot_e3(output, rows, levels, primary)
    return rows


def _temporal_sd(table: dict[str, np.ndarray]) -> float | None:
    """SD over target dates of the spatial mean residual (target units)."""
    residual = table['observed_value'] - table['predicted_value']
    finite = np.isfinite(residual)
    dates = np.unique(table['target_date'][finite])
    if dates.size < 2:
        return None
    means = [
        float(np.mean(residual[finite & (table['target_date'] == date)]))
        for date in dates
    ]
    return float(np.std(means, ddof=1))


def _e3_results_table(
    plan: dict[str, Any], rows: list[dict[str, Any]], level: float
) -> list[dict[str, Any]]:
    table = []
    for evaluation in dict.fromkeys(row['evaluation'] for row in rows):
        for lead in e2_horizons(plan):
            own = [
                r
                for r in rows
                if r['evaluation'] == evaluation
                and r['lead'] == lead
                and r['nominal_level'] == level
                and r['comparison'] == 'lead_curve'
            ]
            if not own:
                continue
            entry: dict[str, Any] = {
                'evaluation': evaluation,
                'lead': lead,
                'nominal_level': level,
            }
            for row in own:
                entry[f'{row["model"]}_picp'] = row['picp']
            for row in own:
                entry[f'{row["model"]}_mpiw'] = row['mpiw']
            table.append(entry)
    return table


def _interval_score(
    observed: np.ndarray, lower: np.ndarray, upper: np.ndarray, alpha: float
) -> float | None:
    """Mean Winkler interval score (lower is better), in target units."""
    valid = np.isfinite(observed) & np.isfinite(lower) & np.isfinite(upper)
    if not np.any(valid):
        return None
    y, lo, hi = observed[valid], lower[valid], upper[valid]
    score = (
        (hi - lo)
        + (2.0 / alpha) * np.maximum(lo - y, 0.0)
        + (2.0 / alpha) * np.maximum(y - hi, 0.0)
    )
    return float(np.mean(score))


# --- E4: early-warning benchmark ---------------------------------------------------


E4_DIRECTIONS = ('negative', 'positive', 'both')


def e4_runs(plan: dict[str, Any]) -> list[Run]:
    """Frozen models for monitoring: persistence's E2 run (it covers every
    lead) and each learned model's E2 run at ``e4.model_horizon``."""
    spec = plan['e4_early_warning']
    lead = int(spec.get('lead', 3))
    model_horizon = int(spec.get('model_horizon', lead))
    if model_horizon < lead:
        raise ValueError('e4_early_warning.model_horizon must be >= lead.')
    runs = e2_runs(plan)
    chosen = [runs[0]]
    for model in plan['models']:
        run = Run(model, model_horizon)
        if run not in runs:
            raise ValueError(
                f'E4 needs E2 run {run.run_id}; add {model_horizon} to '
                'e2_benchmark.horizons.'
            )
        chosen.append(run)
    if chosen[0].horizon < lead:
        raise ValueError('e2_benchmark.constant_horizon must cover the E4 lead.')
    return chosen


def run_e4(plan: dict[str, Any]) -> dict[str, Any]:
    """Prepare the early-warning replay; evaluate ALE alerts when present.

    MAP side (no alerting): for each frozen E2 model, the monitoring
    residuals at ``lead`` are standardised, ``z = (e - mu_h) / sigma_h``, with
    ``mu_h, sigma_h`` from held-out calibration residuals
    (``calibration_roles``). A model-specific L1 threshold is the z quantile
    that ``exceedance`` of those normal residuals pass in the alert
    direction, so all models start from a comparable false-alert rate. The
    replay (observed, predicted, interval, z per acquisition) and one ALE
    configuration per model are written. Everything is fixed before any
    monitoring residual is read.

    ALE side: with ``ale.run`` the ALE three-level engine is run per model as
    a separate process (MAP never imports ALE). Its sector severities give
    first sustained alert, warning lead time, false-alert burden, alert
    duration and spatial coherence.
    """
    spec = plan['e4_early_warning']
    lead = int(spec.get('lead', 3))
    roles = [str(role) for role in spec.get('calibration_roles') or ['test']]
    calibration = spec.get('threshold_calibration') or {}
    direction = str(calibration.get('direction', 'negative'))
    if direction not in E4_DIRECTIONS:
        raise ValueError(f'threshold_calibration.direction must be in {E4_DIRECTIONS}.')
    exceedance = float(calibration.get('exceedance', 0.05))
    if not 0.0 < exceedance < 0.5:
        raise ValueError('threshold_calibration.exceedance must be in (0, 0.5).')
    site = spec.get('site') or {}
    failure = site.get('failure_date')
    output = output_dir(plan) / 'e4_early_warning'
    output.mkdir(parents=True, exist_ok=True)

    replay_mask = None
    calibrations, replays, paths = {}, {}, {}
    for run in e4_runs(plan):
        ctx = MapContext.from_config(run_config(plan, run))
        if replay_mask is None and spec.get('replay_mask'):
            replay_mask = _read_binary_mask(ctx.static_file(spec['replay_mask']))
        path = ctx.forecast_dir / 'residuals'
        table = read_table(path)
        table = _rows_where(table, table['lead'] == lead)
        residual = table['observed_value'] - table['predicted_value']
        normal = (
            (table['period'] == 'calibration')
            & np.isin(table['sample_role'], roles)
            & np.isfinite(residual)
        )
        if np.count_nonzero(normal) < 2:
            raise ValueError(
                f'E4 {run.run_id}: no held-out calibration residuals with roles {roles}.'
            )
        mu = float(np.mean(residual[normal]))
        sigma = float(np.std(residual[normal], ddof=1))
        z = (residual - mu) / sigma
        threshold = _z_threshold(z[normal], direction, exceedance)
        calibrations[run.model] = {
            'run_id': run.run_id,
            'experiment': ctx.experiment_name,
            'residual_table': str(path.with_suffix('.npz')),
            'lead': lead,
            'calibration_roles': roles,
            'calibration_records': int(np.count_nonzero(normal)),
            'calibration_dates': int(np.unique(table['target_date'][normal]).size),
            'mu': mu,
            'sigma': sigma,
            'direction': direction,
            'exceedance': exceedance,
            'zscore_threshold': threshold,
        }
        monitoring = _monitoring_rows(ctx, table)
        scores = _rows_where(table, monitoring)
        scores['zscore'] = z[monitoring]
        np.savez_compressed(output / f'scores_{run.model}.npz', **scores)
        replays[run.model] = _replay(
            _rows_where(table, monitoring | normal),
            z[monitoring | normal],
            threshold,
            direction,
            replay_mask,
            ctx.dataset['temporal_windows']['calibration']['end_date'],
        )
        _write_csv(output / f'replay_{run.model}.csv', replays[run.model])
        paths[run.model] = ctx
    write_json(
        output / 'calibration.json',
        {
            'lead': lead,
            'site': site,
            'zscore_definition': 'z = (e - mu_h) / sigma_h, e = observed - predicted',
            'threshold_definition': (
                f'per-model L1 |z| threshold exceeded by {exceedance:g} of held-out '
                f'normal calibration residuals in the {direction} direction'
            ),
            'models': calibrations,
        },
    )

    ale = spec.get('ale') or {}
    alerts = {}
    for model, entry in calibrations.items():
        model_dir = output / 'ale' / model
        config_path = _write_ale_config(plan, ale, entry, paths[model], model_dir)
        out = model_dir / 'run'
        if config_path is not None and ale.get('run') and not _ale_done(out):
            _run_ale(plan, ale, config_path, out, model)
        if _ale_done(out):
            alerts[model] = _read_sector_severity(
                out / 'three_level' / 'sectors.csv', ale.get('sector')
            )
    rows = []
    for model, series in alerts.items():
        windows = paths[model].dataset['temporal_windows']['monitoring']
        rows.append(
            {
                'site': site.get('site_id', plan['name']),
                'model': model,
                'run_id': calibrations[model]['run_id'],
                'zscore_threshold': calibrations[model]['zscore_threshold'],
                **alert_metrics(
                    series,
                    window=(str(windows['start_date']), str(windows['end_date'])),
                    failure_date=failure,
                    level=int((spec.get('alert') or {}).get('level', 2)),
                    sustained=int((spec.get('alert') or {}).get('sustained', 2)),
                    warning_window_days=(spec.get('alert') or {}).get(
                        'warning_window_days'
                    ),
                ),
                'residual_temporal_stability_mm': _replay_stability(
                    replays[model], failure
                ),
            }
        )
    if rows:
        _write_csv(output / 'evaluation.csv', rows)
    elif calibrations:
        LOGGER.warning(
            'E4: no ALE outputs yet. Run ALE with the configurations in %s '
            '(or set e4_early_warning.ale.run: true) and rerun stage e4.',
            output / 'ale',
        )
    _plot_e4_replay(output, replays, alerts, calibrations, failure)
    return {'calibration': calibrations, 'evaluation': rows}


def _z_threshold(z: np.ndarray, direction: str, exceedance: float) -> float:
    """|z| magnitude passed by ``exceedance`` of normal z in ``direction``."""
    if direction == 'negative':
        return float(-np.quantile(z, exceedance))
    if direction == 'positive':
        return float(np.quantile(z, 1.0 - exceedance))
    return float(np.quantile(np.abs(z), 1.0 - exceedance))


def _exceeds(z: np.ndarray, threshold: float, direction: str) -> np.ndarray:
    if direction == 'negative':
        return z <= -threshold
    if direction == 'positive':
        return z >= threshold
    return np.abs(z) >= threshold


def _monitoring_rows(ctx: MapContext, table: dict[str, np.ndarray]) -> np.ndarray:
    """Forecasts issued at or after the calibration end, targets in monitoring."""
    end = str(ctx.dataset['temporal_windows']['calibration']['end_date'])
    return (table['period'] == 'monitoring') & (table['forecast_origin_date'] >= end)


def _read_binary_mask(path: Path) -> np.ndarray:
    import rasterio

    with rasterio.open(path) as source:
        return source.read(1, masked=True).filled(0) == 1


def _replay(
    table: dict[str, np.ndarray],
    z: np.ndarray,
    threshold: float,
    direction: str,
    mask: np.ndarray | None,
    calibration_end: str,
) -> list[dict[str, Any]]:
    """Spatial medians per target date: observed, predicted, interval, z."""
    keep = np.isfinite(table['observed_value'])
    if mask is not None:
        keep &= mask[table['row'], table['col']]
    rows = []
    for date in np.unique(table['target_date'][keep]):
        at = keep & (table['target_date'] == date)
        values = {
            name: float(np.median(table[name][at]))
            for name in (
                'observed_value',
                'predicted_value',
                'prediction_lower',
                'prediction_upper',
            )
        }
        rows.append(
            {
                'target_date': str(date),
                'phase': 'monitoring'
                if str(table['forecast_origin_date'][at][0]) >= calibration_end
                else 'calibration',
                'pixels': int(np.count_nonzero(at)),
                **{f'median_{name}': value for name, value in values.items()},
                'median_residual': float(
                    np.median(
                        table['observed_value'][at] - table['predicted_value'][at]
                    )
                ),
                'median_zscore': float(np.median(z[at])),
                'fraction_exceeding': float(
                    np.mean(_exceeds(z[at], threshold, direction))
                ),
            }
        )
    return rows


def _replay_stability(rows: list[dict[str, Any]], failure: str | None) -> float | None:
    """SD of the spatial median monitoring residual, before any failure (mm)."""
    values = [
        row['median_residual']
        for row in rows
        if row['phase'] == 'monitoring'
        and (failure is None or row['target_date'] < str(failure))
    ]
    return float(np.std(values, ddof=1)) if len(values) > 1 else None


def _write_ale_config(
    plan: dict[str, Any],
    ale: dict[str, Any],
    entry: dict[str, Any],
    ctx: MapContext,
    directory: Path,
) -> Path | None:
    """``ale.yaml`` (layered on ALE's own) and a merged ``three_level.yaml``.

    The engine is ALE's three-level engine unchanged except for the
    plan's ``ale.overrides`` (the same for every model) and this model's L1
    threshold and direction.
    """
    base = ale.get('base_config')
    if not base:
        LOGGER.warning(
            'E4: e4_early_warning.ale.base_config is not set; no ALE config.'
        )
        return None
    base_path = _plan_path(plan, base)
    engine_path = _plan_path(
        plan, ale.get('three_level_config') or base_path.parent / 'three_level.yaml'
    )
    if not base_path.is_file() or not engine_path.is_file():
        LOGGER.warning(
            'E4: ALE configuration %s or %s not found (ALE lives on the ale-dev '
            'branch); no ALE config written.',
            base_path,
            engine_path,
        )
        return None
    engine = yaml.safe_load(engine_path.read_text(encoding='utf-8'))
    engine = apply_params(engine, ale.get('overrides') or {})
    engine = apply_params(
        engine,
        {
            'level1.zscore_threshold': round(entry['zscore_threshold'], 6),
            'level1.direction': entry['direction'],
        },
    )
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'three_level.yaml').write_text(
        "# Generated by MAP E4: ALE engine B with this model's calibrated L1 threshold.\n"
        + yaml.safe_dump(engine, sort_keys=False),
        encoding='utf-8',
    )
    site = plan['e4_early_warning'].get('site') or {}
    config = {
        'base': str(base_path),
        'engines': {
            'selected': 'three_level',
            'three_level': str(directory / 'three_level.yaml'),
        },
        'input': {
            'residuals': entry['residual_table'],
            'lead': entry['lead'],
            'model_id': ctx.model_name,
            'mask_file': str(ctx.static_file(ctx.dataset['mask_file'])),
        },
        'site': {'site_id': site.get('site_id', plan['name'])},
        'outputs': {'plots': False, 'animations': False},
    }
    path = directory / 'ale.yaml'
    path.write_text(
        '# Generated by MAP E4 for one frozen model.\n'
        + yaml.safe_dump(config, sort_keys=False),
        encoding='utf-8',
    )
    return path


def _plan_path(plan: dict[str, Any], value: Any) -> Path:
    path = Path(str(value)).expanduser()
    return path if path.is_absolute() else (Path(plan['_plan_dir']) / path).resolve()


def _ale_done(out: Path) -> bool:
    return (out / 'three_level' / 'sectors.csv').is_file()


def _run_ale(
    plan: dict[str, Any], ale: dict[str, Any], config: Path, out: Path, model: str
) -> None:
    """``python -m ale_3levels run --engine B`` in a separate process."""
    import os
    import subprocess
    import sys

    package = _plan_path(plan, ale.get('package_dir', '../../ale'))
    env = dict(os.environ)
    env['PYTHONPATH'] = os.pathsep.join(
        [str(package), *filter(None, [env.get('PYTHONPATH')])]
    )
    command = [
        sys.executable,
        '-m',
        'ale_3levels',
        'run',
        '--engine',
        'B',
        '--config',
        str(config),
        '--out',
        str(out),
    ]
    LOGGER.info('E4 %s: %s', model, ' '.join(command))
    subprocess.run(command, check=True, env=env)


def _read_sector_severity(path: Path, sector: str | None) -> dict[str, np.ndarray]:
    """Per-acquisition severity (-1 no data, 0..3) of one ALE sector."""
    with path.open(encoding='utf-8') as stream:
        records = list(csv.DictReader(stream))
    sectors = list(dict.fromkeys(record['sector_id'] for record in records))
    chosen = sector or ('tsf' if 'tsf' in sectors else sectors[0])
    own = [record for record in records if record['sector_id'] == chosen]
    severity = np.array([int(r['severity']) for r in own])

    def count(record: dict[str, str], prefix: str, level: int) -> int:
        return sum(int(record.get(f'{prefix}{k}', 0) or 0) for k in range(level, 4))

    return {
        'dates': np.array([r['date'] for r in own]),
        'severity': severity,
        # Pixels at severity >= L and those of them in coherent areas, L = 1..3.
        **{
            f'pixels_ge_{level}': np.array(
                [count(r, 'pixels_severity_', level) for r in own]
            )
            for level in (1, 2, 3)
        },
        **{
            f'coherent_ge_{level}': np.array(
                [int(r.get(f'coherent_pixels_ge_{level}', 0) or 0) for r in own]
            )
            for level in (1, 2, 3)
        },
    }


def alert_metrics(
    series: dict[str, np.ndarray],
    *,
    window: tuple[str, str],
    failure_date: str | None,
    level: int = 2,
    sustained: int = 2,
    warning_window_days: float | None = None,
) -> dict[str, Any]:
    """Alert episodes in ``[window]`` (end inclusive, as MAP's monitoring
    window), truncated before the failure date.

    An episode is a run of consecutive acquisitions at severity >= ``level``.
    It is sustained when it lasts ``sustained`` acquisitions; it is confirmed
    (and counted) on that acquisition, which is when a decision could be
    made. With a failure, sustained episodes confirmed within
    ``warning_window_days`` before it (any time before it when unset) are
    warnings; the others are false alerts. Without a failure every sustained
    episode is a false alert.

    WLT = failure date - confirmation date of the first warning; no warning is
    a missed detection. False-alert burden is false episodes per year of the
    window outside the warning window.
    """
    dates = series['dates'].astype('datetime64[D]')
    start, end = np.datetime64(window[0]), np.datetime64(window[1])
    failure = None if failure_date is None else np.datetime64(str(failure_date))
    # Exclusive stop: the day after the window end, or the failure date.
    stop = end + np.timedelta64(1, 'D')
    if failure is not None:
        stop = min(stop, failure)
    inside = (dates >= start) & (dates < stop)
    dates = dates[inside]
    alerted = series['severity'][inside] >= level
    episodes = []
    index = 0
    while index < alerted.size:
        if not alerted[index]:
            index += 1
            continue
        first = index
        while index < alerted.size and alerted[index]:
            index += 1
        episodes.append((first, index - 1))
    spacing = float(np.median(np.diff(dates).astype(float))) if dates.size > 1 else 0.0
    sustained_episodes = [
        (first, last) for first, last in episodes if last - first + 1 >= sustained
    ]
    confirmed = [dates[first + sustained - 1] for first, _ in sustained_episodes]
    if failure is not None:
        earliest = (
            None
            if warning_window_days is None
            else failure - np.timedelta64(int(warning_window_days), 'D')
        )
        warning = [day for day in confirmed if earliest is None or day >= earliest]
        false_count = len(confirmed) - len(warning)
        clean_end = stop if earliest is None else max(start, earliest)
    else:
        warning, false_count, clean_end = [], len(confirmed), stop
    years = max(float((clean_end - start).astype(float)) / 365.25, 1e-9)
    durations = [
        float((dates[last] - dates[first]).astype(float)) + spacing
        for first, last in sustained_episodes
    ]
    pixels = series[f'pixels_ge_{level}'][inside]
    coherent = series[f'coherent_ge_{level}'][inside]
    on = alerted & (pixels > 0)
    return {
        'alert_level': level,
        'sustained_acquisitions': sustained,
        'acquisitions': int(dates.size),
        'first_alert': None if not episodes else str(dates[episodes[0][0]]),
        'first_sustained_alert': None if not confirmed else str(confirmed[0]),
        'first_warning': None if not warning else str(warning[0]),
        'warning_lead_time_days': None
        if failure is None or not warning
        else float((failure - warning[0]).astype(float)),
        'detection': 'not_applicable'
        if failure is None
        else ('detected' if warning else 'missed'),
        'sustained_episodes': len(sustained_episodes),
        'false_alert_episodes': false_count,
        'false_alert_burden_per_year': false_count / years,
        'alert_duration_days_mean': float(np.mean(durations)) if durations else None,
        'alert_days_total': float(np.sum(durations)) if durations else 0.0,
        'spatial_coherence': float(np.mean(coherent[on] / pixels[on]))
        if np.any(on)
        else None,
    }


def summarise_e4(plans: list[dict[str, Any]], directory: Path) -> list[dict[str, Any]]:
    """Fig. 8: warning lead time and false-alert burden across sites."""
    rows = []
    for plan in plans:
        path = output_dir(plan) / 'e4_early_warning' / 'evaluation.csv'
        if not path.is_file():
            LOGGER.warning('E4 summary: %s has no evaluation.csv', plan['name'])
            continue
        with path.open(encoding='utf-8') as stream:
            rows.extend(csv.DictReader(stream))
    directory.mkdir(parents=True, exist_ok=True)
    _write_csv(directory / 'e4_summary.csv', rows)
    if rows:
        _plot_e4_summary(directory, rows)
    return rows


# --- entry point, outputs ------------------------------------------------------------


def run_experiments(plan: dict[str, Any], stages: tuple[str, ...] = STAGES) -> None:
    """Run the requested stages in order; later stages read earlier outputs."""
    runners = {'e1': run_e1, 'e2': run_e2, 'e3': run_e3, 'e4': run_e4}
    for stage in stages:
        LOGGER.info('Running experiment stage %s', stage.upper())
        runners[stage](copy.deepcopy(plan))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text('', encoding='utf-8')
        return
    fields = list(dict.fromkeys(name for row in rows for name in row))
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _pyplot() -> Any:
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    return plt


def _plot_e1(
    output: Path,
    summary: list[dict[str, Any]],
    models: list[str],
    spec: dict[str, Any],
) -> None:
    """RQ2: validation skill vs look-back. RQ4: train/validation skill vs complexity."""
    plt = _pyplot()
    axes_by = spec.get('complexity_axis') or {}

    figure, axes = plt.subplots(
        1, len(models), figsize=(5 * len(models), 4), squeeze=False, sharey=True
    )
    for axis, model in zip(axes[0], models):
        own = [row for row in summary if row['model'] == model]
        look_backs = sorted({row['look_back'] for row in own})
        axis.scatter(
            [row['look_back'] for row in own],
            [row['validation_skill'] for row in own],
            color='lightgrey',
            label='all candidates',
        )
        for name, pick in (('best', max), ('median', np.median)):
            values = [
                pick([r['validation_skill'] for r in own if r['look_back'] == lb])
                for lb in look_backs
            ]
            axis.plot(look_backs, values, marker='o', label=name)
        axis.axhline(0.0, color='grey', linestyle='--', label='constant')
        axis.set_title(model)
        axis.set_xlabel('look-back (acquisitions)')
        axis.set_xticks(look_backs)
        axis.legend(fontsize=8)
    axes[0][0].set_ylabel('validation skill (mean over leads)')
    figure.tight_layout()
    figure.savefig(output / 'skill_vs_look_back.png', dpi=150)
    plt.close(figure)

    figure, axes = plt.subplots(
        1, len(models), figsize=(5 * len(models), 4), squeeze=False
    )
    for axis, model in zip(axes[0], models):
        own = [row for row in summary if row['model'] == model]
        complexity = axes_by.get(model)
        if complexity is None or complexity not in own[0]:
            axis.set_visible(False)
            continue
        best = max(own, key=lambda row: row['validation_skill'])
        varied = [
            name
            for name in own[0]
            if name not in ('model', 'look_back', complexity)
            and name in spec['search'][model]
            and len(spec['search'][model][name]) > 1
        ]
        at_best = [row for row in own if row['look_back'] == best['look_back']]
        groups = dict.fromkeys(tuple(row[name] for name in varied) for row in at_best)
        # Categorical axis in grid order; None (e.g. unlimited depth) sorts last.
        levels = sorted(
            {row[complexity] for row in at_best},
            key=lambda value: (value is None, value if value is not None else 0),
        )
        position = {value: index for index, value in enumerate(levels)}
        for group in groups:
            line = sorted(
                (r for r in at_best if tuple(r[n] for n in varied) == group),
                key=lambda row: position[row[complexity]],
            )
            label = ', '.join(f'{n}={v}' for n, v in zip(varied, group)) or model
            x = [position[row[complexity]] for row in line]
            axis.plot(x, [r['validation_skill'] for r in line], marker='o', label=label)
            axis.plot(
                x,
                [r['train_skill'] for r in line],
                linestyle=':',
                marker='.',
                color=axis.lines[-1].get_color(),
            )
        axis.axhline(0.0, color='grey', linestyle='--')
        axis.set_title(
            f'{model}, look_back={best["look_back"]}: solid validation, dotted train'
        )
        axis.set_xticks(range(len(levels)), [str(value) for value in levels])
        axis.set_xlabel(complexity)
        axis.set_ylabel('skill (mean over leads)')
        axis.legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(output / 'skill_vs_complexity.png', dpi=150)
    plt.close(figure)


def _lead_axes(
    output: Path,
    rows: list[dict[str, Any]],
    panels: list[tuple[str, str]],
    filename: str,
    reference: dict[str, float] | None = None,
) -> None:
    """One figure per evaluation: ``panels`` of metric vs lead. Lead-curve
    runs are lines; horizon-specific runs are open markers at their lead."""
    plt = _pyplot()
    for evaluation in dict.fromkeys(row['evaluation'] for row in rows):
        own = [row for row in rows if row['evaluation'] == evaluation]
        figure, axes = plt.subplots(
            1, len(panels), figsize=(5.5 * len(panels), 4), squeeze=False
        )
        for axis, (metric, label) in zip(axes[0], panels):
            colours = {}
            for model in dict.fromkeys(r['model'] for r in own):
                line = sorted(
                    (
                        r
                        for r in own
                        if r['model'] == model
                        and r['comparison'] == 'lead_curve'
                        and r[metric] is not None
                    ),
                    key=lambda r: r['lead'],
                )
                if not line or (metric == 'fss' and model == 'constant'):
                    continue
                handle = axis.plot(
                    [r['lead'] for r in line],
                    [r[metric] for r in line],
                    marker='o',
                    markersize=3,
                    label=model,
                )[0]
                colours[model] = handle.get_color()
            specific = [
                r
                for r in own
                if r['comparison'] == 'horizon_specific' and r[metric] is not None
            ]
            for model in dict.fromkeys(r['model'] for r in specific):
                points = [r for r in specific if r['model'] == model]
                axis.scatter(
                    [r['lead'] for r in points],
                    [r[metric] for r in points],
                    facecolors='none',
                    edgecolors=colours.get(model, 'black'),
                    s=60,
                    label=f'{model}, trained at that horizon',
                )
            if reference and metric in reference:
                axis.axhline(reference[metric], color='grey', linestyle='--')
            axis.set_xlabel('forecast lead (acquisitions)')
            axis.set_ylabel(label)
            axis.legend(fontsize=7)
        figure.suptitle(evaluation)
        figure.tight_layout()
        figure.savefig(output / f'{filename}_{evaluation}.png', dpi=150)
        plt.close(figure)


def _plot_e2(output: Path, rows: list[dict[str, Any]]) -> None:
    """Fig. 5: MAE and FSS vs forecast lead (RQ1, RQ3)."""
    _lead_axes(
        output,
        rows,
        [('mae', 'MAE (mm)'), ('fss', 'FSS = 1 - MAE / MAE persistence')],
        'mae_fss_by_lead',
        {'fss': 0.0},
    )


def _plot_e3(
    output: Path, rows: list[dict[str, Any]], levels: list[float], primary: float
) -> None:
    """Fig. 6: coverage and width vs lead at the primary level; reliability."""
    at_level = [row for row in rows if row['nominal_level'] == primary]
    _lead_axes(
        output,
        at_level,
        [('picp', f'PICP ({primary:.0%} interval)'), ('mpiw', 'MPIW (mm)')],
        'picp_mpiw_by_lead',
        {'picp': primary},
    )
    plt = _pyplot()
    evaluations = list(dict.fromkeys(row['evaluation'] for row in rows))
    figure, axes = plt.subplots(
        1, len(evaluations), figsize=(5 * len(evaluations), 4.5), squeeze=False
    )
    for axis, evaluation in zip(axes[0], evaluations):
        own = [
            row
            for row in rows
            if row['evaluation'] == evaluation and row['comparison'] == 'lead_curve'
        ]
        for model in dict.fromkeys(row['model'] for row in own):
            coverage = [
                np.nanmean(
                    [
                        np.nan if row['picp'] is None else row['picp']
                        for row in own
                        if row['model'] == model and row['nominal_level'] == level
                    ]
                )
                for level in levels
            ]
            axis.plot(levels, coverage, marker='o', label=model)
        axis.plot([0, 1], [0, 1], color='grey', linestyle='--', label='ideal')
        axis.set_xlim(min(levels) - 0.05, 1.0)
        axis.set_ylim(0, 1.0)
        axis.set_title(f'{evaluation}: coverage (mean over leads)')
        axis.set_xlabel('nominal level')
        axis.set_ylabel('empirical coverage')
        axis.legend()
    figure.tight_layout()
    figure.savefig(output / 'reliability.png', dpi=150)
    plt.close(figure)


def _plot_e4_replay(
    output: Path,
    replays: dict[str, list[dict[str, Any]]],
    alerts: dict[str, dict[str, np.ndarray]],
    calibrations: dict[str, dict[str, Any]],
    failure: str | None,
) -> None:
    """Fig. 7: sequential forecasts, interval, anomaly scores and ALE alerts."""
    if not replays:
        return
    plt = _pyplot()
    panels = 3 if alerts else 2
    figure, axes = plt.subplots(panels, 1, figsize=(10, 3 * panels), sharex=True)
    observed_done = False
    for model, rows in replays.items():
        dates = np.array([row['target_date'] for row in rows], dtype='datetime64[D]')
        if not observed_done:
            axes[0].plot(
                dates,
                [row['median_observed_value'] for row in rows],
                color='black',
                label='observed',
            )
            observed_done = True
        line = axes[0].plot(
            dates, [row['median_predicted_value'] for row in rows], label=model
        )[0]
        axes[0].fill_between(
            dates,
            [row['median_prediction_lower'] for row in rows],
            [row['median_prediction_upper'] for row in rows],
            color=line.get_color(),
            alpha=0.15,
        )
        axes[1].plot(
            dates,
            [row['median_zscore'] for row in rows],
            color=line.get_color(),
            label=f'{model} (threshold {calibrations[model]["zscore_threshold"]:.2f})',
        )
        if model in alerts:
            series = alerts[model]
            axes[2].step(
                series['dates'].astype('datetime64[D]'),
                series['severity'],
                where='post',
                color=line.get_color(),
                label=model,
            )
    axes[0].set_ylabel('cumulative LOS (mm), spatial median')
    axes[1].set_ylabel('z-score, spatial median')
    axes[1].axhline(0.0, color='grey', linewidth=0.5)
    if alerts:
        axes[2].set_ylabel('ALE sector severity')
        axes[2].set_yticks([-1, 0, 1, 2, 3], ['no data', 'none', 'L1', 'L2', 'L3'])
    for axis in axes:
        if failure:
            axis.axvline(np.datetime64(str(failure)), color='red', linestyle='--')
        axis.legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(output / 'sequential_replay.png', dpi=150)
    plt.close(figure)


def _plot_e4_summary(directory: Path, rows: list[dict[str, Any]]) -> None:
    """Fig. 8: warning lead time and false-alert burden per model and site."""
    plt = _pyplot()
    sites = list(dict.fromkeys(row['site'] for row in rows))
    models = list(dict.fromkeys(row['model'] for row in rows))
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    width = 0.8 / max(len(sites), 1)
    for index, site in enumerate(sites):
        own = {row['model']: row for row in rows if row['site'] == site}
        x = np.arange(len(models)) + index * width
        for axis, field in (
            (axes[0], 'warning_lead_time_days'),
            (axes[1], 'false_alert_burden_per_year'),
        ):
            values = [
                float(own[m][field])
                if m in own and own[m][field] not in ('', None)
                else 0.0
                for m in models
            ]
            axis.bar(x, values, width, label=site)
    for axis, label in (
        (axes[0], 'warning lead time (days; 0 = missed or n/a)'),
        (axes[1], 'false-alert episodes per year'),
    ):
        axis.set_xticks(np.arange(len(models)) + width * (len(sites) - 1) / 2, models)
        axis.set_ylabel(label)
        axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(directory / 'wlt_false_alert_burden.png', dpi=150)
    plt.close(figure)
