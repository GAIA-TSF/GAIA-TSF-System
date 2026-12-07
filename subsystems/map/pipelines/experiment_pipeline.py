"""Research experiments E1-E3 on one KV dataset, driven by an experiment plan.

E1 model optimisation (RQ2 look-back, RQ4 complexity)
    Every candidate of the full ``search.<model>`` grid is fitted on the
    temporal train split and scored on the validation split (test unseen),
    or on expanding-window folds. By default all candidates use the same
    (origin, pixel) rows: those valid for the longest look-back. The score is
    the mean over leads of skill ``1 - MAE_model / MAE_constant``; train skill
    minus validation skill is the generalisation gap. The highest mean
    validation skill per model is the optimised setting.

E2 forecasting benchmark (RQ1 model, RQ3 horizon)
    Persistence (constant) and the E1-optimised models are retrained at one
    horizon; direct per-lead forecasts cover every shorter horizon. Optional
    untrained statistical baselines (trailing mean, linear-trend
    extrapolation) are computed from the target's own history. Errors are
    compared per lead on identical rows of the held-out test split and of the
    monitoring period after calibration.

E3 forecasting uncertainty (RQ6)
    For each E2 model, per-lead intervals at several nominal levels are built
    from validation residual quantiles (as MAP does for ``interval_level``) and
    scored on the E2 evaluation rows: coverage, mean width, interval score.
"""

from __future__ import annotations

import copy
import csv
from dataclasses import dataclass
import json
import logging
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
STAGES = ('e1', 'e2', 'e3')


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
    base = Path(str(plan['base_config'])).expanduser()
    plan['base_config'] = str(base if base.is_absolute() else plan_path.parent / base)
    return plan


def stage_config(
    plan: dict[str, Any], stage: str, model: str, horizon: int
) -> dict[str, Any]:
    """MAP configuration for one stage and model; artefacts are namespaced."""
    config = load_config(
        plan['base_config'],
        plan['dataset'],
        model,
        f'{plan["name"]}_{stage}_{model}',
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
    return list(dict.fromkeys(name for grid in grids.values() for p in grid for name in p))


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


def run_e2(plan: dict[str, Any]) -> list[dict[str, Any]]:
    """Retrain persistence and the E1-optimised models; compare per lead."""
    spec = plan['e2_benchmark']
    horizon = int(spec['horizon'])
    best = json.loads(
        (output_dir(plan) / 'e1_model_optimisation' / 'best.json').read_text()
    )['best']
    output = output_dir(plan) / 'e2_benchmark'
    for model_name in ('constant', *plan['models']):
        config = stage_config(plan, 'e2', model_name, horizon)
        if model_name != 'constant':
            if model_name not in best:
                raise KeyError(f'E1 has no optimised setting for {model_name}.')
            config['models'][model_name] = apply_params(
                config['models'][model_name], best[model_name]['params']
            )
        LOGGER.info('E2 training and forecasting %s', model_name)
        run_learning(config)
        run_inference(config)

    rows = []
    for evaluation, tables in evaluation_sets(plan, horizon).items():
        for lead in range(1, horizon + 1):
            persistence = None
            for model_name, table in tables.items():
                selected = table['lead'] == lead
                observed = table['observed_value'][selected]
                metrics = error_metrics(observed, table['predicted_value'][selected])
                if model_name == 'constant':
                    persistence = metrics['mae']
                rows.append(
                    {
                        'evaluation': evaluation,
                        'lead': lead,
                        'model': model_name,
                        **metrics,
                        'skill_vs_constant': None
                        if not persistence or metrics['mae'] is None
                        else 1.0 - metrics['mae'] / persistence,
                    }
                )
    _write_csv(output / 'benchmark.csv', rows)
    _plot_e2(output, rows)
    return rows


@dataclass(frozen=True)
class _TargetStack:
    features: np.ndarray  # (time, height, width) target values
    dates: tuple[str, ...]


def evaluation_sets(
    plan: dict[str, Any], horizon: int
) -> dict[str, dict[str, dict[str, np.ndarray]]]:
    """E2 residual tables on identical rows per evaluation set.

    ``test``: held-out reference test split. ``monitoring``: forecasts issued
    on or after the calibration end date whose target is in the monitoring
    window, so no row was used in fitting or interval calibration.
    """
    models = ('constant', *plan['models'])
    contexts = {
        name: MapContext.from_config(stage_config(plan, 'e2', name, horizon))
        for name in models
    }
    tables = {
        name: read_table(ctx.forecast_dir / 'residuals')
        for name, ctx in contexts.items()
    }
    calibration_end = str(
        contexts['constant'].dataset['temporal_windows']['calibration']['end_date']
    )
    selectors = {
        'test': lambda table: table['sample_role'] == 'test',
        'monitoring': lambda table: (table['period'] == 'monitoring')
        & (table['forecast_origin_date'] >= calibration_end),
    }
    baselines = {
        str(name): int(settings['window'])
        for name, settings in (
            (plan.get('e2_benchmark') or {}).get('baselines') or {}
        ).items()
    }
    target = None
    if baselines:
        ctx = contexts['constant']
        loaded = load_kv_features(ctx)
        target = _TargetStack(
            loaded.features[ctx.target_feature], tuple(loaded.dates)
        )
    result = {}
    for evaluation, select in selectors.items():
        chosen = {
            name: {key: values[select(table)] for key, values in table.items()}
            for name, table in tables.items()
        }
        common = None
        for table in chosen.values():
            keys = row_keys(table)
            common = keys if common is None else np.intersect1d(common, keys)
        aligned = {}
        for name, table in chosen.items():
            keys = row_keys(table)
            order = np.argsort(keys)
            position = order[np.searchsorted(keys[order], common)]
            aligned[name] = {key: values[position] for key, values in table.items()}
        if baselines:
            aligned = _with_baselines(aligned, target, baselines)
        if aligned['constant']['lead'].size == 0:
            LOGGER.warning('E2/E3 evaluation set %s has no common rows.', evaluation)
        result[evaluation] = aligned
    return result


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
    origin = np.asarray([position[value] for value in origin_date])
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
        ahead = (
            target_date.astype('datetime64[D]') - dates[origin]
        ).astype(np.float64)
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
    target: Any,
    baselines: dict[str, int],
) -> dict[str, dict[str, np.ndarray]]:
    """Add baseline 'models' and keep rows where every baseline is defined."""
    reference = aligned['constant']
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
    result = {
        name: {key: values[keep] for key, values in table.items()}
        for name, table in aligned.items()
    }
    for name, values in forecasts.items():
        table = {key: values_[keep] for key, values_ in reference.items()}
        table['predicted_value'] = values[keep]
        table['residual'] = table['observed_value'] - table['predicted_value']
        result[name] = table
    return result


# --- E3: forecasting uncertainty ---------------------------------------------------


def run_e3(plan: dict[str, Any]) -> list[dict[str, Any]]:
    """Coverage, width and interval score of validation-calibrated intervals."""
    spec = plan['e3_uncertainty']
    horizon = int(plan['e2_benchmark']['horizon'])
    levels = [float(level) for level in spec['interval_levels']]
    output = output_dir(plan) / 'e3_uncertainty'
    sets = evaluation_sets(plan, horizon)
    rows = []
    for model_name in ('constant', *plan['models']):
        ctx = MapContext.from_config(stage_config(plan, 'e2', model_name, horizon))
        reference = read_table(ctx.model_dir / 'reference_forecasts')
        calibration = reference['sample_role'] == 'validation'
        for lead in range(1, horizon + 1):
            selected = calibration & (reference['lead'] == lead)
            residual = (
                reference['observed_value'][selected]
                - reference['predicted_value'][selected]
            )
            residual = residual[np.isfinite(residual)]
            for level in levels:
                alpha = 1.0 - level
                if residual.size:
                    low, high = np.quantile(residual, [alpha / 2, 1 - alpha / 2])
                else:
                    low = high = np.nan
                for evaluation, tables in sets.items():
                    table = tables[model_name]
                    at_lead = table['lead'] == lead
                    observed = table['observed_value'][at_lead]
                    predicted = table['predicted_value'][at_lead]
                    lower, upper = predicted + low, predicted + high
                    scores = interval_metrics(observed, lower, upper)
                    rows.append(
                        {
                            'evaluation': evaluation,
                            'model': model_name,
                            'lead': lead,
                            'nominal_level': level,
                            **scores,
                            'coverage_error': None
                            if scores['interval_coverage'] is None
                            else scores['interval_coverage'] - level,
                            'interval_score': _interval_score(
                                observed, lower, upper, alpha
                            ),
                            'calibration_residuals': int(residual.size),
                            'valid_count': int(np.count_nonzero(np.isfinite(observed))),
                        }
                    )
    _write_csv(output / 'intervals.csv', rows)
    _plot_e3(output, rows, levels)
    return rows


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


# --- entry point, outputs ------------------------------------------------------------


def run_experiments(plan: dict[str, Any], stages: tuple[str, ...] = STAGES) -> None:
    """Run the requested stages in order; later stages read earlier outputs."""
    runners = {'e1': run_e1, 'e2': run_e2, 'e3': run_e3}
    for stage in stages:
        LOGGER.info('Running experiment stage %s', stage.upper())
        runners[stage](copy.deepcopy(plan))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text('', encoding='utf-8')
        return
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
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
        axis.set_title(f'{model}, look_back={best["look_back"]}: solid validation, dotted train')
        axis.set_xticks(range(len(levels)), [str(value) for value in levels])
        axis.set_xlabel(complexity)
        axis.set_ylabel('skill (mean over leads)')
        axis.legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(output / 'skill_vs_complexity.png', dpi=150)
    plt.close(figure)


def _plot_e2(output: Path, rows: list[dict[str, Any]]) -> None:
    """MAE by lead per model for each evaluation set (RQ1, RQ3)."""
    plt = _pyplot()
    evaluations = list(dict.fromkeys(row['evaluation'] for row in rows))
    figure, axes = plt.subplots(
        1, len(evaluations), figsize=(5 * len(evaluations), 4), squeeze=False
    )
    for axis, evaluation in zip(axes[0], evaluations):
        own = [row for row in rows if row['evaluation'] == evaluation]
        for model in dict.fromkeys(row['model'] for row in own):
            line = [row for row in own if row['model'] == model and row['mae'] is not None]
            axis.plot(
                [row['lead'] for row in line],
                [row['mae'] for row in line],
                marker='o',
                label=model,
            )
        axis.set_title(evaluation)
        axis.set_xlabel('lead (acquisitions)')
        axis.set_ylabel('MAE')
        axis.legend()
    figure.tight_layout()
    figure.savefig(output / 'error_by_lead.png', dpi=150)
    plt.close(figure)


def _plot_e3(output: Path, rows: list[dict[str, Any]], levels: list[float]) -> None:
    """Reliability: empirical coverage against nominal level, per model (RQ6)."""
    plt = _pyplot()
    evaluations = list(dict.fromkeys(row['evaluation'] for row in rows))
    figure, axes = plt.subplots(
        1, len(evaluations), figsize=(5 * len(evaluations), 4.5), squeeze=False
    )
    for axis, evaluation in zip(axes[0], evaluations):
        own = [row for row in rows if row['evaluation'] == evaluation]
        for model in dict.fromkeys(row['model'] for row in own):
            coverage = [
                np.nanmean(
                    [
                        np.nan if row['interval_coverage'] is None else row['interval_coverage']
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
