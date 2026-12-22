"""Research experiments E1-E4 on one KV dataset, driven by an experiment plan.

Phase A, calibration period (normal deformation):

E1 model optimisation (RQ2 look-back, RQ4 complexity)
    Every candidate of the full ``search.<model>`` grid is fitted on the
    temporal train split and scored on the validation split (test unseen),
    or on expanding-window folds. By default all candidates use the same
    (origin, pixel) rows: those valid for the longest look-back. The score is
<<<<<<< HEAD
    the mean over leads of the MAE gain ``1 - MAE_model / MAE_constant``
    (the fraction of the persistence error removed; > 0 better than
    persistence); train gain minus validation gain is the generalisation
    gap. ``selection.tolerance`` picks the best-generalising candidate among
    the near-best (``_select_winner``).
=======
    the mean over leads of the Forecast Skill Score ``FSS = 1 - MAE_model /
    MAE_persistence``; train minus validation FSS is the generalisation gap.
    The highest mean validation FSS per model is the optimised setting.
>>>>>>> b3828fa28d79a7cfa55b729eea261d8106f3a6c2

E2 forecasting benchmark (RQ1 model, RQ3 horizon)
    Persistence once at the longest horizon and every E1-optimised model at
    every horizon (direct multi-step). Optional untrained statistical
    baselines (trailing mean, linear trend). MAE, RMSE, bias and FSS per lead
    on identical rows of the held-out test split: every lead of the
    longest-horizon models (error growth), and each shorter-horizon model at
    its own horizon. Durations are measured from the acquisition dates.

    With a ``regimes`` plan section, pixels are grouped by the absolute
    LOS rate of the training period (terciles: G1 stable .. G3 strongly
    deforming) and every metric is also reported per regime, with the MAE
    gain over persistence (and over the linear trend if configured).
    ``e2_benchmark.common_origins`` scores every lead on the same
    (pixel, origin) rows.

E3 forecasting uncertainty (RQ6)
<<<<<<< HEAD
    For each E2 model, per-lead intervals at several nominal levels are built
    from validation residual quantiles (as MAP does for ``interval_level``) and
    scored on the E2 evaluation rows: coverage, mean width, interval score.

E4 added value of machine learning
    No training. From the E2 benchmark, the MAE gain
    ``1 - MAE_ML / MAE_reference`` of each learned model over persistence
    (default reference), per regime and lead, drawn as heatmaps.
=======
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
>>>>>>> b3828fa28d79a7cfa55b729eea261d8106f3a6c2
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
    resolve_windows,
    run_learning,
)
from subsystems.map.pipelines.tuning_pipeline import (
    TuningPipeline,
    apply_params,
    candidate_grid,
)
from subsystems.map.utils.config_loader import MapContext, load_config
from subsystems.map.utils.regimes import assign_regimes, pixel_rates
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
<<<<<<< HEAD
TREND = 'linear_trend'  # E2 baseline used as the TREND reference model
=======
>>>>>>> b3828fa28d79a7cfa55b729eea261d8106f3a6c2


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
    """Fit every grid candidate; select by mean validation MAE gain.

    ``validation: split`` fits once on the configured temporal train split and
    scores the validation split (the test split stays unseen). ``validation:
    folds`` scores expanding-window folds of train + validation instead.
    MAE gain per lead is ``1 - MAE_model / MAE_constant`` on identical rows; a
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
    holdout = _early_stopping_holdout(spec)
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
        stops = _stops_early(apply_params(ctx.model_config, fixed))
        for number, params in enumerate(grid, 1):
            key = _candidate_key(model_name, params, holdout if stops else None)
            if key in done:
                continue
            look_back = int(params['look_back'])
            model_config = apply_params(apply_params(ctx.model_config, fixed), params)
            rows, epochs = [], []
            for fold, (fit, validation) in enumerate(pairs[look_back], 1):
                model = MODEL_REGISTRY[model_name](model_config, horizon)
                model.set_random_seed(ctx.seed)
                if stops and holdout is not None:
                    # Early stopping on spatial blocks held out of the fit
                    # window: the scored validation never picks the epoch.
                    fit, stop = _early_stopping_split(fit, holdout, ctx.seed)
                    model.set_validation_data(stop.features, stop.changes)
                else:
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
                                'gain': row['mae_gain_vs_constant'],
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
                'early_stopping': (
                    None
                    if not stops
                    else 'scored validation'
                    if holdout is None
                    else {'holdout': 'spatial blocks of the fit window', **holdout}
                ),
                'rows': rows,
                **_candidate_scores(rows),
            }
            with journal.open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(record, default=float) + '\n')
            done[key] = record
            LOGGER.info(
                'E1 %s %d/%d %s: validation gain %.4f (MAE %.4g), train gain %.4f',
                model_name,
                number,
                len(grid),
                params,
                record['validation_gain'],
                record['validation_mae'],
                record['train_gain'],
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
    stop_tags = {
        model: holdout
        if _stops_early(
            apply_params(
                MapContext.from_config(
                    stage_config(plan, 'e1', model, horizon)
                ).model_config,
                (spec.get('fixed') or {}).get(model) or {},
            )
        )
        else None
        for model in reported
    }
    records = [
        done[key]
        for model, grid in grids.items()
        for params in grid
        if (key := _candidate_key(model, params, stop_tags[model])) in done
    ]
    summary = [
        {
            'model': record['model'],
            **{name: record['params'].get(name) for name in _grid_names(grids)},
            **{
                name: record[name]
                for name in (
                    'validation_gain',
                    'train_gain',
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
        winner = _select_winner(own, spec.get('selection') or {})
        best[model_name] = {
            'params': {
                **((spec.get('fixed') or {}).get(model_name) or {}),
                **winner['params'],
            },
            'model_config': winner['model_config'],
            **{
                name: winner[name]
                for name in (
                    'validation_gain',
                    'train_gain',
                    'validation_mae',
                    'constant_validation_mae',
                )
            },
            'highest_validation_gain': max(r['validation_gain'] for r in own),
        }
    result = {
        'horizon': horizon,
        'validation': mode,
        'folds': fold_count if mode == 'folds' else None,
        'common_samples': common,
        'early_stopping_holdout': holdout,
        'score': 'mean over leads of validation MAE gain 1 - MAE_model / MAE_constant',
        'candidates': {model: len(grid) for model, grid in grids.items()},
        'selection': {
            'tolerance': float((spec.get('selection') or {}).get('tolerance', 0.0)),
            'rule': (
                'smallest generalisation gap (train - validation gain) among '
                'candidates within `tolerance` of the highest validation gain'
            ),
        },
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


def _early_stopping_holdout(spec: dict[str, Any]) -> dict[str, Any] | None:
    """``e1_model_optimisation.early_stopping_holdout`` (None = old behaviour)."""
    raw = spec.get('early_stopping_holdout')
    if raw is None:
        return None
    fraction = float(raw.get('fraction', 0.2))
    block = int(raw.get('block_pixels', 16))
    if not 0 < fraction < 1:
        raise ValueError('early_stopping_holdout.fraction must be in (0, 1).')
    if block < 1:
        raise ValueError('early_stopping_holdout.block_pixels must be >= 1.')
    return {'fraction': fraction, 'block_pixels': block}


def _stops_early(model_config: dict[str, Any]) -> bool:
    training = model_config.get('training') or {}
    return training.get('early_stopping_patience') is not None


def _candidate_key(
    model: str, params: dict[str, Any], holdout: dict[str, Any] | None
) -> str:
    """Journal key; the holdout is part of it so old runs are not reused."""
    key = f'{model}|{json.dumps(params, sort_keys=True)}'
    if holdout is not None:
        key += f"|stop=blocks:{holdout['fraction']}:{holdout['block_pixels']}"
    return key


def _early_stopping_split(
    fit: ForecastSamples, holdout: dict[str, Any], seed: int
) -> tuple[ForecastSamples, ForecastSamples]:
    """Split a fold's fit window into fitting rows and early-stopping rows.

    Whole square pixel blocks (``block_pixels`` wide), chosen at random until
    ``fraction`` of the fit pixels is reached, are held out at every date.
    Spatial rather than temporal: a temporal holdout from the fit end would
    leave fold 1 without lead-3 fitting targets and with only lead-1
    stopping targets. Blocks limit the spatial autocorrelation between the
    two parts. The scored (later) validation is never used to pick an epoch.
    """
    block = holdout['block_pixels']
    width = fit.grid.width
    pixels = fit.pixel_indices
    columns_of_blocks = -(-width // block)
    blocks = (pixels // width // block) * columns_of_blocks + (pixels % width) // block
    unique_pixels = np.unique(pixels)
    pixel_blocks = (
        unique_pixels // width // block
    ) * columns_of_blocks + (unique_pixels % width) // block
    ids, counts = np.unique(pixel_blocks, return_counts=True)
    if ids.size < 2:
        raise ValueError('Early-stopping holdout needs at least two pixel blocks.')
    order = np.random.default_rng(seed).permutation(ids.size)
    share = np.cumsum(counts[order]) / counts.sum()
    n_held = min(int(np.searchsorted(share, holdout['fraction'])) + 1, ids.size - 1)
    held = np.isin(blocks, ids[order[:n_held]])
    parts = fit.subset(~held), fit.subset(held)
    for name, part in zip(('fitting', 'early-stopping'), parts):
        if not np.isfinite(part.targets).any():
            raise ValueError(f'Early-stopping holdout leaves no {name} targets.')
    return parts


def _select_winner(
    records: list[dict[str, Any]], selection: dict[str, Any]
) -> dict[str, Any]:
    """E1 winner: the best-generalising candidate among the near-best.

    ``selection.tolerance`` (gain units, default 0 = highest validation
    gain): every candidate whose validation gain is within the tolerance
    of the highest is considered equivalent (differences below the
    fold-to-fold noise), and the one with the smallest generalisation gap
    (train gain - validation gain) wins; ties go to higher validation gain.
    """
    tolerance = float(selection.get('tolerance', 0.0))
    if tolerance < 0:
        raise ValueError('e1_model_optimisation.selection.tolerance must be >= 0.')
    top = max(record['validation_gain'] for record in records)
    near = [r for r in records if r['validation_gain'] >= top - tolerance]

    def gap(record: dict[str, Any]) -> float:
        train = record.get('train_gain')
        return float('inf') if train is None else train - record['validation_gain']

    return min(near, key=lambda r: (gap(r), -r['validation_gain']))


def _candidate_scores(rows: list[dict[str, Any]]) -> dict[str, float | None]:
    def mean(split: str, name: str) -> float | None:
        values = [r[name] for r in rows if r['split'] == split and r[name] is not None]
        return float(np.mean(values)) if values else None

    validation, train = mean('validation', 'gain'), mean('train', 'gain')
    return {
        'validation_gain': validation,
        'train_gain': train,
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
    for record in records:  # journals written before the rename skill -> gain
        for old, new in (('validation_skill', 'validation_gain'), ('train_skill', 'train_gain')):
            if old in record:
                record[new] = record.pop(old)
        for row in record.get('rows', []):
            if 'skill' in row:
                row['gain'] = row.pop('skill')
    return {record['key']: record for record in records}


# --- E2: forecasting benchmark -----------------------------------------------------


<<<<<<< HEAD
def run_e2(plan: dict[str, Any]) -> list[dict[str, Any]]:
    """Retrain persistence and the E1-optimised models; compare per lead.

    Optional ``e2_benchmark.exploratory_horizon``: a second, separate pass at
    a longer horizon (own models, ``e2_benchmark/exploratory_h<H>/``, every
    observed row per lead, no common origins). Its longest leads rest on few
    test origins (``origin_dates`` per row) and are exploratory only.
    """
    spec = plan['e2_benchmark']
    horizon = int(spec['horizon'])
    output = output_dir(plan) / 'e2_benchmark'
    rows = _run_benchmark(
        plan, horizon, 'e2', output, bool(spec.get('common_origins'))
    )
    exploratory = spec.get('exploratory_horizon')
    if exploratory is not None and int(exploratory) > horizon:
        extra = int(exploratory)
        LOGGER.info('E2 exploratory pass at horizon %d', extra)
        _run_benchmark(
            plan, extra, f'e2h{extra}', output / f'exploratory_h{extra}', False
        )
    return rows


def _run_benchmark(
    plan: dict[str, Any],
    horizon: int,
    stage: str,
    output: Path,
    common_origins: bool,
) -> list[dict[str, Any]]:
    """Train and forecast every model at ``horizon``; write the benchmark."""
    spec = plan['e2_benchmark']
    best = json.loads(
        (output_dir(plan) / 'e1_model_optimisation' / 'best.json').read_text()
    )['best']
    # Optional e2_benchmark.selected.<model>: settings chosen by hand (for
    # example the simplest within the E1 noise) instead of the E1 winner.
    # E1 fixed settings still apply; E1 results are not changed.
    selected = spec.get('selected') or {}
    fixed = (plan.get('e1_model_optimisation') or {}).get('fixed') or {}
    used = {}
    for model_name in ('constant', *plan['models']):
        config = stage_config(plan, stage, model_name, horizon)
        if model_name != 'constant':
            if model_name in selected:
                params = {**(fixed.get(model_name) or {}), **selected[model_name]}
                source = 'e2_benchmark.selected'
            elif model_name in best:
                params, source = best[model_name]['params'], 'e1 best.json'
            else:
                raise KeyError(f'E1 has no optimised setting for {model_name}.')
            config['models'][model_name] = apply_params(
                config['models'][model_name], params
            )
            used[model_name] = {'source': source, 'params': params}
            LOGGER.info('E2 %s settings from %s: %s', model_name, source, params)
        LOGGER.info('E2 training and forecasting %s', model_name)
        run_learning(config)
        run_inference(config)

    regimes = deformation_regimes(plan)
    rows = []
    sets = evaluation_sets(plan, horizon, stage=stage, common_origins=common_origins)
    for evaluation, tables in sets.items():
        rows.extend(_benchmark_rows(evaluation, tables, horizon, regimes))
    _write_csv(output / 'benchmark.csv', rows)
    write_json(output / 'settings.json', used)
    _plot_e2(output, [row for row in rows if row['regime'] == 'all'])
    if regimes is not None:
        _plot_e2_regimes(output, rows)
    return rows


def _benchmark_rows(
    evaluation: str,
    tables: dict[str, dict[str, np.ndarray]],
    horizon: int,
    regimes: tuple[np.ndarray, dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    """Errors per regime ('all' first), lead and model on identical rows."""
    labels = ['all', *(regimes[1]['groups'] if regimes is not None else ())]
    rows = []
    for label in labels:
        for lead in range(1, horizon + 1):
            metrics = {}
            for model_name, table in tables.items():
                selected = table['lead'] == lead
                if label != 'all':
                    region = regimes[0][
                        table['row'].astype(np.int64), table['col'].astype(np.int64)
                    ]
                    selected &= region == int(label[1:])
                observed = table['observed_value'][selected]
                values = error_metrics(observed, table['predicted_value'][selected])
                values['origin_dates'] = int(
                    np.unique(
                        table['forecast_origin_date'][selected][np.isfinite(observed)]
                    ).size
                )
                metrics[model_name] = values
            persistence = metrics['constant']['mae']
            trend = metrics.get(TREND, {}).get('mae')
            for model_name, values in metrics.items():
                row = {
                    'evaluation': evaluation,
                    'regime': label,
                    'lead': lead,
                    'model': model_name,
                    **values,
                    'gain_vs_constant': _gain(values['mae'], persistence),
                }
                if TREND in metrics:
                    row['gain_vs_trend'] = _gain(values['mae'], trend)
                rows.append(row)
    return rows


def _gain(mae: float | None, reference: float | None) -> float | None:
    """``1 - MAE / MAE_reference``; None when undefined."""
    if mae is None or not reference:
        return None
    return 1.0 - mae / reference


def deformation_regimes(
    plan: dict[str, Any],
) -> tuple[np.ndarray, dict[str, Any]] | None:
    """Regime per pixel from the training-period rate; None without ``regimes``.

    ``regimes.period``: ``train`` (default; the temporal training split of
    the calibration window) or ``calibration``. ``smoothing_radius_m``
    (median of the neighbouring rates, default 0 = per pixel) and
    ``min_region_m2`` (merge smaller connected regions into their
    neighbours, default 0) make the regimes spatially coherent strata.
    Writes ``regimes/``: ``regimes.tif`` (0 none, 1..3 = G1..G3),
    ``regime_rate.tif`` (classified, smoothed rate per year),
    ``pixel_rate.tif`` (per-pixel rate), ``regimes.json`` and ``regimes.png``.
    """
    spec = plan.get('regimes')
    if not spec:
        return None
    ctx = MapContext.from_config(stage_config(plan, 'e2', 'constant', 1))
    loaded = load_kv_features(ctx)
    start, end = resolve_windows(ctx, loaded.dates)['calibration']
    period = str(spec.get('period', 'train'))
    split = ctx.dataset.get('split') or {}
    if period == 'train':
        if split.get('method', 'temporal') != 'temporal':
            raise ValueError('regimes.period train needs a temporal split.')
        end = start + int((end - start) * float(split.get('train_ratio', 0.7)))
    elif period != 'calibration':
        raise ValueError('regimes.period must be train or calibration.')
    rate, valid_fraction = pixel_rates(
        loaded.features[ctx.target_feature], loaded.dates, start, end
    )
    pixel_size = abs(float(loaded.grid.transform.a))
    radius_m = float(spec.get('smoothing_radius_m', 0.0))
    region_m2 = float(spec.get('min_region_m2', 0.0))
    group, summary, classified = assign_regimes(
        rate,
        valid_fraction,
        loaded.mask,
        float(spec.get('min_valid_fraction', 0.8)),
        tuple(spec.get('quantiles', (1 / 3, 2 / 3))),
        smoothing_radius=int(round(radius_m / pixel_size)),
        min_region_pixels=int(np.ceil(region_m2 / pixel_size**2)),
    )
    summary.update(
        {
            'period': period,
            'first_date': loaded.dates[start],
            'last_date': loaded.dates[end - 1],
            'acquisitions': end - start,
            'rate_units': f'{ctx.dataset.get("target_units", "")}/year',
            'pixel_size_m': pixel_size,
            'smoothing_radius_m': radius_m,
            'min_region_m2': region_m2,
        }
    )
    output = output_dir(plan) / 'regimes'
    write_json(output / 'regimes.json', summary)
    _write_regime_rasters(output, loaded.grid, group, classified, rate)
    _plot_regimes(output, group, classified, summary)
    for name, entry in summary['groups'].items():
        LOGGER.info(
            'Regime %s: %d pixels in %d regions, |rate| %.3g-%.3g %s',
            name,
            entry['pixels'],
            entry['regions'],
            *entry.get('abs_rate_range', (np.nan, np.nan)),
            summary['rate_units'],
        )
    return group, summary


def _write_regime_rasters(
    output: Path, grid: Any, group: np.ndarray, classified: np.ndarray, rate: np.ndarray
) -> None:
    import rasterio

    profile = {
        'driver': 'GTiff',
        'height': group.shape[0],
        'width': group.shape[1],
        'count': 1,
        'crs': grid.crs,
        'transform': grid.transform,
    }
    with rasterio.open(
        output / 'regimes.tif', 'w', dtype='uint8', nodata=0, **profile
    ) as target:
        target.write(group.astype(np.uint8), 1)
    for name, values in (('regime_rate.tif', classified), ('pixel_rate.tif', rate)):
        with rasterio.open(
            output / name, 'w', dtype='float32', nodata=np.nan, **profile
        ) as target:
            target.write(np.where(group > 0, values, np.nan).astype(np.float32), 1)
=======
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
>>>>>>> b3828fa28d79a7cfa55b729eea261d8106f3a6c2


@dataclass(frozen=True)
class _TargetStack:
    features: np.ndarray  # (time, height, width) target values
    dates: tuple[str, ...]


def evaluation_sets(
    plan: dict[str, Any],
<<<<<<< HEAD
    horizon: int,
    stage: str = 'e2',
    common_origins: bool | None = None,
) -> dict[str, dict[str, dict[str, np.ndarray]]]:
    """E2 residual tables on identical rows per evaluation set.
=======
) -> dict[str, dict[int, dict[str, dict[str, np.ndarray]]]]:
    """E2 residual tables on identical rows: ``{evaluation: {lead: {run: table}}}``.
>>>>>>> b3828fa28d79a7cfa55b729eea261d8106f3a6c2

    ``test``: held-out normal test split of the calibration window (the E2
    population). ``monitoring`` (optional, ``e2_benchmark.evaluations``):
    forecasts issued on or after the calibration end with targets in the
    monitoring window. At each lead, rows are intersected over every run
    that forecasts the lead, then over the defined baselines.
    """
<<<<<<< HEAD
    models = ('constant', *plan['models'])
    contexts = {
        name: MapContext.from_config(stage_config(plan, stage, name, horizon))
        for name in models
    }
=======
    spec = plan['e2_benchmark']
    runs = e2_runs(plan)
    contexts = {run.key: MapContext.from_config(run_config(plan, run)) for run in runs}
>>>>>>> b3828fa28d79a7cfa55b729eea261d8106f3a6c2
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
<<<<<<< HEAD
    if common_origins is None:
        common_origins = bool((plan.get('e2_benchmark') or {}).get('common_origins'))
=======
    evaluations = [str(name) for name in spec.get('evaluations') or ['test']]
    unknown = [name for name in evaluations if name not in selectors]
    if unknown:
        raise ValueError(f'e2_benchmark.evaluations must be among {list(selectors)}.')
>>>>>>> b3828fa28d79a7cfa55b729eea261d8106f3a6c2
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
<<<<<<< HEAD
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
        if common_origins:
            aligned = _common_origins(aligned, horizon)
        if aligned['constant']['lead'].size == 0:
            LOGGER.warning('E2/E3 evaluation set %s has no common rows.', evaluation)
        result[evaluation] = aligned
    return result


def _common_origins(
    aligned: dict[str, dict[str, np.ndarray]], horizon: int
) -> dict[str, dict[str, np.ndarray]]:
    """Keep (pixel, origin) pairs observed at every lead 1..horizon.

    Tables are row-aligned across models, so one selection serves all.
    """
    reference = aligned['constant']
    pair = (
        reference['forecast_origin_date'].astype('datetime64[D]').astype(np.int64)
        << 32
    ) + reference['series_id'].astype(np.int64)
    observed = np.isfinite(reference['observed_value'])
    keys, inverse = np.unique(pair, return_inverse=True)
    leads = np.zeros(keys.size, dtype=np.int64)
    np.add.at(leads, inverse, observed.astype(np.int64))
    keep = leads[inverse] == horizon
    LOGGER.info(
        'Common origins: %d of %d (pixel, origin) pairs observed at all %d leads.',
        int(np.count_nonzero(leads == horizon)),
        keys.size,
        horizon,
    )
    return {
        name: {key: values[keep] for key, values in table.items()}
        for name, table in aligned.items()
    }
=======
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
>>>>>>> b3828fa28d79a7cfa55b729eea261d8106f3a6c2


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
<<<<<<< HEAD
    """Split-conformal prediction intervals per model, lead and regime.

    ``e3_uncertainty``:

    - ``interval_levels``: nominal levels, e.g. ``[0.9]``.
    - ``calibration``: ``validation`` (default) or ``test``: the residuals
      (observed - predicted) whose quantiles give the interval offsets. With
      ``test`` the intervals are evaluated on monitoring only.
    - ``by_regime`` (default true when the plan has ``regimes``): offsets per
      regime and lead (Mondrian conformal), so fast-moving areas get wider
      intervals. Pixels without a regime use the pooled offsets.

    Interval: ``predicted + [q_(alpha/2), q_(1-alpha/2)]`` of the calibration
    residuals of the same model, lead (and regime). Writes ``intervals.csv``
    (coverage, width, Winkler score per evaluation, regime, model, lead,
    level), ``interval_offsets.csv``, ``reliability.png``,
    ``interval_width.png`` and ``forecast_intervals.png`` (fan charts).
    """
    spec = plan['e3_uncertainty']
    horizon = int(plan['e2_benchmark']['horizon'])
    levels = sorted(float(level) for level in spec['interval_levels'])
    calibration = str(spec.get('calibration', 'validation'))
    if calibration not in ('validation', 'test'):
        raise ValueError('e3_uncertainty.calibration must be validation or test.')
    output = output_dir(plan) / 'e3_uncertainty'
    regimes = deformation_regimes(plan) if spec.get('by_regime', True) else None
    group_map = None if regimes is None else regimes[0]
    labels = ['all', *(regimes[1]['groups'] if regimes is not None else ())]
    models = ('constant', *plan['models'])

    sets = evaluation_sets(plan, horizon)
    if calibration == 'test':
        # All test rows calibrate (no common-origin restriction); evaluation
        # on monitoring only, which no fitting or calibration step has seen.
        calibration_tables = evaluation_sets(plan, horizon, common_origins=False)['test']
        sets = {name: tables for name, tables in sets.items() if name != 'test'}
    else:
        calibration_tables = {}
        for model_name in models:
            ctx = MapContext.from_config(stage_config(plan, 'e2', model_name, horizon))
            table = read_table(ctx.forecast_dir / 'residuals')
            chosen = table['sample_role'] == 'validation'
            calibration_tables[model_name] = {k: v[chosen] for k, v in table.items()}

    offsets, offset_rows = {}, []
    for model_name in models:
        table = calibration_tables[model_name]
        residual = table['observed_value'] - table['predicted_value']
        region = _regime_of(table, group_map)
        for lead in range(1, horizon + 1):
            at_lead = (table['lead'] == lead) & np.isfinite(residual)
            for label in labels:
                chosen = at_lead if label == 'all' else at_lead & (region == int(label[1:]))
                values = residual[chosen]
                for level in levels:
                    alpha = 1.0 - level
                    low, high = (
                        np.quantile(values, [alpha / 2, 1 - alpha / 2])
                        if values.size
                        else (np.nan, np.nan)
                    )
                    offsets[(model_name, lead, label, level)] = (float(low), float(high))
                    offset_rows.append(
                        {
                            'calibration': calibration,
                            'model': model_name,
                            'regime': label,
                            'lead': lead,
                            'nominal_level': level,
                            'lower_offset': float(low),
                            'upper_offset': float(high),
                            'width': float(high - low),
                            'residuals': int(values.size),
                            'origin_dates': int(
                                np.unique(table['forecast_origin_date'][chosen]).size
                            ),
=======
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
>>>>>>> b3828fa28d79a7cfa55b729eea261d8106f3a6c2
                        }
                    )

    rows = []
    for evaluation, tables in sets.items():
        for model_name in models:
            table = tables[model_name]
            region = _regime_of(table, group_map)
            observed, predicted = table['observed_value'], table['predicted_value']
            for lead in range(1, horizon + 1):
                at_lead = table['lead'] == lead
                for level in levels:
                    lower, upper = _interval_bounds(
                        predicted, region, offsets, model_name, lead, level, labels
                    )
                    for label in labels:
                        chosen = (
                            at_lead if label == 'all' else at_lead & (region == int(label[1:]))
                        )
                        scores = interval_metrics(
                            observed[chosen], lower[chosen], upper[chosen]
                        )
                        rows.append(
                            {
                                'evaluation': evaluation,
                                'calibration': calibration,
                                'regime': label,
                                'model': model_name,
                                'lead': lead,
                                'nominal_level': level,
                                **scores,
                                'coverage_error': None
                                if scores['interval_coverage'] is None
                                else scores['interval_coverage'] - level,
                                'interval_score': _interval_score(
                                    observed[chosen], lower[chosen], upper[chosen], 1.0 - level
                                ),
                                'valid_count': int(
                                    np.count_nonzero(np.isfinite(observed[chosen]))
                                ),
                            }
                        )
    _write_csv(output / 'intervals.csv', rows)
<<<<<<< HEAD
    _write_csv(output / 'interval_offsets.csv', offset_rows)
    if spec.get('anomaly'):
        anomalous_fraction(
            plan, output, spec['anomaly'], calibration, calibration_tables,
            models, labels, group_map, horizon,
        )
    _plot_e3(output, [row for row in rows if row['regime'] == 'all'], levels)
    _plot_e3_width(output, offset_rows, rows, levels[-1])
    figure_set = 'monitoring' if 'monitoring' in sets else next(iter(sets))
    _plot_e3_fans(
        plan,
        output,
        sets[figure_set],
        figure_set,
        models,
        offsets,
        labels,
        group_map,
        levels,
        horizon,
        spec.get('figure') or {},
    )
    return rows


def anomalous_fraction(
    plan: dict[str, Any],
    output: Path,
    spec: dict[str, Any],
    calibration: str,
    calibration_tables: dict[str, dict[str, np.ndarray]],
    models: tuple[str, ...],
    labels: list[str],
    group_map: np.ndarray | None,
    horizon: int,
) -> list[dict[str, Any]]:
    """Anomalous fraction for one warning lead or a list (``anomaly.lead``).

    Each lead is evaluated on its own (thresholds from the calibration
    residuals at that lead). Writes ``anomalous_fraction.csv`` (all leads),
    ``anomalous_fraction_lead<k>.png`` per lead and, for several leads,
    ``anomalous_fraction_leads.png``: the failure zone (else all pixels),
    one panel per model, one line per lead. A short lead lets the
    reference follow the anomaly (each origin starts from the latest
    observation); a longer lead accumulates the departure over more steps.
    """
    raw = spec.get('lead', horizon)
    leads = sorted({int(value) for value in (raw if isinstance(raw, list) else [raw])})
    result = []
    for lead in leads:
        result.extend(
            _anomalous_fraction_lead(
                plan,
                output,
                {**spec, 'lead': lead},
                calibration,
                calibration_tables,
                models,
                labels,
                group_map,
                horizon,
            )
        )
    _write_csv(output / 'anomalous_fraction.csv', result)
    if len(leads) > 1:
        ctx = MapContext.from_config(stage_config(plan, 'e2', 'constant', horizon))
        _plot_anomalous_fraction_leads(
            output,
            result,
            _reference_rate(spec),
            str(ctx.dataset['temporal_windows']['calibration']['end_date']),
            spec.get('failure_date'),
        )
    return result


def _anomalous_fraction_lead(
    plan: dict[str, Any],
    output: Path,
    spec: dict[str, Any],
    calibration: str,
    calibration_tables: dict[str, dict[str, np.ndarray]],
    models: tuple[str, ...],
    labels: list[str],
    group_map: np.ndarray | None,
    horizon: int,
) -> list[dict[str, Any]]:
    """Share of anomalous pixels per target date at one forecast lead.

    ``e3_uncertainty.anomaly``:

    - ``lead`` (warning lead time in acquisitions, default the E2 horizon):
      each observation is compared with the forecast issued ``lead``
      acquisitions earlier, so the model inputs end before the anomaly.
    - Level-1 anomaly: standardised residual
      ``z = (observed - forecast - mu) / sigma`` beyond the threshold, with
      ``mu`` and ``sigma`` the mean and standard deviation of the
      calibration-split residuals (same split as the intervals) of the same
      model, lead and regime (``center: false`` sets ``mu = 0``).
    - ``scale``: ``std`` (default; mean and standard deviation) or ``mad``
      (median and ``1.4826 x`` median absolute deviation: equals the standard
      deviation for Gaussian residuals, but a few extreme calibration
      residuals do not widen it).
    - ``z_threshold``: fixed threshold on ``|z|`` (e.g. 2 or 3). Without it,
      ``false_positive_rate`` (default 0.05) sets the threshold per model and
      lead as the quantile of the calibration ``|z|``, so every model flags
      that share of normal pixels (same false-alert rate).
    - ``direction``: ``two-sided`` (``|z|``, default), ``negative`` (``z``
      below ``-threshold``, observed below the forecast, e.g. movement away
      from the satellite) or ``positive``.
    - ``failure_zone``: optional polygon file (relative paths from the
      dataset ``experiment_dir``); ``failure_date``: optional, marked.

    Writes ``anomalous_fraction.csv`` (target date, segment, model, area,
    pixels, anomalous, fraction) and ``anomalous_fraction_lead<k>.png``.
    Areas: all pixels, each regime and the failure zone. Segments: the
    calibration split (expected ~ false_positive_rate) and monitoring.
    """
    lead = int(spec.get('lead', horizon))
    if not 1 <= lead <= horizon:
        raise ValueError(f'e3_uncertainty.anomaly.lead must be in 1..{horizon}.')
    rate = float(spec.get('false_positive_rate', 0.05))
    if not 0 < rate < 1:
        raise ValueError('e3_uncertainty.anomaly.false_positive_rate must be in (0, 1).')
    direction = str(spec.get('direction', 'two-sided'))
    if direction not in ('two-sided', 'negative', 'positive'):
        raise ValueError('anomaly.direction must be two-sided, negative or positive.')
    center = bool(spec.get('center', True))
    scale = str(spec.get('scale', 'std'))
    if scale not in ('std', 'mad'):
        raise ValueError('anomaly.scale must be std or mad.')
    fixed = spec.get('z_threshold')

    def score(z: np.ndarray) -> np.ndarray:
        # Larger = more anomalous in the chosen direction.
        return {'two-sided': np.abs(z), 'negative': -z, 'positive': z}[direction]

    # mu, sigma per model and regime ('all' for pixels without a regime);
    # one z threshold per model (fixed, or from the false-positive rate).
    stats, z_limit, threshold_rows = {}, {}, []
    for name in models:
        table = calibration_tables[name]
        residual = table['observed_value'] - table['predicted_value']
        region = _regime_of(table, group_map)
        at = (table['lead'] == lead) & np.isfinite(residual)
        for label in labels:
            chosen = at if label == 'all' else at & (region == int(label[1:]))
            values = residual[chosen]
            if values.size < 2:
                mu, sigma = 0.0, np.nan
            elif scale == 'mad':
                median = float(np.median(values))
                mu = median if center else 0.0
                sigma = 1.4826 * float(np.median(np.abs(values - median)))
            else:
                mu = float(np.mean(values)) if center else 0.0
                sigma = float(np.std(values, ddof=1))
            stats[(name, label)] = (mu, sigma)
        z_calibration = _standardised(residual[at], region[at], stats, name, labels)
        z_limit[name] = (
            float(fixed)
            if fixed is not None
            else float(np.quantile(score(z_calibration), 1 - rate))
        )
        for label in labels:
            mu, sigma = stats[(name, label)]
            chosen = region[at] == int(label[1:]) if label != 'all' else np.ones(z_calibration.size, bool)
            threshold_rows.append(
                {
                    'model': name,
                    'lead': lead,
                    'regime': label,
                    'mu': mu,
                    'sigma': sigma,
                    'scale': scale,
                    'z_threshold': z_limit[name],
                    'direction': direction,
                    'calibration_flag_rate': float(
                        np.mean(score(z_calibration[chosen]) > z_limit[name])
                    )
                    if np.any(chosen)
                    else None,
                }
            )

    ctx = MapContext.from_config(stage_config(plan, 'e2', 'constant', horizon))
    zone = None
    if spec.get('failure_zone'):
        zone = _failure_zone_mask(ctx, str(spec['failure_zone']))

    # Rows at this lead: calibration split (reference) and every monitoring
    # target date, aligned across models on (pixel, origin).
    tables = {}
    for name in models:
        model_ctx = MapContext.from_config(stage_config(plan, 'e2', name, horizon))
        table = read_table(model_ctx.forecast_dir / 'residuals')
        segment = np.where(
            table['sample_role'] == calibration,
            calibration,
            np.where(table['period'] == 'monitoring', 'monitoring', ''),
        )
        keep = (table['lead'] == lead) & (segment != '')
        tables[name] = {k: v[keep] for k, v in table.items()}
        tables[name]['segment'] = segment[keep]
    common = None
    for table in tables.values():
        common = row_keys(table) if common is None else np.intersect1d(common, row_keys(table))
    for name, table in tables.items():
        keys = row_keys(table)
        order = np.argsort(keys)
        position = order[np.searchsorted(keys[order], common)]
        tables[name] = {k: v[position] for k, v in table.items()}

    reference = tables['constant']
    region = _regime_of(reference, group_map)
    rows_index = reference['row'].astype(np.int64)
    cols_index = reference['col'].astype(np.int64)
    in_zone = None if zone is None else zone[rows_index, cols_index]
    observed_all = np.ones(region.size, bool)
    for table in tables.values():
        observed_all &= np.isfinite(table['observed_value']) & np.isfinite(
            table['predicted_value']
        )
    areas = {'all': np.ones(region.size, bool)}
    for label in labels[1:]:
        areas[label] = region == int(label[1:])
    if in_zone is not None:
        areas['failure zone'] = in_zone
    target_date = reference['target_date']
    dates = np.unique(target_date[observed_all])

    result = []
    for name in models:
        table = tables[name]
        residual = table['observed_value'] - table['predicted_value']
        z = _standardised(residual, region, stats, name, labels)
        flagged = score(z) > z_limit[name]
        for area, members in areas.items():
            chosen = members & observed_all
            for date in dates:
                at = chosen & (target_date == date)
                count = int(np.count_nonzero(at))
                if not count:
                    continue
                anomalous = int(np.count_nonzero(flagged & at))
                result.append(
                    {
                        'target_date': str(date),
                        'segment': str(table['segment'][at][0]),
                        'model': name,
                        'lead': lead,
                        'area': area,
                        'pixels': count,
                        'anomalous': anomalous,
                        'fraction': anomalous / count,
                        'z_threshold': z_limit[name],
                        'false_positive_rate': None if fixed is not None else rate,
                        'direction': direction,
                    }
                )
    _write_csv(output / f'anomaly_thresholds_lead{lead}.csv', threshold_rows)
    _plot_anomalous_fraction(
        output,
        result,
        lead,
        _reference_rate(spec),
        str(ctx.dataset['temporal_windows']['calibration']['end_date']),
        spec.get('failure_date'),
    )
    return result


def _reference_rate(spec: dict[str, Any]) -> tuple[float, str]:
    """Expected share of normal pixels flagged, for the dashed plot line."""
    fixed = spec.get('z_threshold')
    if fixed is None:
        rate = float(spec.get('false_positive_rate', 0.05))
        return rate, f'false-positive rate {rate:.0%}'
    import math

    z = float(fixed)
    tail = math.erfc(z / math.sqrt(2.0))  # two-sided Gaussian P(|z| > z)
    if str(spec.get('direction', 'two-sided')) != 'two-sided':
        tail /= 2.0
    return tail, f'|z| > {z:g}: {tail:.1%} if Gaussian'


def _standardised(
    residual: np.ndarray,
    region: np.ndarray,
    stats: dict[tuple[str, str], tuple[float, float]],
    name: str,
    labels: list[str],
) -> np.ndarray:
    """z = (residual - mu) / sigma with the statistics of each row's regime."""
    mu = np.full(residual.shape, stats[(name, 'all')][0])
    sigma = np.full(residual.shape, stats[(name, 'all')][1])
    for label in labels[1:]:
        own = region == int(label[1:])
        mu[own], sigma[own] = stats[(name, label)]
    with np.errstate(invalid='ignore', divide='ignore'):
        return (residual - mu) / sigma


def _failure_zone_mask(ctx: MapContext, path: str) -> np.ndarray:
    """Rasterise the failure-zone polygon(s) onto the forecast grid."""
    import geopandas as gpd
    from rasterio.features import rasterize

    file = Path(path)
    if not file.is_absolute():
        file = Path(ctx.dataset['experiment_dir']) / file
    loaded = load_kv_features(ctx)
    grid = loaded.grid
    shapes = gpd.read_file(file).to_crs(grid.crs).geometry
    return rasterize(
        shapes,
        out_shape=(grid.height, grid.width),
        transform=grid.transform,
        fill=0,
        default_value=1,
        dtype='uint8',
    ).astype(bool)


def _regime_of(
    table: dict[str, np.ndarray], group_map: np.ndarray | None
) -> np.ndarray:
    """Regime number per row (0 = none) from the regime raster."""
    if group_map is None:
        return np.zeros(table['lead'].size, dtype=np.int64)
    return group_map[
        table['row'].astype(np.int64), table['col'].astype(np.int64)
    ].astype(np.int64)


def _interval_bounds(
    predicted: np.ndarray,
    region: np.ndarray,
    offsets: dict[tuple[str, int, str, float], tuple[float, float]],
    model_name: str,
    lead: int,
    level: float,
    labels: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Per-row bounds: the regime's offsets, pooled offsets without a regime."""
    low_all, high_all = offsets[(model_name, lead, 'all', level)]
    low = np.full(predicted.shape, low_all)
    high = np.full(predicted.shape, high_all)
    for label in labels[1:]:
        own = region == int(label[1:])
        low[own], high[own] = offsets[(model_name, lead, label, level)]
    return predicted + low, predicted + high
=======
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
>>>>>>> b3828fa28d79a7cfa55b729eea261d8106f3a6c2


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


<<<<<<< HEAD
# --- E4: added value of machine learning ------------------------------------------


def run_e4(plan: dict[str, Any]) -> list[dict[str, Any]]:
    """MAE gain of learned models over the references, per regime and lead.

    Reads ``e2_benchmark/benchmark.csv``; no training. ``e4_added_value``:
    ``references`` (default constant), ``leads`` (default
    all), ``colour_limits`` (default [-0.5, 0.5]).
    """
    spec = plan.get('e4_added_value') or {}
    source = output_dir(plan) / 'e2_benchmark' / 'benchmark.csv'
    if not source.is_file():
        raise FileNotFoundError(f'E4 needs the E2 benchmark: {source}')
    with source.open(encoding='utf-8') as stream:
        benchmark = list(csv.DictReader(stream))
    if 'regime' not in benchmark[0]:
        raise ValueError('The E2 benchmark predates regimes; rerun E2.')
    mae = {
        (row['evaluation'], row['regime'], int(row['lead']), row['model']): (
            float(row['mae']) if row['mae'] else None
        )
        for row in benchmark
    }
    models_present = {row['model'] for row in benchmark}
    references = []
    for name in spec.get('references', ['constant']):
        if name in models_present:
            references.append(name)
        else:
            LOGGER.warning('E4: reference %s is not in the E2 benchmark; skipped.', name)
    learned = [name for name in spec.get('models', plan['models']) if name in models_present]
    leads = sorted(
        {int(row['lead']) for row in benchmark}
        if spec.get('leads') is None
        else {int(lead) for lead in spec['leads']}
    )
    regimes = list(dict.fromkeys(row['regime'] for row in benchmark))
    regimes = [label for label in regimes if label != 'all'] or ['all']
    evaluations = list(dict.fromkeys(row['evaluation'] for row in benchmark))
    rows = []
    for evaluation in evaluations:
        for model_name in learned:
            for reference in references:
                for regime in regimes:
                    for lead in leads:
                        own = mae.get((evaluation, regime, lead, model_name))
                        base = mae.get((evaluation, regime, lead, reference))
                        rows.append(
                            {
                                'evaluation': evaluation,
                                'model': model_name,
                                'reference': reference,
                                'regime': regime,
                                'lead': lead,
                                'mae_model': own,
                                'mae_reference': base,
                                'gain': _gain(own, base),
                            }
                        )
    output = output_dir(plan) / 'e4_added_value'
    _write_csv(output / 'gain.csv', rows)
    limits = [float(value) for value in spec.get('colour_limits', [-0.5, 0.5])]
    for evaluation in evaluations:
        _plot_e4(
            output / f'gain_heatmaps_{evaluation}.png',
            [row for row in rows if row['evaluation'] == evaluation],
            learned,
            references,
            regimes,
            leads,
            limits,
            evaluation,
=======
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
>>>>>>> b3828fa28d79a7cfa55b729eea261d8106f3a6c2
        )
    return rows


<<<<<<< HEAD
=======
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


>>>>>>> b3828fa28d79a7cfa55b729eea261d8106f3a6c2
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
    """RQ2: validation MAE gain vs look-back. RQ4: train/validation gain vs complexity."""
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
            [row['validation_gain'] for row in own],
            color='lightgrey',
            label='all candidates',
        )
        for name, pick in (('best', max), ('median', np.median)):
            values = [
                pick([r['validation_gain'] for r in own if r['look_back'] == lb])
                for lb in look_backs
            ]
            axis.plot(look_backs, values, marker='o', label=name)
        axis.axhline(0.0, color='grey', linestyle='--', label='constant')
        axis.set_title(model)
        axis.set_xlabel('look-back (acquisitions)')
        axis.set_xticks(look_backs)
        axis.legend(fontsize=8)
    axes[0][0].set_ylabel('validation MAE gain (mean over leads)')
    figure.tight_layout()
    figure.savefig(output / 'gain_vs_look_back.png', dpi=150)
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
        best = max(own, key=lambda row: row['validation_gain'])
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
            axis.plot(x, [r['validation_gain'] for r in line], marker='o', label=label)
            axis.plot(
                x,
                [r['train_gain'] for r in line],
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
        axis.set_ylabel('MAE gain (mean over leads)')
        axis.set_ylim(0.0, 1.0)  # same scale for both models; 1 = error-free
        axis.legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(output / 'gain_vs_complexity.png', dpi=150)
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


<<<<<<< HEAD
def _plot_e3_width(
    output: Path,
    offset_rows: list[dict[str, Any]],
    rows: list[dict[str, Any]],
    level: float,
) -> None:
    """Interval width (top) and coverage (bottom) by lead, one panel per regime."""
    plt = _pyplot()
    labels = list(dict.fromkeys(row['regime'] for row in offset_rows))
    evaluations = list(dict.fromkeys(row['evaluation'] for row in rows))
    figure, axes = plt.subplots(
        1 + len(evaluations),
        len(labels),
        figsize=(4.2 * len(labels), 3.4 * (1 + len(evaluations))),
        squeeze=False,
        sharex=True,
    )
    for column, label in enumerate(labels):
        top = axes[0][column]
        for model in dict.fromkeys(row['model'] for row in offset_rows):
            own = [
                r
                for r in offset_rows
                if r['regime'] == label and r['model'] == model and r['nominal_level'] == level
            ]
            top.plot([r['lead'] for r in own], [r['width'] for r in own], marker='o', label=model)
        top.set_title(f'{label}: {level:.0%} interval width')
        top.set_ylabel('width (target units)')
        top.set_ylim(bottom=0)
        top.legend(fontsize=8)
        for offset, evaluation in enumerate(evaluations, 1):
            axis = axes[offset][column]
            for model in dict.fromkeys(row['model'] for row in rows):
                own = [
                    r
                    for r in rows
                    if r['evaluation'] == evaluation
                    and r['regime'] == label
                    and r['model'] == model
                    and r['nominal_level'] == level
                ]
                axis.plot(
                    [r['lead'] for r in own],
                    [np.nan if r['interval_coverage'] is None else r['interval_coverage'] for r in own],
                    marker='o',
                    label=model,
                )
            axis.axhline(level, color='grey', linestyle='--')
            axis.set_ylim(0, 1.0)
            axis.set_title(f'{label}: coverage on {evaluation}')
            axis.set_ylabel('empirical coverage')
        axes[-1][column].set_xlabel('lead (acquisitions)')
    figure.tight_layout()
    figure.savefig(output / 'interval_width.png', dpi=150)
    plt.close(figure)


def _plot_e3_fans(
    plan: dict[str, Any],
    output: Path,
    tables: dict[str, dict[str, np.ndarray]],
    evaluation: str,
    models: tuple[str, ...],
    offsets: dict[tuple[str, int, str, float], tuple[float, float]],
    labels: list[str],
    group_map: np.ndarray | None,
    levels: list[float],
    horizon: int,
    figure_spec: dict[str, Any],
) -> None:
    """Fan charts: one representative pixel per regime (rows) x model (columns).

    Origin: ``e3_uncertainty.figure.origin_date`` or the latest origin of the
    evaluation set at which every regime has a pixel observed at every lead
    in every model. Pixel: the one whose observed change over the horizon
    is closest to its regime's median change at that origin. History:
    ``figure.history`` acquisitions (default 12) before the origin.
    """
    reference = tables['constant']
    region = _regime_of(reference, group_map)
    complete = np.ones(reference['lead'].size, dtype=bool)
    for name in models:
        complete &= np.isfinite(tables[name]['observed_value'])
        complete &= np.isfinite(tables[name]['predicted_value'])
    origin = reference['forecast_origin_date']
    series = reference['series_id'].astype(np.int64)
    pair = np.char.add(np.char.add(origin.astype(str), '|'), series.astype(str))
    keys, inverse = np.unique(pair, return_inverse=True)
    counts = np.zeros(keys.size, dtype=np.int64)
    np.add.at(counts, inverse, complete.astype(np.int64))
    full = counts[inverse] == horizon
    rows_labels = labels[1:] if len(labels) > 1 else ['all']

    def in_label(label: str) -> np.ndarray:
        return np.ones(region.size, bool) if label == 'all' else region == int(label[1:])

    chosen_origin = figure_spec.get('origin_date')
    if chosen_origin is None:
        candidates = sorted(np.unique(origin[full]), reverse=True)
        chosen_origin = next(
            (
                date
                for date in candidates
                if all(np.any(full & (origin == date) & in_label(lb)) for lb in rows_labels)
            ),
            None,
        )
    if chosen_origin is None:
        LOGGER.warning('E3 fan chart: no origin with complete forecasts in every regime.')
        return
    chosen_origin = str(chosen_origin)
    ctx = MapContext.from_config(stage_config(plan, 'e2', 'constant', horizon))
    loaded = load_kv_features(ctx)
    stack = loaded.features[ctx.target_feature]
    dates = np.asarray(loaded.dates, dtype='datetime64[D]')
    position = {value: index for index, value in enumerate(loaded.dates)}
    if chosen_origin not in position:
        raise ValueError(f'E3 figure origin {chosen_origin} is not an acquisition date.')
    o = position[chosen_origin]
    history = int(figure_spec.get('history', 12))
    units = ctx.dataset.get('target_units', '')

    plt = _pyplot()
    figure, axes = plt.subplots(
        len(rows_labels),
        len(models),
        figsize=(4.2 * len(models), 3.3 * len(rows_labels)),
        squeeze=False,
    )
    shades = np.linspace(0.18, 0.4, len(levels))  # widest level (first) lightest
    for row_index, label in enumerate(rows_labels):
        at = full & (origin == chosen_origin) & in_label(label)
        last = at & (reference['lead'] == horizon)
        change = reference['observed_value'][last] - reference['persistence_value'][last]
        if change.size == 0:
            continue
        pick = int(np.argmin(np.abs(change - np.median(change))))
        pixel = int(series[last][pick])
        r, c = divmod(pixel, stack.shape[2])
        span = slice(max(o - history, 0), min(o + horizon + 1, stack.shape[0]))
        for column, name in enumerate(models):
            axis = axes[row_index][column]
            table = tables[name]
            own = at & (series == pixel)
            order = np.argsort(table['lead'][own])
            leads = table['lead'][own][order].astype(int)
            target_dates = table['target_date'][own][order].astype('datetime64[D]')
            predicted = table['predicted_value'][own][order]
            observed_future = table['observed_value'][own][order]
            anchor = float(table['persistence_value'][own][0])
            fan_dates = np.concatenate([[dates[o]], target_dates])
            axis.plot(dates[span], stack[span, r, c], color='black', lw=1.2, label='observed')
            axis.plot(target_dates, observed_future, 'o', color='black', ms=3)
            for level, alpha in zip(levels[::-1], shades):
                bounds = [
                    offsets[(name, lead, label if label != 'all' else 'all', level)]
                    for lead in leads
                ]
                low = predicted + np.array([b[0] for b in bounds])
                high = predicted + np.array([b[1] for b in bounds])
                axis.fill_between(
                    fan_dates,
                    np.concatenate([[anchor], low]),
                    np.concatenate([[anchor], high]),
                    color='tab:blue',
                    alpha=alpha,
                    lw=0,
                    label=f'{level:.0%} interval',
                )
            axis.plot(
                fan_dates,
                np.concatenate([[anchor], predicted]),
                '--',
                color='tab:blue',
                lw=1.5,
                label='forecast',
            )
            axis.axvline(dates[o], color='grey', linestyle=':', lw=1)
            axis.set_title(f'{name}, {label} (pixel {r},{c})', fontsize=10)
            axis.tick_params(axis='x', labelrotation=30, labelsize=8)
            if column == 0:
                axis.set_ylabel(f'LOS displacement ({units})')
        # Same y-range per regime row, so the models are directly comparable.
        limits = [a.get_ylim() for a in axes[row_index]]
        for a in axes[row_index]:
            a.set_ylim(min(lo for lo, _ in limits), max(hi for _, hi in limits))
    axes[0][0].legend(fontsize=7, loc='best')
    figure.suptitle(
        f'Forecasts with prediction intervals, {evaluation}, issued {chosen_origin}',
        fontsize=11,
    )
    figure.tight_layout()
    figure.savefig(output / 'forecast_intervals.png', dpi=150)
    plt.close(figure)


def _plot_anomalous_fraction(
    output: Path,
    rows: list[dict[str, Any]],
    lead: int,
    reference: tuple[float, str],
    calibration_end: str,
    failure_date: str | None,
) -> None:
    """Anomalous fraction over target dates, one panel per area."""
    plt = _pyplot()
    areas = list(dict.fromkeys(row['area'] for row in rows))
    figure, axes = plt.subplots(
        len(areas), 1, figsize=(10, 2.6 * len(areas)), squeeze=False, sharex=True
    )
    for axis, area in zip(axes[:, 0], areas):
        own = [row for row in rows if row['area'] == area]
        for model in dict.fromkeys(row['model'] for row in own):
            series = sorted(
                (np.datetime64(r['target_date']), r['fraction'])
                for r in own
                if r['model'] == model
            )
            axis.plot(
                [d for d, _ in series], [f for _, f in series], marker='o', ms=3, label=model
            )
        axis.axhline(reference[0], color='grey', linestyle='--', lw=1, label=reference[1])
        axis.axvline(np.datetime64(calibration_end), color='grey', linestyle=':', lw=1)
        if failure_date:
            axis.axvline(np.datetime64(str(failure_date)), color='red', lw=1.2, label='failure')
        pixels = max(r['pixels'] for r in own)
        axis.set_title(f'{area} (up to {pixels} pixels)', fontsize=10)
        axis.set_ylabel('anomalous fraction')
        axis.set_ylim(0, 1.0)
    axes[0, 0].legend(fontsize=8, ncol=5, loc='upper left')
    axes[-1, 0].set_xlabel('target date (dotted: start of monitoring)')
    figure.suptitle(f'Anomalous fraction, warning lead time {lead} acquisitions', fontsize=11)
    figure.tight_layout()
    figure.savefig(output / f'anomalous_fraction_lead{lead}.png', dpi=150)
    plt.close(figure)


def _plot_anomalous_fraction_leads(
    output: Path,
    rows: list[dict[str, Any]],
    reference: tuple[float, str],
    calibration_end: str,
    failure_date: str | None,
) -> None:
    """Failure zone (else all pixels): one panel per model, one line per lead."""
    plt = _pyplot()
    area = 'failure zone' if any(r['area'] == 'failure zone' for r in rows) else 'all'
    own = [r for r in rows if r['area'] == area]
    models = list(dict.fromkeys(r['model'] for r in own))
    leads = sorted({int(r['lead']) for r in own})
    colours = plt.cm.viridis(np.linspace(0.85, 0.1, len(leads)))
    figure, axes = plt.subplots(
        len(models), 1, figsize=(10, 2.8 * len(models)), squeeze=False, sharex=True
    )
    for axis, model in zip(axes[:, 0], models):
        for lead, colour in zip(leads, colours):
            series = sorted(
                (np.datetime64(r['target_date']), r['fraction'])
                for r in own
                if r['model'] == model and int(r['lead']) == lead
            )
            axis.plot(
                [d for d, _ in series],
                [f for _, f in series],
                marker='o',
                ms=3,
                color=colour,
                label=f'lead {lead}',
            )
        axis.axhline(reference[0], color='grey', linestyle='--', lw=1, label=reference[1])
        axis.axvline(np.datetime64(calibration_end), color='grey', linestyle=':', lw=1)
        if failure_date:
            axis.axvline(np.datetime64(str(failure_date)), color='red', lw=1.2, label='failure')
        axis.set_title(f'{model}: {area}', fontsize=10)
        axis.set_ylabel('anomalous fraction')
        axis.set_ylim(0, 1.0)
    axes[0, 0].legend(fontsize=8, ncol=len(leads) + 2, loc='upper left')
    axes[-1, 0].set_xlabel('target date (dotted: start of monitoring)')
    figure.suptitle('Anomalous fraction by warning lead time (acquisitions)', fontsize=11)
    figure.tight_layout()
    figure.savefig(output / 'anomalous_fraction_leads.png', dpi=150)
    plt.close(figure)


def _plot_e2_regimes(output: Path, rows: list[dict[str, Any]]) -> None:
    """MAE by lead per model: one panel per regime, one row per evaluation."""
    plt = _pyplot()
    evaluations = list(dict.fromkeys(row['evaluation'] for row in rows))
    regimes = [label for label in dict.fromkeys(r['regime'] for r in rows) if label != 'all']
    figure, axes = plt.subplots(
        len(evaluations),
        len(regimes),
        figsize=(4.5 * len(regimes), 3.8 * len(evaluations)),
        squeeze=False,
        sharex=True,
    )
    for row_axes, evaluation in zip(axes, evaluations):
        for axis, regime in zip(row_axes, regimes):
            own = [r for r in rows if r['evaluation'] == evaluation and r['regime'] == regime]
            for model in dict.fromkeys(r['model'] for r in own):
                line = [r for r in own if r['model'] == model and r['mae'] is not None]
                axis.plot(
                    [r['lead'] for r in line], [r['mae'] for r in line], marker='o', label=model
                )
            axis.set_title(f'{evaluation}: {regime}')
            axis.set_xlabel('lead (acquisitions)')
            axis.set_ylabel('MAE')
        row_axes[0].legend()
        top = max(axis.get_ylim()[1] for axis in row_axes)
        for axis in row_axes:
            axis.set_ylim(0, top)
    figure.tight_layout()
    figure.savefig(output / 'mae_by_regime.png', dpi=150)
    plt.close(figure)


def _plot_regimes(
    output: Path, group: np.ndarray, rate: np.ndarray, summary: dict[str, Any]
) -> None:
    """Regime map and the |rate| distribution with the tercile thresholds."""
    plt = _pyplot()
    from matplotlib.colors import ListedColormap

    names = list(summary['groups'])
    colours = ['#4daf4a', '#ffbf00', '#e41a1c', '#984ea3', '#377eb8'][: len(names)]
    figure, (left, right) = plt.subplots(1, 2, figsize=(11, 4.5))
    shown = np.where(group > 0, group, np.nan)
    rows, cols = np.nonzero(group > 0)
    left.imshow(
        shown[rows.min() : rows.max() + 1, cols.min() : cols.max() + 1],
        cmap=ListedColormap(colours),
        vmin=0.5,
        vmax=len(names) + 0.5,
        interpolation='nearest',
    )
    for name, colour in zip(names, colours):
        entry = summary['groups'][name]
        left.plot(
            [], [], 's', color=colour,
            label=f'{name} ({entry["pixels"]} px, {entry["regions"]} regions)',
        )
    left.legend(loc='best', fontsize=8)
    left.set_title(f'Deformation regimes ({summary["first_date"]} to {summary["last_date"]})')
    left.set_xticks([])
    left.set_yticks([])
    magnitude = np.abs(rate[group > 0])
    right.hist(magnitude, bins=60, color='grey')
    for threshold in summary['thresholds']:
        right.axvline(threshold, color='black', linestyle='--')
    right.set_xlabel(f'|rate| ({summary["rate_units"]})')
    right.set_ylabel('pixels')
    right.set_title(
        'Training-period |rate| and thresholds'
        + (
            f'\n(median within {summary["smoothing_radius_m"]:g} m,'
            f' regions >= {summary["min_region_m2"]:g} m²)'
            if summary.get('smoothing_radius_m') or summary.get('min_region_m2')
            else ''
        )
    )
    figure.tight_layout()
    figure.savefig(output / 'regimes.png', dpi=150)
    plt.close(figure)


def _plot_e4(
    path: Path,
    rows: list[dict[str, Any]],
    learned: list[str],
    references: list[str],
    regimes: list[str],
    leads: list[int],
    limits: list[float],
    evaluation: str,
) -> None:
    """Heatmaps of MAE gain: rows learned models, columns references."""
    plt = _pyplot()
    figure, axes = plt.subplots(
        len(learned),
        len(references),
        figsize=(1.0 + 1.1 * len(leads) * len(references), 0.9 + 0.9 * len(regimes) * len(learned)),
        squeeze=False,
    )
    image = None
    for axis_row, model in zip(axes, learned):
        for axis, reference in zip(axis_row, references):
            grid = np.full((len(regimes), len(leads)), np.nan)
            for row in rows:
                if row['model'] == model and row['reference'] == reference:
                    if row['gain'] is not None:
                        grid[regimes.index(row['regime']), leads.index(row['lead'])] = row['gain']
            image = axis.imshow(grid, cmap='RdBu', vmin=limits[0], vmax=limits[1], aspect='auto')
            for (i, j), value in np.ndenumerate(grid):
                if np.isfinite(value):
                    axis.text(j, i, f'{value:+.2f}', ha='center', va='center', fontsize=8)
            axis.set_xticks(range(len(leads)), [str(lead) for lead in leads])
            axis.set_yticks(range(len(regimes)), regimes)
            axis.set_xlabel('lead (acquisitions)')
            axis.set_title(f'{model} vs {reference}', fontsize=10)
    if image is not None:
        figure.colorbar(image, ax=axes, shrink=0.8, label='MAE gain 1 - MAE/MAE_ref')
    figure.suptitle(f'Added value of ML ({evaluation})')
    figure.savefig(path, dpi=150, bbox_inches='tight')
=======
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
>>>>>>> b3828fa28d79a7cfa55b729eea261d8106f3a6c2
    plt.close(figure)
