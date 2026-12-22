# Machine Learning Predictive Analytics (MAP) Sub-system

MAP forecasts the target variable of each key variable (KV) from DAG
features:

- **Slope stability (InSAR):** cumulative LOS displacement in mm.
- **AMD (Sentinel-2):** the AMD index.

MAP trains a model on normal reference data, forecasts the next 1, 3 or 5
acquisitions, and compares the forecasts with new observations. The
differences (residuals) go to ALE, which detects anomalies and raises alerts.
MAP itself does not raise alerts.

Three models are available:

- `constant`: repeats the last observed value (baseline).
- `trf`: Random Forest.
- `lstm`: recurrent neural network.

![ML Predictive Analytics](../../images/map_subsystem.png)

## Before you start

Run DAG first. MAP reads the DAG features from `<experiment_dir>/results/`.

## Configure

Edit `subsystems/map/config.yaml`:

- `dataset` and `model`: what to run. The command line can override both.
- `forecast.horizon`: how many acquisitions ahead to forecast (1, 3, 5, 7 or 10).
- `datasets.<name>`:
  - `experiment_dir`: the experiment directory.
  - `mask_file`: the monitored area, in `static/`.
  - `target_feature`: the DAG stack to forecast.
  - `features`: the DAG stacks used as predictors.
  - `calibration_spatial_selection`: the area used for training.
  - `split`: how the reference data is divided into training, validation and
    test sets.
  - `temporal_windows`: the calibration (normal) period and the monitoring
    period.
- `plotting.enabled`: set to `true` to write diagnostic plots.

## Run

```bash
# 1. Train and validate
python3 subsystems/map/run_learning.py  --config subsystems/map/config.yaml --dataset slope_dataset --model trf

# 2. Forecast and compare with observations
python3 subsystems/map/run_inference.py --config subsystems/map/config.yaml --dataset slope_dataset --model trf
```

For AMD, use `--dataset amd_dataset`. For another model, use
`--model constant` or `--model lstm`.

Optional: tune TRF or LSTM settings before forecasting. This replaces step 1:

```bash
python3 subsystems/map/run_tuning.py --config subsystems/map/config.yaml --dataset slope_dataset --model trf
```

Tuning tries the settings listed under `tuning.search` and scores each one on
several chronological folds of the normal data. The test split is excluded.
The setting with the lowest error is then used to retrain the model.

The results go to `results/tuning/<kv>_<model>/`. To keep the tuned settings
for later runs, copy `tuned_config.yaml` into `config.yaml`. Use
`--no-retrain` to search without retraining.

Compare models on the same observations:

```bash
python3 subsystems/map/run_compare.py \
    trf=<experiment_dir>/results/forecasts/slope_trf/residuals.npz \
    lstm=<experiment_dir>/results/forecasts/slope_lstm/residuals.npz
```

## Research experiments

`run_experiments.py` runs the paper-1 experiments from a plan file:
`experiments/cadia.yaml` (failure site) and `experiments/western_platinum.yaml`
(no-failure site, reuses the Cadia E1 optima).

| Stage | Experiment | Research questions |
|---|---|---|
<<<<<<< HEAD
| `e1` | Model optimisation: hyperparameter grid scored by validation MAE gain over persistence (1 - MAE/MAE_constant) | RQ2, RQ4 |
| `e2` | Forecasting benchmark: constant vs optimised TRF and LSTM, by lead | RQ1, RQ3 |
| `e3` | Forecasting uncertainty: interval coverage and width at several levels | RQ6 |
=======
| `e1` | Model optimisation: TRF and LSTM grids (18 + 18), scored by mean validation FSS = 1 − MAE/MAE<sub>persistence</sub> | RQ2, RQ4 |
| `e2` | Forecasting benchmark: persistence (H10), TRF and LSTM at H1, H3, H5, H10, trailing-mean and linear-trend baselines; MAE, RMSE, bias, FSS by lead on the test block | RQ1, RQ3 |
| `e3` | Forecasting uncertainty: intervals from validation residual quantiles; PICP, MPIW, coverage deviation, bias, residual temporal variability | RQ6 |
| `e4` | Early warning: frozen H3 models replay monitoring; z-scores and per-model L1 thresholds; ALE engine B alerts; warning lead time and false-alert burden | RQ7 |
>>>>>>> b3828fa28d79a7cfa55b729eea261d8106f3a6c2

```bash
python3 subsystems/map/run_experiments.py --plan subsystems/map/experiments/cadia.yaml            # all stages
python3 subsystems/map/run_experiments.py --plan subsystems/map/experiments/cadia.yaml --stage e1 --models trf
python3 subsystems/map/run_experiments.py --plan subsystems/map/experiments/western_platinum.yaml --stage e2 e3 e4
python3 subsystems/map/run_experiments.py \
    --plan subsystems/map/experiments/cadia.yaml subsystems/map/experiments/western_platinum.yaml \
    --stage e4 --e4-summary <dir>                                                                  # Fig. 8
```

Run the stages in order: E2 uses the E1 optima, E3 the E2 models, and E4
the frozen E2 three-step models. E1 records each finished candidate, and E2
skips a run whose model and forecasts already match the configuration, so a
rerun only does the missing work. Results go to
`results/experiments/<name>/`.

Key settings for paper 1, set in the plans:

- `split.temporal_assignment: target`: each (origin, lead) row belongs to
  the train, validation or test block that contains its target date. Cadia's
  calibration window has about 50 dates, so with origin-based blocks lead 10
  would have no validation or test rows. No training target falls inside
  validation or test, and every predictor is known at the origin.
  `split_date_ranges` in `experiment.json` records the target dates of each
  block.
- `origin_relative_features: [cumulative_los_current]`: the LOS history is
  given relative to the origin, `y'_i = y_i − y_t`. The target is always the
  change `y(t+h) − y(t)`.
- E2 compares models on identical rows at every lead (the same origins,
  target dates and pixels for all models). `benchmark.csv` labels each row
  `lead_curve` (all leads of the H10 models) or `horizon_specific` (a shorter
  model at its own horizon). `results_table.csv` is the manuscript table.
- E4 stays on the MAP side of the boundary. MAP writes `calibration.json`
  (μ<sub>h</sub>, σ<sub>h</sub> and the per-model L1 z threshold, exceeded by
  the same fraction of normal residuals for every model), the replays, and
  one `ale/<model>/ale.yaml` per model. ALE (the `ale-dev` branch,
  `subsystems/ale`) runs as a separate process when `ale.run: true`. Its
  `sectors.csv` gives `evaluation.csv`: first sustained alert, warning lead
  time, false-alert burden, alert duration and spatial coherence. Without
  ALE, the stage writes everything except `evaluation.csv`.

## Results

- `results/models/<kv>_<model>/`: the trained model, `experiment.json`, and
  `validation_metrics.csv` (errors per lead time, compared with the
  `constant` baseline).
- `results/forecasts/<kv>_<model>/`: `forecasts.npz`, `residuals.npz` (for
  ALE), and `forecast_errors.csv`. Each `.npz` file has a `.json`
  description.

## Test

```bash
python3 -m pytest subsystems/map/tests
```
