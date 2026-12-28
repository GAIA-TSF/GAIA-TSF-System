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

`run_experiments.py` runs three experiments from a plan file, for example
`experiments/cadia.yaml`:

| Stage | Experiment | Research questions |
|---|---|---|
| `e1` | Model optimisation: hyperparameter grid scored by validation MAE gain over persistence (1 - MAE/MAE_constant) | RQ2, RQ4 |
| `e2` | Forecasting benchmark: constant vs optimised TRF and LSTM, by lead | RQ1, RQ3 |
| `e3` | Forecasting uncertainty: interval coverage and width at several levels | RQ6 |

```bash
python3 subsystems/map/run_experiments.py --plan subsystems/map/experiments/cadia.yaml            # all stages
python3 subsystems/map/run_experiments.py --plan subsystems/map/experiments/cadia.yaml --stage e1 --models trf
```

E2 uses the E1 winners and E3 uses the E2 models, so run the stages in order.
E1 records each finished candidate, so a rerun skips it. Results go to
`results/experiments/<name>/`.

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
