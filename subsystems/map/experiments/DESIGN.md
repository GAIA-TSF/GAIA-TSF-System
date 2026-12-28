# Experimental design: forecasting and anomaly detection at Cadia

Plan file: [`cadia.yaml`](cadia.yaml). Study site: Cadia, Australia
(failure on 9 March 2018). Western Platinum can be added later as a
non-failure site, with its own plan file.

**Objective.** Evaluate whether TRF and LSTM forecast the continuation of
historical InSAR deformation, and whether they detect abnormal deformation
at a TSF. The central question is where, when and under which deformation
conditions machine learning adds value for predictive TSF monitoring.

## Models

| Model | Principle | Training |
|---|---|---|
| CONST | No further deformation from the forecast origin | None |
| TRF | Learned nonlinear relationships (Random Forest, one per lead) | E1 settings |
| LSTM | Learned sequential dynamics | E1 settings |

All models use fixed-origin multi-step forecasting. They predict the change
y(t+h) − y(t), and later observations never update an issued forecast. TRF
and LSTM use the same features: cumulative LOS, velocity lags 1–3 and
acceleration lags 1–3.

The linear-trend model (TREND) was dropped: its window length is arbitrary,
and it extrapolates the momentary trend. CONST is the only reference.

E1 uses regularised grids, so the learned models generalise:
- TRF: 50–150 samples per leaf, depth 3–20, `max_features` 0.33 or 1.0, bagging on half of the rows;
- LSTM: one layer, hidden 8–32, dropout 0.3–0.5, L2 weight decay 1e-3–1e-1 (AdamW), early stopping on a spatial-block holdout.

Look-backs of 3, 6 and 12 acquisitions (about 1.5, 3 and 6 months) stay in
both grids, so validation chooses the temporal memory. Selection rule: among
the candidates within `selection.tolerance` of the best validation MAE gain,
the one with the smallest train–validation gain gap wins.

## Deformation regimes

Each pixel's LOS rate is the least-squares slope over the **training split
only**. The regimes are spatial strata, not per-pixel classes. Each pixel's
rate is replaced by the median rate within 30 m (`smoothing_radius_m`).
Pixels are grouped into terciles of the absolute smoothed rate. Connected
regions smaller than 2,500 m² (`min_region_m2`) are merged into the
neighbouring regime. On Cadia this gives 3 / 10 / 12 coherent regions
instead of 60 / 110 / 85 per-pixel fragments, with about 2,300 pixels per
regime.

| Group | Regime | Definition |
|---|---|---|
| G1 | Stable or nearly stable | Lower third |
| G2 | Moderately deforming | Middle third |
| G3 | Strongly deforming | Upper third |

These are relative regimes, not physical stability or safety categories.
The same trained models serve all groups. Fig. 1 maps the regimes.

## Experiments

| Experiment | Task | Data | Main output | Training |
|---|---|---|---|---|
| E1 | Model optimisation | Calibration, validation split | Selected TRF and LSTM settings | Reuse existing |
| E2 | Forecasting capacity | Calibration, test split | MAE vs horizon by regime (Fig. 2), trajectories (Fig. 3) | Selected settings, one model per horizon |
| E3 | Anomaly detection | Monitoring period | Anomaly maps and anomalous fraction (Fig. 4), warning lead time | None |
| E4 | Added value of ML | E2 results | MAE gain heatmaps (Fig. 5) | None |

### E1: model optimisation

Reuses the selected settings; no new grid search. Selection criterion:
validation MAE (mean over leads 1–3, common validation samples).

| Parameter | TRF | LSTM |
|---|---:|---:|
| Look-back | 12 | 3 |
| Maximum depth | 5 | — |
| Minimum samples per leaf | 10 | — |
| Number of trees | 200 | — |
| Hidden size | — | 16 |
| Learning rate | — | 0.0003 |

LSTM settings held fixed: 1 layer, no dropout, batch size 256, up to 50
epochs, early stopping after 5 epochs without validation improvement.

### E2: forecasting capacity

Horizons 1, 3 and 5 acquisitions. The four models are evaluated on
identical origins, target dates and pixels in the held-out test split, per
regime. Primary metric: MAE in mm; RMSE and bias are also reported. 90 %
prediction intervals come from empirical residual quantiles per model and
lead, estimated on the validation split, and are scored on test by coverage
and width.

- **Fig. 2:** MAE vs forecast horizon, three panels (G1–G3), four model
  curves each.
- **Fig. 3:** nine trajectories, three pixels per regime. In each regime,
  the pixels with a complete training history whose training-period rate
  is closest to the regime median. Each shows the history, forecast origin,
  later observations, the four forecasts and, where legible, the intervals.

### E3: anomaly detection

Horizon 3, models frozen after calibration, sequential replay of the
monitoring period. Standardised residual per model and lead:

z = (y(t+h) − ŷ(t+h) − μₕ) / σₕ, where μₕ and σₕ come from the calibration-split
residuals (test split, `e3_uncertainty.calibration`) of the same model, lead and
regime: μ the median and σ = 1.4826 × MAD (robust; equal to the standard
deviation for Gaussian residuals). |z| > 2 flags a Level-1 anomaly
(`e3_uncertainty.anomaly.z_threshold`); each model's false-alert rate on
the calibration rows is reported (`anomaly_thresholds_lead<k>.csv`).

One fixed threshold, |z| > 2 (the GAIA-TSF Level-1 definition), applies to
all models. Each model's false-alert rate on normal (calibration) residuals is
reported alongside, since heavier-tailed residuals flag more than the 4.6 %
expected for Gaussian residuals. Alternatively a false-positive rate sets
each model's threshold (`false_positive_rate` without `z_threshold`). The
GAIA-TSF alerting methodology is applied identically to all models.

- **Fig. 4:** z maps on the same acquisition dates with the same colour scale
  for all models, and the share of anomalous pixels over time within the TSF
  and within the failure zone (`static/TSF_Slope_Failure_area_Cadia_Gold_AUS.gpkg`).
- Warning lead time = failure date − first sustained alert. Without an alert
  before the failure, the result is a missed detection.

Forecasting MAE is not evaluated during abnormal deformation.

### E4: added value of machine learning

For each regime and horizon, using the E2 results:

MAE gain G_CONST = 1 − MAE_ML / MAE_CONST: the fraction of the persistence
error that the model removes.

G > 0 means ML adds value, 0 means none, and < 0 means the baseline is better.

- **Fig. 5:** two heatmaps (TRF and LSTM against CONST), each
  with rows G1–G3 and columns for the three horizons.

| Expected | |
|---|---|
| G1 | CONST hard to outperform |
| G2 | Persistent trends: ML should beat CONST |
| G3 | ML may add value if nonlinear dynamics are predictable |
| Longer horizons | Possibly more benefit from modelling dynamics |

The E3 results are used to discuss whether higher MAE gain in a
regime goes with better anomaly detectability there.

## Open issues before running

1. **Reference updating in E3.** Not yet defined. Fixed-origin forecasts use
   the inputs at each origin, so during abnormal deformation the history the
   models see already contains the anomaly. A common policy is needed: for
   example, freeze each pixel's trend and residual statistics at the
   calibration end, or only let points that are not in an anomaly enter the
   inputs.
2. **Few test dates at longer horizons.** The calibration window holds 50
   acquisitions, split 35 / 7 / 8. These are the forecast origins whose
   target at the longest lead lies inside each split (the first ~5
   acquisitions are lost to the lag features):

   | Look-back | H=1 | H=3 | H=5 | H=10 |
   |---|---|---|---|---|
   | 3 (LSTM) | 27 / 6 / 7 | 25 / 4 / 5 | 23 / 2 / 3 | 18 / 0 / 0 |
   | 12 (TRF) | 18 / 6 / 7 | 16 / 4 / 5 | 14 / 2 / 3 | 9 / 0 / 0 |

   These counts are for the old 35 / 7 / 8 split. `cadia_e1.yaml` uses
   0.6 / 0.15 / 0.25 (30 / 7 / 13), where a lead-k target leaves 13 − k test
   origins and 27 − k monitoring origins (the 27 acquisitions after
   2017-04-01). E2 runs leads 1–7 (lead 7: 6 test, 20 monitoring origins), so
   long leads are read mainly on the monitoring set. Validation has no lead-7
   target: LSTM early stopping uses leads 1–6 and E3 has no interval at lead 7.
   Lead 10 is exploratory only: a separate E2 pass
   (`e2_benchmark.exploratory_horizon`, 3 test and 17 monitoring origins),
   not used by E3 or E4. E1 stays at horizon 3: its first fold has no
   training targets beyond lead 3.
   Horizon 5 rests on 2 validation and 3 test dates, so its results are
   indicative only.
3. **E1 settings still to verify.** The only E1 results on disk
   (`results/OLD_MASK/experiments/cadia/`) are TRF-only, from the old TSF mask
   and the previous feature set. Their best TRF was look-back 3, depth 20,
   leaf 2. The settings above need a rerun of the 18 + 18 grid with the
   current features and mask (`mode: search`). The previous runner selected
   by mean validation MAE gain; with common samples, persistence MAE is the
   same for every candidate, but the mean over leads of gain and of MAE can
   still rank candidates differently.
4. **One false-alert site.** With Cadia alone, false-alert performance rests
   on the period before the failure. Western Platinum would make it more
   conclusive.

## Provisional settings

These are starting points, to be reviewed once the first results are in:

| Setting | Value | Plan key |
|---|---|---|
| E1 selection tolerance | TRF 0.01, LSTM 0.02 validation MAE gain | `e1_model_optimisation.selection.tolerance` |
| Regime smoothing, minimum region | 30 m, 2,500 m² | `regimes.smoothing_radius_m`, `regimes.min_region_m2` |
| E3 Level-1 threshold | \|z\| > 2 (robust z: median, 1.4826 × MAD) | `e3_uncertainty.anomaly.z_threshold`, `scale` |
| Representative pixels | closest to the regime median rate, complete training history | `e2_forecasting.figures.trajectories.selection` |
| Anomaly map dates | last 6 before the failure | `e3_anomaly_detection.maps.last_n` |
| Regime eligibility | at least 80 % valid training dates | `regimes.min_valid_fraction` |

## Implementation status

The current `run_experiments.py` implements the previous design. The new
plan keys are not read yet.

| Part | Status |
|---|---|
| Change-from-origin target, fixed-origin direct forecasts, temporal split with purged targets | Exists |
| TRF look-back, LSTM early stopping | Exists |
| E1 grid search with journal and common samples | Exists (selects by MAE gain; needs `selection_criterion` and `mode: reuse`) |
| MAE, RMSE, bias; interval coverage and width; validation-quantile intervals | Exists |
| Regimes from training-period rates, spatial strata | Done (`cadia_e1.yaml`) |
| E2 per regime, common origins across leads | Done (`cadia_e1.yaml`) |
| E2 horizon 7, exploratory horizon 10 (separate pass, `exploratory_h10/`) | Done (`cadia_e1.yaml`) |
| Prediction intervals per model, lead and regime (split conformal by regime, test-calibrated, scored on monitoring; fan charts) | Done (`e3_uncertainty` in `cadia_e1.yaml`) |
| E1 selection by tolerance and smallest generalisation gap; LSTM weight decay | Done |
| Fig. 1–3 | To do |
| E3 anomalous fraction at a fixed warning lead (lead 7; per-regime residual thresholds at a 5 % false-positive rate; all, G1–G3, failure zone) | Done (`e3_uncertainty.anomaly`) |
| E3 z maps, sustained-alert rule, warning lead time | To do |
| E4 MAE gain heatmaps | Done (`cadia_e1.yaml`) |
