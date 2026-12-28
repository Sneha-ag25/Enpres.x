# Enpres.x

One-hour-ahead building electricity forecasting, evaluation, meter data-quality screening, and illustrative energy-audit dashboard for five Panther-site buildings.

Author: Sneha Agarwal

Live demo: https://enpresx-sneha.streamlit.app/

## Overview

Building energy teams often need short-term electricity forecasts alongside basic diagnostics to spot data gaps, compare model predictions against simple persistence baselines, and prioritize which buildings merit closer review.

Enpres.x addresses this on five buildings from the Panther site of the Building Data Genome Project 2 (BDG2) dataset without hiding missing data, leaking future observations, or claiming unverified savings. It pairs a reproducible, leakage-safe forecasting pipeline and evaluation reports with a read-only Streamlit dashboard that surfaces predictions, validation-calibrated uncertainty bands, meter quality flags, sustained positive-residual screening, and separate illustrative retrofit calculations.

## Key features

- **Saved one-hour-ahead baseline forecasting:** Uses a pre-trained `HistGradientBoostingRegressor` scikit-learn pipeline (`models/panther_baseline.joblib`) with calendar, weather, static building metadata, and past-only target lag features (`lag_1`, `lag_24`, and a 24-hour rolling mean). The dashboard loads saved artifacts and never retrains the model.
- **Empirical 80% prediction intervals:** Displays symmetric absolute-residual bands calibrated strictly on the validation period (`reports/prediction_interval_metrics.json`), with lower bounds clipped at zero and test actuals excluded from calibration.
- **Baseline benchmarking:** Compares the model against both same-hour previous-day (`lag_24`) and previous-hour persistence (`lag_1`) baselines on strictly aligned held-out test rows (`src/compare_baselines.py`).
- **Meter data-quality flags:** Flags missing readings, long missing gaps (≥ 24 consecutive missing hours), and suspicious extreme spikes (> 3× centered 24-hour rolling median and > 6 rolling MADs above that baseline) without altering raw readings or zero-filling missing targets.
- **Potential audit-candidate ranking:** Screens buildings with ≥ 168 observed test hours and sustained positive residuals (≥ 6 consecutive hourly readings where `observed > predicted`), breaking streaks across missing or non-contiguous timestamps.
- **Illustrative retrofit scenarios:** Calculates separate hypothetical 10% and 8% reductions on observed held-out test energy (alternative scenarios, not cumulative or guaranteed savings, with no financial savings claimed).
- **Guarded recursive 24-hour forecast:** Runs only when `data/processed/future_weather.csv` is supplied with exactly 24 complete, contiguous hourly weather rows immediately following the historical window (plus 48 contiguous observed historical hours); otherwise shows forecasts as unavailable instead of fabricating weather.
- **Unseen-site evaluation & `eui` sensitivity scripts:** Includes reproducible scripts to test the fixed Panther model on the unseen `Gator` site without refitting (`src/evaluate_unseen_site.py`) and to evaluate a sensitivity baseline excluding `eui` (`src/experiment_no_eui.py`).

## How it works

```text
BDG2 data (5 Panther buildings, 16 columns)
  -> Calendar, weather, metadata, and past-only lag features
  -> Chronological 70/15/15 split + HistGradientBoostingRegressor pipeline
  -> Saved model, test predictions, metrics, and validation-calibrated intervals
  -> Read-only Streamlit dashboard (charts, quality flags, audit screening, retrofit math)
```

1. **Data:** `src/prepare_panther_data.py` converts the raw BDG2 files (`electricity_cleaned.csv`, `metadata.csv`, `weather.csv`) into long-format Panther records. For fresh clones, `data/processed/panther_electricity.csv` stores a slim 5-building, 16-column subset (87,720 rows). Missing electricity targets are excluded from training and scoring—never zero-filled or interpolated.
2. **Features:** `src/train_baseline.py` builds 22 features: 5 calendar features (`hour`, `day_of_week`, `month`, `day_of_year`, `is_weekend`), 8 weather fields (`airTemperature`, `cloudCoverage`, `dewTemperature`, `precipDepth1HR`, `precipDepth6HR`, `seaLvlPressure`, `windDirection`, `windSpeed`), 3 numeric metadata columns (`sqm`, `yearbuilt`, `eui`), 3 past-only target features per building (`lag_1`, `lag_24`, and a shifted 24-hour `rolling_24_mean` with `min_periods=12`), and 3 categorical columns (`building_id`, `primaryspaceusage`, `sub_primaryspaceusage`).
3. **Model:** Unique timestamps are split chronologically (70% train / 15% validation / 15% test). Usable rows require an observed target and an observed `lag_24`. The training-fitted scikit-learn pipeline applies median `SimpleImputer` to numeric features, `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` to categorical features, and `HistGradientBoostingRegressor(max_iter=150, learning_rate=0.08, max_leaf_nodes=31, l2_regularization=0.1, random_state=42)`.
4. **Saved outputs:** Training writes `models/panther_baseline.joblib`, `reports/baseline_metrics.json`, `reports/baseline_evaluation.md`, and `reports/baseline_test_predictions.csv`. `src/add_prediction_intervals.py` calibrates the 80% absolute-residual half-width on validation rows only and writes `reports/baseline_test_predictions_with_intervals.csv`, `reports/prediction_interval_metrics.json`, and `reports/prediction_intervals.md`. `src/experiment_no_eui.py` writes separate no-`eui` artifacts under `models/` and `reports/`.
5. **Dashboard:** `app/streamlit_app.py` loads the saved artifacts without retraining, runs `src/phase2_extensions.py` for descriptive quality flags, audit-candidate ranking, and illustrative retrofit scenarios, and enables `src/forecast_24h.py` only when valid `data/processed/future_weather.csv` is present.

## Tech stack

- Python 3.14
- `pandas` (`3.1.0`), `numpy` (`2.5.4`), `joblib` (`1.6.0`)
- `scikit-learn` (`1.9.1`: `HistGradientBoostingRegressor`, `ColumnTransformer`, `SimpleImputer`, `OneHotEncoder`)
- `streamlit` (`1.66.1`) & `altair` (`6.3.0`)
- `unittest` (standard library)

## Results

Chronological split on the five selected Panther buildings (`87,720` rows loaded; `16,180` missing electricity targets, `18.45%`, excluded and never zero-filled or interpolated):

- **Training:** through `2017-05-26 15:00:00` (`44,242` usable rows)
- **Validation:** after training through `2017-09-13 07:00:00` (`13,086` usable rows)
- **Held-out test:** `2017-09-13 08:00:00` through `2017-12-31 23:00:00` (`13,118` usable rows)

### One-hour-ahead held-out test comparison (strict common rows)

Evaluated on the **13,107** test rows (`2017-09-13 09:00:00` through `2017-12-31 23:00:00`) that have a strictly contiguous one-hour-prior observed reading for the same building (`python src/compare_baselines.py`). Eleven rows lacked a contiguous prior observation (5 first-hour rows plus 6 rows immediately following gaps):

| Method | MAE | RMSE | Rows |
|---|---:|---:|---:|
| Model (one-hour ahead) | 4.1187 | 6.8783 | 13,107 |
| Previous-hour persistence (`lag_1`) | 5.3409 | 10.7489 | 13,107 |
| Same-hour previous-day benchmark (`lag_24`) | 7.2907 | 12.2979 | 13,107 |

### Full saved baseline evaluation (`reports/baseline_metrics.json`)

| Split | Method | MAE | RMSE | Rows |
|---|---|---:|---:|---:|
| Validation | Model | 3.0786 | 4.8498 | 13,086 |
| Validation | Same-hour previous-day (`lag_24`) | 5.5733 | 9.2246 | 13,086 |
| Test | Model | 4.1253 | 6.9193 | 13,118 |
| Test | Same-hour previous-day (`lag_24`) | 7.3050 | 12.3879 | 13,118 |

### Sensitivity experiment: excluding `eui` (`reports/baseline_no_eui_evaluation.md`)

Because `eui` calculation provenance is undocumented in the raw files, a separate model was trained without `eui` on identical splits:

- **Validation (`13,086` rows):** MAE `3.0784`, RMSE `4.8496` (delta `-0.0002` MAE, `-0.0002` RMSE vs. baseline)
- **Test (`13,118` rows):** MAE `4.1253`, RMSE `6.9193` (delta `0.0000` MAE, `0.0000` RMSE vs. baseline)

This sensitivity check does **not** prove whether the original `eui` metadata column leaks the target.

### Empirical 80% prediction intervals (`reports/prediction_intervals.md`)

- **Nominal target coverage:** `80%` (calibrated on `13,086` validation rows; half-width `4.9706` consumption units; lower bound clipped at `0`)
- **Overall held-out test coverage:** **`72.91%`** (`13,118` rows scored)

| Building | Test rows | Coverage |
|---|---:|---:|
| `Panther_lodging_Kirk` | 2,632 | 48.71% |
| `Panther_office_Clementine` | 2,632 | 87.50% |
| `Panther_education_Misty` | 2,616 | 91.21% |
| `Panther_education_Cleopatra` | 2,632 | 77.51% |
| `Panther_education_Enriqueta` | 2,606 | 59.59% |

### Cross-site evaluation on unseen `Gator` site (`reports/unseen_site_evaluation.md`)

Fixed Panther model evaluated without refitting on **39,410** common eligible rows across **73** Gator buildings (`2016-01-02 07:00:00` through `2017-12-29 13:00:00`, requiring observed target, `lag_1`, `lag_24`, `rolling_24_mean`, and complete values for all 8 weather fields):

| Method | MAE | RMSE | Rows |
|---|---:|---:|---:|
| Fixed Panther model | 43.1093 | 198.3712 | 39,410 |
| Same-hour previous-day benchmark (`lag_24`) | 13.3591 | 66.5987 | 39,410 |

Model minus benchmark: **MAE `+29.7502`**, **RMSE `+131.7725`** (the benchmark substantially outperformed the fixed Panther model on this unseen site).

### Phase 2 descriptive diagnostics (`reports/phase2_report.md`)

- **Meter data-quality summary (`87,720` rows):** `16,180` missing readings, `245` long-gap runs (`10,660` readings inside long gaps), `1` suspicious spike, `0` confirmed faulty readings, longest gap `144` hours.
- **Audit-candidate ranking (held-out test residuals, screening priorities only):**

| Rank | Building | Sustained positive hours | Mean positive residual | Screening score |
|---:|---|---:|---:|---:|
| 1 | `Panther_education_Enriqueta` | 683 | 6.41 | 4380.4 |
| 2 | `Panther_education_Cleopatra` | 358 | 3.35 | 1200.7 |
| 3 | `Panther_lodging_Kirk` | 159 | 6.53 | 1038.1 |
| 4 | `Panther_education_Misty` | 340 | 2.10 | 712.6 |
| 5 | `Panther_office_Clementine` | 167 | 2.72 | 453.6 |

- **Illustrative retrofit scenario example (`Panther_lodging_Kirk`, separate alternatives):** From an observed held-out test baseline energy of `416,012.08`, an illustrative **10%** reduction corresponds to `41,601.21` reduced (`374,410.87` scenario energy), and an illustrative **8%** reduction corresponds to `33,280.97` reduced (`382,731.11` scenario energy).

## Project structure

```text
Enpres.x/
├── app/
│   └── streamlit_app.py                  # Interactive Streamlit dashboard
├── data/
│   └── processed/
│       ├── README.md                     # Processed dataset attribution and license
│       └── panther_electricity.csv       # Slim 5-building subset (16 columns) for fresh clones
├── models/
│   ├── panther_baseline.joblib           # Saved baseline pipeline used by the dashboard
│   └── panther_baseline_no_eui.joblib    # Sensitivity experiment model (no eui)
├── reports/
│   ├── baseline_evaluation.md            # Baseline & 1-hour-ahead comparison report
│   ├── baseline_metrics.json             # Saved baseline metrics & split metadata
│   ├── baseline_no_eui_evaluation.md     # No-eui sensitivity report
│   ├── baseline_no_eui_metrics.json
│   ├── baseline_no_eui_test_predictions.csv
│   ├── baseline_test_predictions.csv     # Saved held-out test predictions
│   ├── baseline_test_predictions_with_intervals.csv
│   ├── panther_data_summary.md           # Full raw Panther preparation summary
│   ├── phase2_report.md                  # Data-quality, audit, and retrofit report
│   ├── prediction_interval_metrics.json  # Validation-calibrated 80% interval metrics
│   ├── prediction_intervals.md           # Interval calibration & coverage report
│   └── unseen_site_evaluation.md         # Cross-site Gator evaluation report
├── src/
│   ├── add_prediction_intervals.py       # Validation residual quantile interval script
│   ├── compare_baselines.py              # Strict common-row model vs lag_1 vs lag_24 check
│   ├── evaluate_unseen_site.py           # Fixed-model evaluation on unseen Gator site
│   ├── experiment_no_eui.py              # Sensitivity experiment excluding eui
│   ├── forecast_24h.py                   # Guarded recursive 24-hour forecast helper
│   ├── phase2_extensions.py              # Meter quality flags, audit ranking, retrofit math
│   ├── predict_baseline.py               # Reusable prediction helper
│   ├── prepare_panther_data.py           # Raw BDG2 → long-format Panther prep script
│   └── train_baseline.py                 # Chronological baseline training script
├── tests/
│   ├── test_compare_baselines.py
│   ├── test_experiment_no_eui.py
│   ├── test_forecast_24h.py
│   ├── test_package_imports.py
│   ├── test_phase2_extensions.py
│   └── test_unseen_site_evaluation.py
├── .gitignore
├── README.md
└── requirements.txt
```

## Quickstart, tests and verification

Clone the repository and create a virtual environment:

```bash
git clone https://github.com/Sneha-ag25/Enpres.x
cd Enpres.x
python -m venv .venv
```

Activate the virtual environment:

- **Windows (PowerShell):**
  ```powershell
  .venv\Scripts\Activate.ps1
  ```
- **macOS / Linux:**
  ```bash
  source .venv/bin/activate
  ```

Install the pinned dependencies and launch the dashboard:

```bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

On Windows, if you use the Python launcher (`py`), replace `python` / `pip` / `streamlit` with `py` / `py -m pip` / `py -m streamlit`.

Open the local URL printed by Streamlit (typically `http://localhost:8501`).

### Run tests and verification scripts

```bash
python -m unittest discover -s tests -v
python src/compare_baselines.py
```

### Optional 24-hour forecast input

To enable the live recursive 24-hour forecast panel, provide `data/processed/future_weather.csv` with exactly 24 contiguous hourly rows immediately after the latest historical timestamp and no missing values across:

```text
timestamp,airTemperature,cloudCoverage,dewTemperature,precipDepth1HR,precipDepth6HR,seaLvlPressure,windDirection,windSpeed
```

## How to try the dashboard

1. Start the app with `streamlit run app/streamlit_app.py` and open the printed local URL.
2. In the **Dashboard controls** sidebar, pick a building from **Choose a building** (the five Panther buildings) and adjust **Test-period points to display** (24 to 720 hours; default 336). Open **Model details** to inspect the loaded `HistGradientBoostingRegressor` and split dates.
3. Review **Held-out test performance** to compare overall five-building MAE/RMSE against the selected building's held-out test MAE/RMSE.
4. Inspect **Actual versus predicted consumption** and **Empirical 80% prediction interval** to see the shaded interval band, actual readings, model predictions, and dashed same-hour previous-day benchmark (`lag_24`). Notice how interval coverage varies by building (e.g., `Panther_lodging_Kirk` vs. `Panther_education_Misty`).
5. Scroll to **Data quality and observation coverage** and expand **Review flagged meter rows** (up to the last 100 flagged rows) to inspect missing readings, long missing gaps, and suspicious spikes without altering raw data.
6. Check **Potential audit candidates** to compare sustained positive-residual screening scores across all five buildings.
7. Review **Illustrative retrofit scenarios** for separate hypothetical 10% and 8% reductions on the selected building's observed held-out test consumption.
8. Check **Next-day forecast status**—on a fresh clone without `data/processed/future_weather.csv`, it intentionally reports that a live 24-hour forecast is unavailable rather than fabricating future weather.

## Data source and license

The prepared files in this repository correspond to the **Building Data Genome Project 2 (BDG2)** dataset schema (1,636 non-residential buildings, 17,544 hourly timestamps from `2016-01-01 00:00:00` through `2017-12-31 23:00:00`, with raw files `electricity_cleaned.csv`, `metadata.csv`, and `weather.csv`):

> Miller, C., Kathirgamanathan, A., Picchetti, B. et al. *The Building Data Genome Project 2, energy meter data from the ASHRAE Great Energy Predictor III competition*. Scientific Data **7**, 368 (2020). DOI: `10.1038/s41597-020-00712-x`.
>
> Source repository: <https://github.com/buds-lab/building-data-genome-project-2> — released under **CC BY-SA 4.0** (Attribution-ShareAlike 4.0 Unported; [LICENSE](https://github.com/buds-lab/building-data-genome-project-2/blob/master/LICENSE) / [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)).

To keep repository size small while allowing the dashboard to run on a fresh clone, `data/processed/panther_electricity.csv` contains only the **five selected Panther buildings** (`Panther_lodging_Kirk`, `Panther_office_Clementine`, `Panther_education_Misty`, `Panther_education_Cleopatra`, `Panther_education_Enriqueta` — 87,720 rows) and the 16 columns read by the application and training code. This modified subset is shared under **CC BY-SA 4.0**; see [`data/processed/README.md`](data/processed/README.md) for attribution and modification details. The full raw BDG2 CSV files are excluded by `.gitignore`.

> **Warning:** Running `src/prepare_panther_data.py` against the full raw BDG2 files **overwrites** the slim `data/processed/panther_electricity.csv` (10.50 MB) with the full 105-building Panther file (about **347 MB**), which **must not be committed** to GitHub. Back up the slim CSV first if you run that script locally. (Note: the script also stops early with `FileExistsError` if `reports/panther_data_summary.md` already exists.)

## Limitations

- **Poor cross-site generalization (unseen `Gator` site):** When evaluated without refitting on 39,410 eligible rows across 73 buildings at the unseen `Gator` site (`reports/unseen_site_evaluation.md`), the fixed Panther model performed substantially worse than the same-hour previous-day benchmark (**MAE 43.1 vs. 13.4**; exact: `43.1093` vs. `13.3591`; **RMSE `198.3712` vs. `66.5987`**). All 74 Gator buildings lacked `yearbuilt` and `eui` metadata, requiring Panther training-median imputation, and weather completeness heavily filtered the sample (only `635` of `17,544` weather rows had all eight fields). The model should not be treated as generalizable to unseen sites.
- **Prediction interval under-coverage:** The empirical 80% prediction interval (half-width `4.9706`, calibrated on validation residuals) covered only **72.9%** (`72.91%`) of held-out test readings across all five buildings (`reports/prediction_intervals.md`). Per-building test coverage ranged widely from `48.71%` (`Panther_lodging_Kirk`) and `59.59%` (`Panther_education_Enriqueta`) to `91.21%` (`Panther_education_Misty`).
- **Narrow training scope:** The saved model is trained on only five buildings from a single site (`Panther`), using static one-hot `building_id` encoding.
- **Undocumented `eui` provenance:** Local dataset files do not document how `eui` was calculated, so potential target leakage in the original feature remains unresolved (though excluding `eui` produced nearly identical Panther metrics).
- **Screening flags and retrofit scenarios are descriptive only:** Positive-residual audit scores do not prove energy waste, suspicious spikes are not confirmed meter faults (no maintenance labels exist), and the 10% / 8% retrofit scenarios are illustrative calculations rather than measured or guaranteed savings.
- **Raw-data-dependent reproduction scripts:** `src/prepare_panther_data.py` and `src/evaluate_unseen_site.py` require the full raw CSV files (`data/raw/`), which are not included in Git.
