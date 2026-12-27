# Enpres.x

Streamlit dashboard for **one-hour-ahead building electricity consumption forecasting**, evaluation, meter data-quality screening, and illustrative energy-audit workflows on five Panther-site buildings.

<!-- TODO: Add dashboard screenshot here -->
> **Dashboard Screenshot:** _Placeholder — add a screenshot at `docs/dashboard.png` (or replace this note with an image link) after capturing the running Streamlit app._

## Features

- **Saved one-hour-ahead baseline forecasting:** Uses a pre-trained `HistGradientBoostingRegressor` scikit-learn pipeline (`models/panther_baseline.joblib`) with calendar, weather, building metadata, and past-only target lag features (`lag_1`, `lag_24`, and a 24-hour rolling mean). The dashboard loads saved artifacts and never retrains the model.
- **Empirical 80% prediction intervals:** Displays symmetric absolute-residual bands calibrated strictly on the validation period (`reports/prediction_interval_metrics.json`), with lower bounds clipped at zero.
- **Baseline benchmarking:** Compares the model against both same-hour previous-day (`lag_24`) and previous-hour persistence (`lag_1`) baselines on strictly aligned held-out test rows (`src/compare_baselines.py`).
- **Meter data-quality flags:** Flags missing readings, long missing gaps (≥ 24 consecutive missing hours), and suspicious extreme spikes (> 3× centered 24-hour rolling median and > 6 rolling MADs above that baseline) without altering raw readings or zero-filling missing targets.
- **Potential audit-candidate ranking:** Screens buildings with ≥ 168 observed test hours and sustained positive residuals (≥ 6 consecutive hourly readings where `observed > predicted`), breaking streaks across missing timestamps.
- **Illustrative retrofit scenarios:** Calculates separate hypothetical 10% and 8% reductions on observed held-out test energy (alternative scenarios, not cumulative or guaranteed savings).
- **Guarded recursive 24-hour forecast:** Runs only when `data/processed/future_weather.csv` is supplied with exactly 24 complete, contiguous hourly weather rows immediately following the historical window; otherwise shows forecasts as unavailable instead of fabricating weather.
- **Unseen-site evaluation & `eui` sensitivity scripts:** Includes reproducible scripts to test the fixed Panther model on the unseen `Gator` site (`src/evaluate_unseen_site.py`) and to evaluate a sensitivity baseline excluding `eui` (`src/experiment_no_eui.py`).

## Tech stack

- Python 3.14
- `pandas`, `numpy`, `joblib`
- `scikit-learn` (`HistGradientBoostingRegressor`, `ColumnTransformer`, `SimpleImputer`, `OneHotEncoder`)
- `Streamlit` & `Altair`
- `unittest` (standard library)

## Setup and run

Clone the repository and create a virtual environment:

```bash
git clone <your-repo-url>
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

## Data source

The prepared files in this repository correspond to the **Building Data Genome Project 2 (BDG2)** dataset schema (1,636 non-residential buildings, 17,544 hourly timestamps from `2016-01-01 00:00:00` through `2017-12-31 23:00:00`, with raw files `electricity_cleaned.csv`, `metadata.csv`, and `weather.csv`):

> Miller, C., Kathirgamanathan, A., Picchetti, B. et al. *The Building Data Genome Project 2, energy meter data from the ASHRAE Great Energy Predictor III competition*. Scientific Data **7**, 368 (2020). DOI: `10.1038/s41597-020-00712-x`.
>
> Source repository: <https://github.com/buds-lab/building-data-genome-project-2> — released under **CC BY-SA 4.0** (Attribution-ShareAlike 4.0 Unported; [LICENSE](https://github.com/buds-lab/building-data-genome-project-2/blob/master/LICENSE) / [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)).

To keep repository size small while allowing the dashboard to run on a fresh clone, `data/processed/panther_electricity.csv` contains only the **five selected Panther buildings** (`Panther_lodging_Kirk`, `Panther_office_Clementine`, `Panther_education_Misty`, `Panther_education_Cleopatra`, `Panther_education_Enriqueta` — 87,720 rows) and the 16 columns read by the application and training code. This modified subset is shared under **CC BY-SA 4.0**; see [`data/processed/README.md`](data/processed/README.md) for attribution and modification details. The full raw BDG2 CSV files are excluded by `.gitignore`.

> **Warning:** Running `src/prepare_panther_data.py` against the full raw BDG2 files **overwrites** the slim `data/processed/panther_electricity.csv` (10.50 MB) with the full 105-building Panther file (about **347 MB**), which **must not be committed** to GitHub. Back up the slim CSV first if you run that script locally.

## Results

Chronological split on the five selected Panther buildings (missing electricity targets excluded, never filled with zero or interpolated):

- **Training:** through `2017-05-26 15:00:00` (44,242 usable rows)
- **Validation:** after training through `2017-09-13 07:00:00` (13,086 usable rows)
- **Held-out test:** `2017-09-13 08:00:00` through `2017-12-31 23:00:00` (13,118 usable rows)

### One-hour-ahead held-out test comparison (strict common rows)

Evaluated on the **13,107** test rows (`2017-09-13 09:00:00` through `2017-12-31 23:00:00`) that have a strictly contiguous one-hour-prior observed reading for the same building (`python src/compare_baselines.py`):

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

- **Validation (13,086 rows):** MAE `3.0784`, RMSE `4.8496` (delta `-0.0002` MAE, `-0.0002` RMSE vs. baseline)
- **Test (13,118 rows):** MAE `4.1253`, RMSE `6.9193` (delta `0.0000` MAE, `0.0000` RMSE vs. baseline)

This sensitivity check does **not** prove whether the original `eui` metadata column leaks the target.

## Project structure

```text
Enpres.x/
├── app/
│   └── streamlit_app.py                  # Interactive Streamlit dashboard
├── data/
│   └── processed/
│       └── panther_electricity.csv       # Slim 5-building subset (16 columns) for fresh clones
├── models/
│   ├── panther_baseline.joblib           # Saved baseline pipeline used by the dashboard
│   └── panther_baseline_no_eui.joblib    # Sensitivity experiment model (no eui)
├── reports/
│   ├── baseline_evaluation.md            # Baseline & 1-hour-ahead comparison report
│   ├── baseline_metrics.json             # Saved baseline metrics & split metadata
│   ├── baseline_test_predictions.csv     # Saved held-out test predictions
│   ├── baseline_test_predictions_with_intervals.csv
│   ├── baseline_no_eui_evaluation.md     # No-eui sensitivity report
│   ├── baseline_no_eui_metrics.json
│   ├── baseline_no_eui_test_predictions.csv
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

## Limitations

- **Poor cross-site generalization (unseen `Gator` site):** When evaluated without refitting on 39,410 eligible rows across 73 buildings at the unseen `Gator` site (`reports/unseen_site_evaluation.md`), the fixed Panther model performed substantially worse than the same-hour previous-day benchmark (**MAE 43.1 vs. 13.4**; exact: `43.1093` vs. `13.3591`; **RMSE `198.3712` vs. `66.5987`**). All 74 Gator buildings lacked `yearbuilt` and `eui` metadata, requiring Panther training-median imputation, and weather completeness heavily filtered the sample. The model should not be treated as generalizable to unseen sites.
- **Prediction interval under-coverage:** The empirical 80% prediction interval (half-width `4.9706`, calibrated on validation residuals) covered only **72.9%** (`72.91%`) of held-out test readings across all five buildings (`reports/prediction_intervals.md`). Per-building test coverage ranged widely from `48.71%` (`Panther_lodging_Kirk`) and `59.59%` (`Panther_education_Enriqueta`) to `91.21%` (`Panther_education_Misty`).
- **Narrow training scope:** The saved model is trained on only five buildings from a single site (`Panther`), using static one-hot `building_id` encoding.
- **Undocumented `eui` provenance:** Local dataset files do not document how `eui` was calculated, so potential target leakage in the original feature remains unresolved (though excluding `eui` produced nearly identical Panther metrics).
- **Screening flags and retrofit scenarios are descriptive only:** Positive-residual audit scores do not prove energy waste, suspicious spikes are not confirmed meter faults (no maintenance labels exist), and the 10% / 8% retrofit scenarios are illustrative calculations rather than measured or guaranteed savings.
- **Weather-gated reproduction scripts:** `src/prepare_panther_data.py` and `src/evaluate_unseen_site.py` require the full raw CSV files (`data/raw/`), which are not included in Git.
