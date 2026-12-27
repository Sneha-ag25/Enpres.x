# Processed Dataset Attribution & License

## Source

`panther_electricity.csv` in this directory is derived from **The Building Data Genome Project 2 (BDG2)** dataset:

> Miller, C., Kathirgamanathan, A., Picchetti, B. et al. *The Building Data Genome Project 2, energy meter data from the ASHRAE Great Energy Predictor III competition*. Scientific Data **7**, 368 (2020). DOI: <https://doi.org/10.1038/s41597-020-00712-x>

- **Source repository:** <https://github.com/buds-lab/building-data-genome-project-2>
- **Upstream license:** Attribution-ShareAlike 4.0 Unported (**CC BY-SA 4.0**) — see the [BDG2 LICENSE file](https://github.com/buds-lab/building-data-genome-project-2/blob/master/LICENSE) and <https://creativecommons.org/licenses/by-sa/4.0/>.

## Modifications

`panther_electricity.csv` is a **modified subset** of the upstream BDG2 raw files (`electricity_cleaned.csv`, `metadata.csv`, and `weather.csv`), prepared by the Enpres.x repository author so the dashboard can run on a fresh clone without downloading the full raw dataset:

- Joined the hourly electricity readings, static metadata, and Panther-site weather records into long format `(timestamp, building_id)` covering `2016-01-01 00:00:00` through `2017-12-31 23:00:00`.
- Filtered to **5 buildings** (`Panther_education_Cleopatra`, `Panther_education_Enriqueta`, `Panther_education_Misty`, `Panther_lodging_Kirk`, `Panther_office_Clementine`) — **87,720 rows** total.
- Kept only the **16 columns** read by `app/streamlit_app.py` and `src/train_baseline.py` (`timestamp`, `building_id`, `electricity`, `primaryspaceusage`, `sub_primaryspaceusage`, `sqm`, `yearbuilt`, `eui`, `airTemperature`, `cloudCoverage`, `dewTemperature`, `precipDepth1HR`, `precipDepth6HR`, `seaLvlPressure`, `windDirection`, `windSpeed`).
- Missing electricity readings were left blank (never filled with zero or interpolated).
- Sorted rows by `building_id` and `timestamp`.

## License for this data file

In accordance with the upstream ShareAlike terms, `data/processed/panther_electricity.csv` is shared under **CC BY-SA 4.0** (<https://creativecommons.org/licenses/by-sa/4.0/>).

> **Warning:** Running `src/prepare_panther_data.py` overwrites `data/processed/panther_electricity.csv` with the full 105-building Panther file (about **347 MB**), which must not be committed to Git.
