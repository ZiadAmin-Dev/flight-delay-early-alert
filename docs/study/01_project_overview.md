# Project Overview - The Whole Picture in a Few Pages

## 1. The problem in plain words

A US domestic flight's timetable is published weeks before it flies. From that timetable alone - airline,
origin, destination, date, scheduled departure and arrival, block time, distance - can we say whether the
flight will land **15 or more minutes late**?

That is the whole project. It is a **classification** problem (late / not late), not a regression on
minutes, and it is a **schedule-only** problem: nothing observed on the day of the flight may be used,
because at prediction time it does not exist yet.

Who cares: airline operations control, which decides where to hold ground crews and gate staff, and
airport ground staff, who would rather know at 6 am which of the day's flights are the risky ones.

## 2. The data

| Property | Value |
|---|---|
| Source | Kaggle `usdot/flight-delays` - the US Bureau of Transportation Statistics on-time file |
| Period | 1 January - 31 December 2015, US domestic, 365 days |
| Raw size | 5,819,079 flights x 31 columns, 592 MB |
| Companion files | `airlines.csv` (14 carriers), `airports.csv` (322 airports) |
| After cleaning | 5,714,007 flights (cancelled 89,884 and diverted 15,187 removed) |
| Label | `is_delayed = ARRIVAL_DELAY >= 15` -> 1,063,438 delayed, **18.61%** |
| Modelling sample | 100,000 flights, stratified, 80,000 train / 20,000 test |

The file contains the answer three separate ways (the arrival delay, the arrival/departure timing chain,
and the five delay-cause columns which sum exactly to the arrival delay). All three are forbidden. What
remains is the timetable.

## 3. From raw CSV to Streamlit app

```
flights.csv (592 MB)
   |  scripts/build_dataset.py  - 4 cleaning rules, chunked, ~2 min
   v
flights_clean.csv (5,714,007 x 31)  +  flights_model_sample.csv (100k)  +  split_indices.csv
   |  src/features.py  - 5 engineered features, 9 candidate feature sets, leakage guard
   v
13 features -> 289 encoded columns (one-hot, min_frequency 0.001)
   |  scripts/make_queues.py -> run_jobs.py (90 + 200 + 55 + 9 fits, resumable)
   v
reports/05_model_comparison.csv  (11 rows: baselines, tuned, day-grouped)
   |  threshold 0.3929 from day-grouped out-of-fold scores
   v
reports/06_test_metrics.json  (4 estimates, calibration, segments)
   |  scripts/build_artifacts.py
   v
models/flight_delay_pipeline.joblib (2.25 MB) + metadata.json
   |  app/streamlit_app.py  - form, validation, risk score, grouped SHAP
   v
a gate agent sees: "risk 0.61 - high - because departure time and calendar"
```

## 4. The eight phases, one line each

1. **Problem and data understanding** - what a row is, what the label is, which columns are forbidden.
2. **Cleaning** - remove the 105,072 flights that cannot carry a label; impute and cap nothing.
3. **EDA** - the hour effect, the season, the day-level shocks, carriers, and distance being weak.
4. **Preprocessing** - 13 features chosen by a 90-fit ablation, encoded to 289 columns in a pipeline.
5. **Modelling** - four algorithms, 200-fit randomised search, day-grouped validation, XGBoost locked.
6. **Evaluation** - one test scoring at a fixed threshold, calibration, error segments, unseen period.
7. **Explainability** - SHAP global ranking, three local cases, stability across segments.
8. **Application** - a 2.25 MB artifact, a Streamlit form with validation, 8 passing tests.

## 5. Repository map

| Path | What lives there |
|---|---|
| `data/raw/` | the three Kaggle files, never modified |
| `data/processed/` | cleaned file, 100k sample, split indices, full-data scan (git-ignored) |
| `notebooks/` | 01-07, executed, figures embedded |
| `src/` | config, cleaning, features, pipeline, modeling, explain, validation |
| `scripts/` | build_dataset, make_queues, run_jobs, make_final_queue, aggregate_results, analyze_evaluation, build_artifacts, month_sensitivity |
| `app/` | the Streamlit interface |
| `tests/` | 8 AppTest checks |
| `models/` | artifact + metadata |
| `reports/` | 35 figures, ablation/comparison CSVs, evaluation tables, SHAP summary |
| `docs/` | brief, requirements, dictionary, decisions, progress, report, phase files, study guide |

## 6. The story in numbers

| Number | What it says |
|---|---|
| 5,819,079 -> 5,714,007 | 1.81% of rows removed, all of them flights that never arrived |
| 18.61% | the base rate; accuracy is therefore useless |
| 0.1873 | the dummy baseline F1 - what "no model" scores |
| 0.3704 | tuned XGBoost F1, stratified folds |
| **0.3459** | the same model with folds grouped by day - the honest CV number |
| 0.4025 | F1 on the held-out test at the locked threshold 0.3929 |
| 0.3783 | F1 of the threshold-free top-k rule |
| **0.2297** | F1 on an unseen two-month period - the honest forecast |
| 0.6975 / 0.3554 | test ROC-AUC / PR-AUC |
| [10765, 5513, 1395, 2327] | the confusion matrix: 62.5% of delays caught, 39% of flights flagged |
| 0.31148 / 0.29196 | mean absolute SHAP for `day_of_year` / `dep_minute` |
| 3.31e-06 | SHAP reconstruction error (the explanation is the model) |
| 354 | measured fits in total: 90 ablation + 200 tuning + 55 final + 9 Phase 6 |

## 7. Five ideas to explain even if you forget everything else

1. **The prediction moment decides the feature set.** Everything observed during the flight is
   forbidden, which is why the delay-cause columns cannot be used even though they are "explanations".
2. **Days are not interchangeable.** Random folds let the model recognise the day; between-day variance
   is 5.37% and daily delay rates run from 0% to 56.67%, so validation must group by day.
3. **The label is a threshold, so report four numbers, never one.** 0.3459 grouped CV, 0.4025 random
   test, 0.3783 top-k, 0.2297 unseen period.
4. **The output is a ranking, not a probability.** Calibration shows a 0.45 score is delayed 21.9% of
   the time, so the app says "risk score" and shows bands.
5. **The explanation is arithmetic, not story-telling.** SHAP contributions plus the base value
   reproduce the model output to 3e-06, and the ranking is stable across segments at Spearman 0.978.
