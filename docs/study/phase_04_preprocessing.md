# Phase 04 - Preprocessing and Feature Engineering

## 1. In one sentence (with an everyday analogy)
Turn the timetable into a table a model can read - like translating a train timetable into a spreadsheet
where every column is a number, without ever adding a column that says when the train actually arrived.

## 2. Why this phase exists
Phase 1 said which columns are allowed; Phase 4 decides how they enter the model, and proves the
choice by measurement rather than taste. Three things have to be right: no leaked column, no
information that only exists at test time (an imputer fitted on the test rows is a leak), and a
feature set that earns each of its columns.

## 3. Concepts you must understand first
- **Pipeline**: preprocessing steps bundled with the model so they are fitted on training folds only
  and applied identically at prediction time.
- **ColumnTransformer**: one preprocessor per column group (numeric, categorical) applied in parallel.
- **One-hot encoding with a frequency floor**: a categorical value seen fewer than 0.1% of the time is
  folded into a shared "infrequent" level instead of getting its own column.
- **Ablation**: remove or add one thing at a time and measure, so the claim "this feature helps" is a
  number, not an opinion.
- **Stratified split**: keep the 18.61% delay rate in both halves.
- **Day groups**: the calendar date of each flight, used in Phase 5 to group folds.

## 4. What we actually did, step by step
1. **Built five engineered features** from the schedule:
   `dep_minute` (minutes after midnight from the `HHMM` field), `arrival_minute`, `dep_hour`,
   `day_of_year` (1-365) and `is_weekend_flight`.
2. **Defined X and y** and read the persisted split from `data/processed/split_indices.csv`:
   80,000 train / 20,000 test, both at 18.61% delayed.
3. **Ran the leakage guard** in the notebook - `assert_no_forbidden` raises when `ARRIVAL_DELAY` is
   passed as a feature, and the cell shows the exception rather than describing it.
4. **Built nine feature sets** and measured all of them with two learners over five stratified folds:
   **90 fits**, recorded in `reports/04_feature_ablation.csv`.

   | Variant | What it is |
   |---|---|
   | `V0_base_10` | the ten raw schedule columns |
   | `V1_engineered_core` | base + the five engineered features |
   | `V2_add_is_peak_hour` | `V1` + a peak-hour flag |
   | `V3_minutes_swap` | `V1` with `SCHEDULED_DEPARTURE`/`SCHEDULED_ARRIVAL` replaced by the minute versions |
   | `V4_drop_day_of_month` | `V3` without `DAY` |
   | `V5_drop_day_of_year` | `V3` without `day_of_year` |
   | `V6_minutes_no_day` | `V3` without `DAY` and without `day_of_year` |
   | `V7_minutes_no_day_of_year` | `V3` without `day_of_year` |
   | `V8_minutes_no_day_no_doy` | `V3` without either |

5. **Measured the winner**: `V3_minutes_swap` - 13 features, **289 encoded columns**, Random Forest F1
   **0.3429**, Logistic Regression F1 **0.2992**.
6. **Recorded the spread**: the weakest variant is `V8_minutes_no_day_no_doy` at Random Forest F1
   **0.2874**, 5.5 points below the winner. `day_of_year` alone is worth 2.8 points on the forest
   (`V7` 0.3148 vs `V3` 0.3429).
7. **Fixed the preprocessing**: numeric columns get a median imputer (the `StandardScaler` sits only in
   the Logistic Regression pipeline, where the solver needs it); categorical columns get a most-frequent
   imputer and one-hot encoding with `handle_unknown="ignore"` and `min_frequency=0.001`.
8. **Checked the result of the encoder**: 289 columns, and no rare airport blown up into its own column.

## 5. Decisions made in this phase
- **#21** Nine-variant ablation, two learners, five folds, training rows only (90 measured fits).
- **#22** Five engineered features, all deterministic functions of the published schedule.
- **#23** `is_peak_hour` rejected: `V2` 0.3241 < `V1` 0.3303 for the forest, so a hand-made rush-hour
  flag adds nothing over `dep_hour`.
- **#25** One-hot with `handle_unknown="ignore"` and `min_frequency=0.001`; `StandardScaler` only in the
  Logistic Regression pipeline. Rejected: full one-hot (hundreds of near-empty columns) and target
  encoding (a learned statistic, riskier to keep leak-free).
- **#26** Final set `V3_minutes_swap`: 10 numeric + 3 categorical = 13 features, 289 encoded columns.
- **#27** No capping and no resampling; imbalance is handled by `scale_pos_weight` during tuning, where
  it can be measured.
- **#38** The ablation and all modelling run on the 100,000-flight sample.

## 6. Traps and examiner questions
**"Why engineer features at all if a tree can split anywhere?"** A tree can split `SCHEDULED_DEPARTURE`
at 1759, but the meaningful split is "after the evening peak" - the minute version makes the same split
available with one comparison, and the ablation shows the forest gains 1.9 points from the set
(`V0` 0.3238 -> `V3` 0.3429).
**"Isn't `day_of_year` just overfitting to 2015?"** Partly: it carries season and 2015's own events.
The ablation says it is worth 2.8 points in validation; Phase 6 measures what it costs on an unseen
period (F1 0.2297 there). Both numbers are reported.
**"Why not target-encode the airports?"** Target encoding is a learned statistic; it has to be fitted
inside every fold to stay leak-free, and it is fragile with 322 levels. One-hot with a frequency floor
is simpler and it is what the ablation measured.
**"Where is the imputer fitted?"** Inside the pipeline, on training rows only. The median it learns is
printed in the notebook (cell "the fitted medians"), so you can see it is not a constant we typed.
**"Why is 289 columns not too many for 80,000 rows?"** It is 0.36% of the rows per column, and the
linear model's coefficients are all non-zero and stable across folds; the forest ignores the rest.

## 7. Files to study, in reading order
| File | What it is / what to look for | Safe to skim | Time |
|---|---|---|---|
| `src/features.py` | The nine feature sets, the five engineered features, `assert_no_forbidden` | - | 8 min |
| `src/pipeline.py` | `build_preprocessor` and the two pipelines | - | 4 min |
| `notebooks/04_preprocessing_and_features.ipynb` | The ablation, the guard, the fitted medians | - | 12 min |
| `reports/04_feature_ablation.csv` | All 18 rows: 9 variants x 2 learners | - | 3 min |
| `reports/figures/04_feature_variants_cv.png` | The same table as a picture | - | 2 min |
| `docs/03_decisions_log.md` rows 21-27, 38 | Reasons and rejected alternatives | - | 5 min |

## 8. Hands-on (verified, under 10 minutes)
```bash
python3 - <<'PY'
import pandas as pd
from pathlib import Path
R = Path("reports")
abl = pd.read_csv(R / "04_feature_ablation.csv")
print(abl.pivot(index="variant", columns="model", values="f1_mean").round(4).to_string())
from src.features import FEATURE_SETS, FINAL_FEATURE_SET
print("final set:", FINAL_FEATURE_SET)
print("numeric:", FEATURE_SETS[FINAL_FEATURE_SET][0])
print("categorical:", FEATURE_SETS[FINAL_FEATURE_SET][1])
PY
```
Expected: `V3_minutes_swap` first for both learners, `V8_minutes_no_day_no_doy` last for the forest, and
13 features: 10 numeric and 3 categorical. Read-only.

## 9. Self-test
1. Name the five engineered features and the column each comes from.
2. How many feature sets were measured, and how many fits did that cost?
3. Which variant won, and by how much over the raw columns?
4. What does `min_frequency=0.001` do, and why is it needed?
5. Where is the median imputer fitted, and why does that matter?
6. What happens if someone passes `ARRIVAL_DELAY` as a feature?

## Answers
1. `dep_minute` and `dep_hour` from `SCHEDULED_DEPARTURE`, `arrival_minute` from `SCHEDULED_ARRIVAL`,
   `day_of_year` from `MONTH`/`DAY`, `is_weekend_flight` from `DAY_OF_WEEK`.
2. Nine variants x two learners x five folds = 90 fits.
3. `V3_minutes_swap`, 0.3429 against 0.3238 for `V0_base_10` on the Random Forest (+1.9 points).
4. Categorical levels rarer than 0.1% are merged into one shared level, so 322 airports do not become
   322 columns of near-empty data.
5. Inside the pipeline, on training folds only - so the value never sees test rows.
6. `assert_no_forbidden` raises an error and the pipeline does not run.

## 10. Explain it in 2 minutes
"Phase 4 is where the timetable becomes a matrix. Thirteen features: the airline, the two airports, the
scheduled departure and arrival expressed as minutes after midnight, the hour, the block time, the
distance, the day of week, the day of year and a weekend flag. Nothing observed on the day is in there,
and the guard that enforces it is executable - the notebook demonstrates the rejection. The choice of
that exact set is not taste: nine candidate sets were measured with two learners over five folds, 90
fits, and the winner beats the raw columns by 1.9 F1 points. The single most expensive thing to drop is
day-of-year, 2.8 points, which is why it stayed even though it will cost us on an unseen period. The
preprocessing - median imputer, scaler for the linear model, one-hot with a 0.1% frequency floor -
lives inside the pipeline, so it is fitted on training rows only and applied identically at serving
time."
