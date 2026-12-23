# Phase 4 - Preprocessing & Feature Engineering

**Notebook:** `notebooks/04_preprocessing_and_features.ipynb` (28 cells, 1 figure)
**Code:** `src/features.py` (feature sets, engineered features, split, day groups), `src/pipeline.py`
(preprocessor and pipeline builders)
**Evidence:** `reports/04_feature_ablation.csv` (18 rows), `reports/figures/04_feature_variants_cv.png`
**Decisions logged:** #21, #22, #23, #25, #26, #27

## 1. What this phase is for

Three jobs:

1. **Define X and y and freeze the split**, so every later phase sees exactly the same rows.
2. **Engineer a small number of features** that encode what the EDA found.
3. **Decide by measurement which feature set to carry forward.** Feature choices are the easiest place
   to argue for hours and the easiest place to be wrong; here they are settled by a 9-variant ablation
   with 90 measured fits.

## 2. X and y, and the leakage guard

`y` is `is_delayed`. `X` is whatever the chosen feature set says, and nothing else: the guard
`assert_no_forbidden` runs on every feature list before it is used, and raises if a forbidden column
appears. The notebook demonstrates it by trying to use `ARRIVAL_DELAY` as a feature:

```
rejected as expected: Forbidden/target columns found in features: ['ARRIVAL_DELAY']
```

That is the difference between a rule that is documented and a rule that is enforced.

## 3. The split (Decision #3)

Stratified 80/20 on the label, `RANDOM_STATE = 42`, on the 100,000-flight modelling sample:

| Split | Rows | Delayed rate | Distinct days |
|---|---|---|---|
| train | 80,000 | 18.61% | 365 |
| test | 20,000 | 18.61% | 365 |

The row indices are written to `data/processed/split_indices.csv` and every later phase reads them, so
the split cannot silently drift between notebooks. Note the last column: **both halves contain all 365
days** - that is the same-day overlap the day-grouped check exists to measure.

Why a 100,000-flight sample at all? Decision #38: one CPU core and 1 GB of memory cannot
cross-validate 4.6 million training rows 354 times, and the sample keeps the delay rate at 18.61% and
every airline and airport. Cleaning and EDA used all 5.7 million rows, so every descriptive number in
this project is exact.

## 4. The preprocessing pipeline (Decision #25)

One `ColumnTransformer`, built in `src/pipeline.py`, wrapped with the estimator in a single
`Pipeline`:

- **Numeric:** `SimpleImputer(strategy="median")`, then `StandardScaler` **only** for Logistic
  Regression.
- **Categorical:** `SimpleImputer(strategy="most_frequent")`, then
  `OneHotEncoder(handle_unknown="ignore", min_frequency=0.001, sparse_output=False)`.
- **Result:** 13 features → **289 encoded columns**.

Three details that matter:

1. **`min_frequency=0.001`** merges every level that appears in fewer than 0.1% of training rows into
   one "infrequent" bucket. With 628 origin and 629 destination airports this is what keeps the matrix
   at 289 columns instead of 1,250, and it keeps the merged levels *inside* the fitted encoder, so the
   threshold is learned on training rows only.
2. **`handle_unknown="ignore"`** means an unseen airline or airport at prediction time becomes an
   all-zero indicator instead of an error - which is exactly what the app needs, and why the app warns
   when the user types an unknown code.
3. **Scaling only for the linear model.** Without it the Logistic Regression solver failed to converge
   within 1,000 iterations; with it, it converges in a couple of seconds. Trees do not need it, and
   scaling them would only add a step.

## 5. Engineered features (Decision #22)

Five deterministic functions of the published schedule:

| Feature | Definition | Why it exists |
|---|---|---|
| `dep_minute` | minutes since midnight of the scheduled departure | the clock effect is continuous, not just hourly |
| `arrival_minute` | minutes since midnight of the scheduled arrival (local at destination) | late-evening arrivals inherit the day's delay |
| `dep_hour` | hour of the scheduled departure (0-23) | coarse version of the same signal, easier for trees to split |
| `is_weekend_flight` | 1 if `DAY_OF_WEEK` ∈ {6, 7} | weekend schedules differ |
| `day_of_year` | 1-365 | smooth seasonality without month steps |

Two facts the notebook verifies:

- **They cannot leak.** All five are arithmetic on columns that exist when the schedule is published.
- **Two of them are redundant with the raw clock columns.** `corr(SCHEDULED_DEPARTURE, dep_minute) =
  1.0000` - the `HHMM` integer and the minutes-since-midnight number are the same information in two
  encodings. That redundancy is what the V3 variant tests.

`SCHEDULED_ARRIVAL` deserves a note: it is a **local clock time at the destination**, so it differs
from departure + block time by the time-zone offset. Only 51.4% of rows match within a minute. It
therefore carries information the other columns do not (roughly, the direction of travel), which is why
`arrival_minute` is a feature rather than a derived quantity.

## 6. The ablation - the heart of the phase

Nine feature sets, two learners (Logistic Regression and Random Forest), five stratified folds each,
training rows only: **90 measured fits**, logged one job at a time in `reports/_jobs_ablation.csv` and
summarised in `reports/04_feature_ablation.csv`.

| Variant | Change against V1 | RF F1 | RF ROC-AUC | RF PR-AUC | LR F1 |
|---|---|---|---|---|---|
| **V3_minutes_swap** | drop the two raw `HHMM` columns | **0.3429** | **0.6658** | **0.3055** | 0.2992 |
| V1_engineered_core | the five engineered features | 0.3303 | 0.6577 | 0.2942 | 0.2987 |
| V2_add_is_peak_hour | + hand-made rush-hour flag | 0.3241 | 0.6552 | 0.2919 | 0.2983 |
| V0_base_10 | raw schedule columns only | 0.3238 | 0.6519 | 0.2848 | 0.2979 |
| V6_minutes_no_day | V3 without `DAY` | 0.3216 | 0.6526 | 0.2851 | 0.2976 |
| V4_drop_day_of_month | V1 without `DAY` | 0.3168 | 0.6457 | 0.2776 | 0.2977 |
| V7_minutes_no_day_of_year | V3 without `day_of_year` | 0.3148 | 0.6476 | 0.2807 | 0.2980 |
| V5_drop_day_of_year | V1 without `day_of_year` | 0.3081 | 0.6407 | 0.2726 | 0.2979 |
| V8_minutes_no_day_no_doy | V3 without `DAY` or `day_of_year` | 0.2874 | 0.6243 | 0.2566 | 0.2979 |

**How to read it.**

1. **The engineered features earn their place.** V1 - V0 = **+0.65 F1 points** for the forest. The
   model does better when it is handed the clock in a usable form than when it has to derive it from an
   `HHMM` integer.
2. **The minutes swap is the biggest single win.** V3 - V1 = **+1.26 points**. Handing the forest both
   `SCHEDULED_DEPARTURE = 1740` and `dep_minute = 1060` gives it two perfectly collinear views of one
   variable; dropping the raw one improves both F1 and PR-AUC. This is the kind of thing you only find
   by measuring.
3. **`is_peak_hour` is rejected.** V2 scores *below* V1 for both learners (0.3241 vs 0.3303 for the
   forest, 0.2983 vs 0.2987 for the linear model). A hand-made 06-09/16-19 flag adds nothing on top of
   `dep_hour`, because the model can cut the day wherever it wants - and it does.
4. **Both calendar features matter.** Dropping `day_of_year` costs the forest 2.2 points (V5 vs V1),
   dropping `DAY` costs 1.4 (V4 vs V1), and dropping both is the worst variant of all (V8, 0.2874).
   Day-level effects are real - which is exactly why Phase 5 groups by day.
5. **The linear model is flat.** Every variant sits between 0.2976 and 0.2992 - a range of 0.0016. The
   gains from the engineered features are *interactions* (hour × season × route) that a linear model
   cannot represent. That is the honest explanation of why the same feature set helps one model and not
   the other.

### The selection rule and the chosen variant (Decision #26)

The rule, fixed before looking at the table: **highest mean F1 across the five folds, tie-broken by
PR-AUC and then by the smaller feature count.** The winner is `V3_minutes_swap` for the forest
(0.3429 F1, 0.3055 PR-AUC) and it is tied-best for the linear model (0.2992, the highest of the nine).

### The final 13 features

- **Numeric (10):** `MONTH`, `DAY`, `DAY_OF_WEEK`, `SCHEDULED_TIME`, `DISTANCE`, `dep_minute`,
  `arrival_minute`, `dep_hour`, `is_weekend_flight`, `day_of_year`.
- **Categorical (3):** `AIRLINE`, `ORIGIN_AIRPORT`, `DESTINATION_AIRPORT`.

Removed relative to the base set: the two raw `HHMM` clock columns (redundant with the minutes) and
nothing else. Not included: `is_peak_hour` (rejected on evidence), `YEAR` (constant), and every
forbidden column.

## 7. Side experiments that were measured and rejected

- **A hand-made rush-hour flag** (V2, above): rejected, both learners got worse.
- **Capping `DISTANCE` or `SCHEDULED_TIME` at the training p99.** Both are bounded by the physics of
  the route, and the tree models do not need a cap. The `QuantileClipper` helper is kept in
  `src/pipeline.py` so the experiment is reproducible, but it is not in the final pipeline.
- **Resampling the classes.** 18.61% positives is moderate imbalance, not a pathology. Changing the
  training distribution belongs in Phase 5, where the effect on precision and recall can be measured
  against the cost of false alarms - and it was: `scale_pos_weight=3` was selected there, on evidence.
- **Dropping `DISTANCE`.** It costs almost nothing to keep and it interacts with the airports; the
  ablation never showed a gain from removing it.

## 8. Decisions taken in this phase

- **#21 - 9-variant ablation, two learners, 5 folds, training rows only.** Reason: feature choices must
  be measured, not argued.
- **#22 - five engineered features.** Reason: the EDA's hour and season findings, and all five are
  deterministic.
- **#23 - reject `is_peak_hour`.** Reason: measured below V1 for both learners.
- **#25 - `min_frequency=0.001`, scale only for Logistic Regression.** Reason: keeps the matrix at 289
  columns, handles unseen categories, and the linear solver needs scaling to converge.
- **#26 - final feature set `V3_minutes_swap` (13 features).** Reason: best forest variant, tied-best
  linear variant, and it removes an exact collinearity.
- **#27 - no capping, no resampling here.** Reason: measured as noise; imbalance is a Phase 5 choice.

## 9. What we deliberately did **not** do

- **We did not add rolling history features** (the carrier's on-time rate over the last seven days on
  that route, the airport's departure throughput in the last hour). They are the obvious next step and
  they are legitimate at schedule time *if lagged properly*, but they need a careful
  time-aware construction that would have doubled the size of this phase. They are in the future-work
  list instead.
- **We did not target-encode the airports.** With a 100,000-flight sample and 628 airports, target
  encoding would need an inner cross-validation to avoid leakage, and one-hot with `min_frequency`
  already handles the tail.
- **We did not keep `FLIGHT_NUMBER` or `TAIL_NUMBER`** as categorical features, even though both would
  raise the CV score: they are identifiers, and the tail is not known at schedule time.
- **We did not tune anything in this phase.** Model choice and hyperparameters belong to Phase 5; here
  the learners are fixed defaults, used only as measuring instruments for the feature sets.
- **We did not use the test rows for any of the ablation.** The test set is scored once, in Phase 6.

## 10. The 45-second version

"We built nine candidate feature sets and measured all ninety fits instead of arguing about them. The
winner drops the raw HHMM clock columns and keeps their minutes-since-midnight versions, because
keeping both handed the forest the same variable twice - that single change was worth 1.3 F1 points.
The five engineered time features were worth another 0.65 points over the raw columns. A hand-made
rush-hour flag lost to simply letting the model cut the hour itself, and dropping either the day of the
month or the day of the year cost one to three points, which tells you day-level effects are real.
That is why the final set has thirteen features, and it is also why we validate by day in the next
phase."

## 11. If the professor asks…

**"Why only 13 features? The dataset has 31 columns."**
Because 18 of the 31 are forbidden (actual times, delays, the cause breakdown, cancellation, the two
identifiers), one is constant (`YEAR`), and the two raw clock columns duplicate the engineered minutes.
13 is what is left after the ablation showed the rest adds nothing.

**"Why keep both `DAY` and `day_of_year`? They are both calendar."**
They answer different questions: `DAY` is the position inside the month (and, with `MONTH`, pins the
exact date), `day_of_year` is a smooth annual position. Dropping either one costs the forest 1.4-2.2
F1 points, and dropping both costs 4.3 - the ablation measured it rather than guessing.

**"Why is `is_peak_hour` rejected when it sounds sensible?"**
Because the model already has `dep_hour` and can cut wherever the data says; forcing a hand-made
06-09/16-19 boundary made both learners slightly worse. It is a good example of a feature that
"makes business sense" and does not make the model better.

**"Why one-hot and not target encoding for 628 airports?"**
Target encoding would need an inner cross-validation to avoid leaking the label into the encoding, and
one-hot with `min_frequency=0.001` already merges the long tail into a single bucket. With a 100,000-row
sample, the simpler encoding is also the safer one.

**"What exactly does `min_frequency=0.001` do?"**
It merges any category that appears in fewer than 0.1% of **training** rows into one "infrequent"
level. It is a learned parameter of the encoder, so it is fitted inside the pipeline on training rows
only - the test set never influences which airports get merged.

**"Why not standardise the features for the tree models?"**
Trees split on order, not on distance, so scaling changes nothing for them. It matters for the linear
model, where unscaled features made the solver fail to converge; that is why `StandardScaler` is only
in the Logistic Regression pipeline.

**"Is 0.34 F1 after all this work disappointing?"**
It is the honest number for schedule-only features, and it is 15 points above the trivial baseline. The
model ranks flights well enough to be useful (ROC-AUC 0.67 on unseen days), and the biggest gains left
on the table are not features we rejected - they are weather and rolling history, which the file does
not contain.

**"How long did the ablation take?"**
90 fits, run as resumable jobs: the Logistic Regression fits take about 3 seconds each and the forest
fits about 18, so roughly 25 minutes of compute in total on one core.

## 12. What to show in the presentation

1. **`04_feature_variants_cv.png`** - the ablation bar chart; point at the two bars that matter
   (V3 vs V1) and say "+1.3 points from removing a duplicate column".
2. **The ablation table** - show that `is_peak_hour` is *below* V1, not above.
3. **The engineered-features table** - five rows, each with a one-line reason.
4. **`corr(SCHEDULED_DEPARTURE, dep_minute) = 1.0000`** - one number that explains the winning change.
5. **The pipeline print-out** - the `ColumnTransformer` with median imputation, one-hot at
   `min_frequency=0.001`, and the scaler only in the linear branch.
6. **The final feature list** - 13 features, 289 encoded columns, and the sentence "the ablation chose
   them, not us".
