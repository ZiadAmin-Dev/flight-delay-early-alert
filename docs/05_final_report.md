# Final Report - Flight Delay Early Alert

University machine-learning project. Predict, from the published schedule alone, whether a US domestic
flight will arrive 15 or more minutes late; explain the prediction; serve it in a Streamlit app for
airline operations staff.

---

## 1. Introduction & Objectives

### 1.1 The problem

Late arrivals cascade. An aircraft that lands late flies its next rotation late; crews run out of duty
time; passengers miss connections; ground staff discover the problem when the flight is already at the
gate. An **early** warning - issued when the schedule is published, before the day of operation - lets
operations control hold a connection, pre-position a spare aircraft, adjust gate assignments, or tell
passengers before they leave home. A warning issued at push-back is a report, not a forecast.

### 1.2 Users

Airline operations control and airport ground staff. They need a ranking they can act on with a
limited alert budget, and they need to see *why* a flight is flagged so they can judge whether the
reason applies today.

### 1.3 Why machine learning

Delay risk is not a single-variable phenomenon. It depends on the time of day (delay accumulates through
the operating day), the season, the carrier's network, the airports at both ends, and the planned route.
A model can learn those interactions from a year of operations and produce a consistent score for every
scheduled flight. A rule ("flights after 18:00 are risky") captures one dimension and misses the rest.

### 1.4 Objectives

1. Build a supervised binary classifier for `is_delayed` using only schedule information.
2. Produce a calibrated-enough **risk score** and a plain-language explanation for each flight.
3. Ship a Streamlit prototype that validates input, warns about the model's blind spots, and never
   pretends to be a probability.
4. Keep the workflow reproducible and explainable end to end, so every team member can defend every
   number.

### 1.5 Success criteria and how they were met

| Criterion | Target | Result |
|---|---|---|
| Beat a trivial baseline | F1 well above the base rate | 0.3704 vs 0.1873 (stratified), 0.3459 vs 0.1870 (day-grouped) |
| Beat a linear baseline | Clear margin | +7.2 points F1, +5.6 points ROC-AUC |
| Primary metric | F1 for the delayed class | reported at a fixed operating rule, with ROC-AUC and PR-AUC |
| Explanations make sense | time-of-day and calendar first | `day_of_year` 0.311, `dep_minute` 0.292 |
| App works and validates | no crash, friendly errors | 8/8 AppTest checks |

---

## 2. Dataset (provenance, licence, limitations)

### 2.1 Source

- **Name:** *2015 Flight Delays and Cancellations*.
- **Publisher:** US Bureau of Transportation Statistics (BTS), Airline On-Time Performance data,
  <https://www.transtats.bts.gov/>.
- **Distribution used:** Kaggle `usdot/flight-delays`, <https://www.kaggle.com/datasets/usdot/flight-delays>.
- **Licence:** a US federal government work (public domain); the Kaggle listing republishes it without
  additional restrictions. Cite both the BTS dataset and the Kaggle listing in any write-up.
- **Files:** `flights.csv` (592 MB, 5,819,079 rows x 31 columns), `airlines.csv` (14 carriers),
  `airports.csv` (322 airports with coordinates).
- **Access:** public download, no login required; the project never re-downloads at runtime.

### 2.2 What a row is

One scheduled flight: carrier, flight number, aircraft tail, origin and destination airport, calendar
date, scheduled departure and arrival clock times (`HHMM`, local), planned block time in minutes,
distance in miles - followed by everything observed on the day: actual times, departure and arrival
delay, taxi and air times, cancellation and diversion flags, cancellation reason, and a five-way
breakdown of the delay by cause.

### 2.3 Scope

One year (2015), one country (US domestic), 14 carriers, 628 origin and 629 destination airports,
365 operating days. 89,884 flights were cancelled and 15,187 diverted; 5,714,007 arrived and are the
population this project models.

### 2.4 Limitations that matter for interpretation

1. **One year.** The model learns 2015's day-level events. A new year is an extrapolation (measured in
   §7.5).
2. **No weather, no aircraft rotation, no crew, no demand.** These are the strongest real-world drivers
   of delay, and they are absent.
3. **Schedule-only features.** The model cannot know that a specific aircraft is broken today.
4. **US domestic only.** Nothing here transfers to another country's airspace or airline practices
   without retraining.
5. **Sampled modelling.** The 100,000-flight modelling sample (Decision #38) is a compute compromise;
   every descriptive number in this report comes from all 5.7 million cleaned rows.

---

## 3. Data Cleaning

### 3.1 Rules and counts

| # | Rule | Rows removed | Rows left |
|---|---|---|---|
| 0 | raw file | - | 5,819,079 |
| 1 | drop cancelled flights | 89,884 | 5,729,195 |
| 2 | drop diverted flights | 15,187 | 5,714,008 |
| 3 | drop flights without a scheduled block time | 0 | 5,714,008 |
| 4 | drop `SCHEDULED_ARRIVAL = 2400` (invalid clock) | 1 | **5,714,007** |

### 3.2 Why each rule exists

- **Cancelled and diverted flights (105,071, 1.81%).** They never arrived, so `ARRIVAL_DELAY` does not
  exist for them. That is not a guess: the number of missing arrival delays in the raw file is exactly
  105,071, which equals cancelled (89,884) plus diverted (15,187). Treating them as "on time" would be
  false; treating them as "delayed" would be a different falsehood. Predicting cancellations is a
  separate problem with a separate label.
- **Missing block time (0 rows).** Six flights have no `SCHEDULED_TIME`, and all six were cancelled, so
  rule 1 removed them. The rule stays in the code as a guard against a future file where the overlap
  differs.
- **`SCHEDULED_ARRIVAL = 2400` (1 row).** A 24-hour clock never shows `2400` in this encoding (midnight
  is `0000`); it is a data-entry error, removed as a fixed invalid-value rule.

### 3.3 What was deliberately kept

- **Extreme delays.** 868 flights arrived more than 12 hours late and 32 more than 24 hours late, with a
  maximum of 1,971 minutes (32.8 hours). They are plausible and they cannot distort the label: the label
  is a 15-minute threshold, so an 8-hour delay and a 32-hour delay are both simply positives.
- **Missing tail numbers (14,721).** The column is forbidden as a feature anyway; inventing an aircraft
  would be inventing a fact.
- **All 31 raw columns in the cleaned file.** Nothing is silently lost, the EDA keeps its diagnostic
  columns, and the model is protected by the forbidden list in `src/config.py`, enforced by
  `assert_no_forbidden` (Decision #15).

### 3.4 No duplicate handling, and why that is a finding

Zero exact duplicate rows and zero repeated flight identities (airline + flight number + date + origin +
destination). Every row is a distinct scheduled operation, so the duplicate question that dominates
booking datasets does not exist here. What *does* exist is **same-day overlap**: a random split puts the
same calendar day in training and test, and days differ from 6% to 44% in delay rate. That is handled in
Phases 5 and 6 (Decisions #20, #28).

### 3.5 Reproducibility

The rules live in `src/cleaning.py`; the full-file pass is `scripts/build_dataset.py` (500,000-row
chunks, about two minutes); the notebook re-derives the rules on a million-row slice and verifies the
written file by counting its rows in chunks.

---

## 4. EDA Findings

Seventeen figures, all embedded in `notebooks/03_eda.ipynb`. Six findings changed later decisions.

### 4.1 Delay accumulates through the day (the dominant signal)

| Departure hour | Flights | Delayed | Rate |
|---|---|---|---|
| 05:00 | 115,647 | 8,403 | 7.3% |
| 06:00 | 398,508 | 35,995 | 9.0% |
| 09:00 | 346,299 | 49,113 | 14.2% |
| 12:00 | 349,867 | 61,499 | 17.6% |
| 15:00 | 361,296 | 77,632 | 21.5% |
| 17:00 | 382,551 | 93,608 | 24.5% |
| 19:00 | 324,418 | 85,148 | 26.2% |
| 21:00 | 183,405 | 44,626 | 24.3% |

A 17:00 departure is 2.7 times more likely to be late than a 06:00 departure. The boxplot shows the
median barely moving while the spread widens; the hour x weekday heatmap shows the pattern on every
weekday. This is the mechanism the features are built to capture.

### 4.2 Seasonality is real but modest

12.44% (October) to 23.48% (June), an 11-point spread. Volume does not explain it - the busiest months
are not the latest ones. `MONTH` and `day_of_year` stay in the feature set.

### 4.3 Days are not interchangeable

The daily delay rate runs from **6.4% (13 October) to 43.7% (30 December)**, a factor of seven, and the
series is jagged rather than smooth: whole regions have bad days together. This single finding drives
the day-grouped cross-validation (Decision #20) and the unseen-period test (Decision #28).

### 4.4 Carriers and airports differ

11.3% (HA) to 29.7% (NK) between carriers; 8.5% (ITO) to 24.7% (HPN) between airports with 5,000+
departures. Size does not explain it: the biggest carriers are not the latest ones, and the busiest
airports are not the worst ones. Both are kept as categorical features, with the explicit caveat that
they are proxies for route mix, hub congestion and regional weather.

### 4.5 The route matters little on its own

Distance and block time are strongly related to each other but move the delay rate by only about two
points across five distance bands. They stay because they describe the route and interact with the
airports, not because they predict delay alone.

### 4.6 The label is an operational cascade, not a weather event

| Delay cause | Minutes | Share |
|---|---|---|
| Late aircraft | 24,961,847 | 40.8% |
| Airline (carrier-internal) | 20,172,956 | 33.0% |
| Air system (NAS) | 14,335,762 | 23.4% |
| Weather | 3,100,233 | 5.1% |
| Security | 80,985 | 0.1% |

**73.8% of delay minutes come from the operation's own cascade.** That is why a schedule-only model can
work at all, and it is why the app's wording says "exposed to the day's accumulating delay" rather than
"bad weather expected".

---

## 5. Preprocessing & Feature Engineering

### 5.1 The split (Decision #3)

Stratified 80/20 on the label, seed 42, on the 100,000-flight sample: 80,000 training rows, 20,000 test
rows, both 18.61% delayed, both containing all 365 days. Indices persisted to
`data/processed/split_indices.csv`.

### 5.2 The pipeline (Decision #25)

One `ColumnTransformer` inside one `Pipeline`:

- numeric: median imputation, plus `StandardScaler` **only** for Logistic Regression;
- categorical: most-frequent imputation, then
  `OneHotEncoder(handle_unknown="ignore", min_frequency=0.001)`;
- 13 features → **289 encoded columns**.

`min_frequency=0.001` merges airports below 0.1% of training rows into one bucket (this is what keeps
628 airports from becoming 628 columns), and it is a learned parameter of the encoder, fitted on
training rows only. `handle_unknown="ignore"` is what lets the app score a flight with an unseen
airline: it becomes an all-zero indicator rather than an error.

### 5.3 Engineered features (Decision #22)

| Feature | Definition | Why |
|---|---|---|
| `dep_minute` | minutes since midnight of the scheduled departure | the clock effect is continuous |
| `arrival_minute` | minutes since midnight of the scheduled arrival (local at destination) | late-evening arrivals inherit the day's delay |
| `dep_hour` | hour of the scheduled departure | a coarse version trees can split cheaply |
| `is_weekend_flight` | Saturday or Sunday | weekend schedules differ |
| `day_of_year` | 1-365 | smooth seasonality |

All five are arithmetic on published schedule columns, so none can leak. `corr(SCHEDULED_DEPARTURE,
dep_minute) = 1.0000` - the raw `HHMM` integer and the minutes are the same information, which is what
the winning ablation variant removes.

### 5.4 The ablation (Decision #21)

Nine variants, two learners, five folds, training rows only: **90 measured fits**
(`reports/04_feature_ablation.csv`).

| Variant | RF F1 | RF PR-AUC | LR F1 |
|---|---|---|---|
| **V3_minutes_swap** (chosen) | **0.3429** | **0.3055** | 0.2992 |
| V1_engineered_core | 0.3303 | 0.2942 | 0.2987 |
| V2_add_is_peak_hour | 0.3241 | 0.2919 | 0.2983 |
| V0_base_10 | 0.3238 | 0.2848 | 0.2979 |
| V6_minutes_no_day | 0.3216 | 0.2851 | 0.2976 |
| V4_drop_day_of_month | 0.3168 | 0.2776 | 0.2977 |
| V7_minutes_no_day_of_year | 0.3148 | 0.2807 | 0.2980 |
| V5_drop_day_of_year | 0.3081 | 0.2726 | 0.2979 |
| V8_minutes_no_day_no_doy | 0.2874 | 0.2566 | 0.2979 |

Reading it: the engineered features add 0.65 points over the raw columns (V1 - V0); removing the
duplicated `HHMM` columns adds another 1.26 (V3 - V1); the hand-made rush-hour flag loses to both
(V2 < V1); dropping either calendar feature costs 1.4-2.2 points; the linear model is flat across all
nine variants (range 0.0016), because the gains are interactions it cannot represent.

### 5.5 The final feature set (Decision #26)

- **Numeric (10):** `MONTH`, `DAY`, `DAY_OF_WEEK`, `SCHEDULED_TIME`, `DISTANCE`, `dep_minute`,
  `arrival_minute`, `dep_hour`, `is_weekend_flight`, `day_of_year`.
- **Categorical (3):** `AIRLINE`, `ORIGIN_AIRPORT`, `DESTINATION_AIRPORT`.

Removed relative to the base set: the two raw clock columns. Not included: `is_peak_hour` (measured and
rejected), `YEAR` (constant), and every forbidden column.

---

## 6. Models (baseline vs tuned)

### 6.1 The operating rule (Decision #29)

At 18.61% prevalence a 0.5 cut labels almost nothing as delayed, and a cut tuned on a model's own
training scores is biased for tree ensembles. Every model is therefore scored with one rule: **flag the
highest-scoring 18.61% of held-out flights**. It uses training labels only, it is identical for every
model including the Dummy, and PR-AUC and ROC-AUC are reported alongside because they are
threshold-free.

### 6.2 Baselines (5-fold stratified CV, 80,000 training rows)

| Model | F1 | ROC-AUC | PR-AUC | Mean fit |
|---|---|---|---|---|
| DummyClassifier (prior) | 0.1873 | 0.5000 | 0.1861 | 0.3 s |
| LogisticRegression | 0.2992 | 0.6382 | 0.2711 | 2.7 s |
| RandomForest (100 trees) | 0.3392 | 0.6658 | 0.3055 | 16.0 s |
| XGBoost (defaults) | 0.3610 | 0.6853 | 0.3432 | 11.6 s |

### 6.3 Tuned models (randomised search, training rows only, ranked by PR-AUC)

| Model | Best configuration | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|
| LogisticRegression | `C=0.0383`, no class weight | 0.2980 | 0.6394 | 0.2718 |
| RandomForest | 300 trees, depth 30, `min_samples_leaf=2`, balanced | 0.3478 | 0.6800 | 0.3308 |
| XGBoost | 600 rounds, lr 0.05, depth 7, `min_child_weight=10`, `subsample=0.8`, `colsample_bytree=1.0`, `scale_pos_weight=3`, `reg_lambda=5` | **0.3704** | **0.6943** | **0.3549** |

Search budget: 20 Logistic Regression candidates, 6 Random Forest, 10 XGBoost, 5 folds each = 200 fits.
Gains: XGBoost +0.9 points, Random Forest +0.9, Logistic Regression -0.1 (nothing to find: its best
setting is mild regularisation, and the residual structure is interaction).

### 6.4 The day-grouped check (Decision #20)

| Model (tuned) | Stratified F1 | Day-grouped F1 | Difference | ROC-AUC (grouped) |
|---|---|---|---|---|
| Dummy | 0.1873 | 0.1870 | -0.0003 | 0.5000 |
| LogisticRegression | 0.2980 | 0.2935 | -0.0045 | 0.6368 |
| RandomForest | 0.3478 | 0.3272 | -0.0206 | 0.6646 |
| XGBoost | 0.3704 | **0.3459** | -0.0242 | 0.6751 |

The gradient is the measurement: the Dummy cannot memorise anything, the linear model loses half a
point, the ensembles lose two. Zero days are shared between training and validation in any fold.

### 6.5 Selection (Decision #28)

**XGBoost** is locked. It wins under both schemes (0.3704 vs 0.3478 stratified; 0.3459 vs 0.3272
grouped), it is the best calibrated of the three (§8), and it is far smaller: 600 shallow trees (about
25,500 leaves) against the forest's 300 depth-30 trees (about 1.6 million leaves). For a 2.25 MB
artifact that must be shipped, explained with SHAP and served in an app, that matters as much as the
0.019 F1 gap.

### 6.6 Model complexity

| Model | Complexity summary |
|---|---|
| LogisticRegression | 289 coefficients, all non-zero |
| RandomForest (tuned) | 300 trees, depth 30, ~1.6 M leaves |
| XGBoost (tuned) | 600 rounds, depth 7, 25,545 leaves, 50,690 nodes |

---

## 7. Evaluation & Error Analysis

### 7.1 The threshold (Decision #30)

Fixed **before** the test set was scored, from training-only evidence: the locked model was run through a
5-fold day-grouped cross-validation on the 80,000 training rows, and the threshold maximising F1 on those
out-of-fold scores is **0.3929** (OOF F1 0.3847, precision 0.2856, recall 0.5891). No test row was
involved.

### 7.2 The test set, scored once

| Metric | Value |
|---|---|
| F1 (delayed class) | **0.4025** |
| Precision | 0.2968 |
| Recall | 0.6252 |
| Accuracy | 0.6546 |
| ROC-AUC | 0.6975 |
| PR-AUC | 0.3554 |
| Brier | 0.1729 |
| Flagged share | 39.2% |
| TN / FP / FN / TP | 10,765 / 5,513 / 1,395 / 2,327 |

Under the model-comparison rule (top 18.61%): precision 0.3783, recall 0.3783, F1 0.3783.

### 7.3 Four estimates, one model

| Estimate | Rows | F1 | ROC-AUC | What it measures |
|---|---|---|---|---|
| Day-grouped CV | 80,000 | 0.3847 | 0.6751 | unseen operating days, same year |
| Random-split test | 20,000 | 0.4025 | 0.6975 | unseen flights, same days as training |
| Nov-Dec, frozen threshold | 16,281 | 0.2297 | 0.5936 | a period the model never saw |
| Nov-Dec, re-tuned threshold | 16,281 | 0.3299 | 0.5936 | the same period, adapted cut |

**Realistic expectation for a future period: 0.23-0.33 F1.** The 0.40 figure is a same-year,
same-day-overlap number and must not be quoted alone.

### 7.4 Where the model fails: the clock

| Departure band | Flights | Actual delay rate | Recall | False-alarm rate |
|---|---|---|---|---|
| 00:00-05:59 | 519 | 8.9% | 0.304 | 0.055 |
| 06:00-09:59 | 5,229 | 10.9% | **0.254** | 0.111 |
| 10:00-13:59 | 4,977 | 17.2% | 0.519 | 0.288 |
| 14:00-17:59 | 4,942 | 23.1% | 0.734 | 0.498 |
| 18:00-21:59 | 3,773 | 26.2% | **0.812** | 0.602 |
| 22:00-23:59 | 560 | 22.1% | 0.702 | 0.486 |

Recall triples across the day. Early in the morning nothing has gone wrong yet, so a late flight is late
for a reason the schedule cannot see. Distance bands show no comparable trend (recall 0.53-0.69); the
airline spread is wide but small in absolute terms. Full tables in `reports/06_error_by_segment.csv`.

### 7.5 The unseen-period experiment

Training on January-October and scoring November-December (16,281 flights, 17.95% delayed) at the frozen
threshold: 14.94% flagged, recall 0.2104, precision 0.2529, **F1 0.2297**, ROC-AUC 0.5936, PR-AUC
0.2344. Re-tuning the cut on that period gives **F1 0.3299 at 0.2201**. Two effects are visible at once:
the ranking degrades (ROC-AUC 0.70 → 0.59) and the frozen cut is calibrated for a busier part of the
year.

### 7.6 Why the random split is optimistic

100% of test flights share their calendar day with training flights, and the between-day share of delay
variance in the test set is 0.054. The model is partly recognising days. Grouping by day costs XGBoost
2.4 F1 points before any time shift is involved.

---

## 8. Reliability

### 8.1 Calibration

| Score bin | Flights | Mean score | Observed rate | Gap |
|---|---|---|---|---|
| 0.0-0.1 | 457 | 0.081 | 0.028 | -0.053 |
| 0.1-0.2 | 2,961 | 0.158 | 0.070 | -0.088 |
| 0.2-0.3 | 4,660 | 0.251 | 0.110 | -0.141 |
| 0.3-0.4 | 4,367 | 0.348 | 0.167 | -0.182 |
| 0.4-0.5 | 3,446 | 0.447 | 0.219 | -0.229 |
| 0.5-0.6 | 2,240 | 0.545 | 0.313 | -0.232 |
| 0.6-0.7 | 1,283 | 0.644 | 0.396 | -0.248 |

Every bin over-predicts, by 5 to 25 points. Brier score 0.1729. The cause is deliberate:
`scale_pos_weight=3` shifts the margin upward to catch more delays. **The output is a risk score, not a
probability** (Decision #31), and the app says so on screen.

### 8.2 What would fix it

A `CalibratedClassifierCV` (isotonic or Platt) around the fitted pipeline would bring the Brier score
down, at the cost of a calibrator that must be refitted for every deployment period. The operational
decision needs a ranking and a threshold, not a probability, so it was left as future work rather than
bolted on at the end.

---

## 9. Explainable AI

### 9.1 Method and verification

TreeSHAP values, computed by XGBoost's `pred_contribs=True` (Decision #32: `shap.TreeExplainer` cannot
parse this xgboost version's saved booster), aggregated from 289 encoded columns back to the 13
features. Base value **-0.3504** log-odds; **max reconstruction error 3.31e-06** over 800 test flights.

### 9.2 Global ranking (mean |SHAP|, 800 fixed-seed test flights)

| Rank | Feature | Mean abs SHAP |
|---|---|---|
| 1 | `day_of_year` | 0.31148 |
| 2 | `dep_minute` | 0.29196 |
| 3 | `AIRLINE` | 0.16128 |
| 4 | `DESTINATION_AIRPORT` | 0.13327 |
| 5 | `ORIGIN_AIRPORT` | 0.12313 |
| 6 | `arrival_minute` | 0.11224 |
| 7 | `SCHEDULED_TIME` | 0.08922 |
| 8 | `DISTANCE` | 0.08871 |

The ranking reproduces the EDA on the model itself. Two caveats stated in the notebook: `dep_hour` sits
below `dep_minute` because correlated features split credit, and `day_of_year` leads partly because a
single-year dataset lets it encode specific weeks.

### 9.3 Stability

Recomputed on early-morning flights only (400 rows): **Spearman 0.978** with the full ranking. The
explanation is not an artefact of one segment.

### 9.4 Three local cases (selected by rule, not by hand)

| Case | Flight | Score | Actual | Raises the score | Lowers the score |
|---|---|---|---|---|---|
| High risk, correct | UA DEN→IAH, 17:40, 4 Jan | 0.9155 | delayed | calendar 01/04, origin DEN, departure 17:40 | destination IAH, 140-min block, airline UA |
| Missed delay | UA ORD→MSY, 09:00, 16 Jul | 0.3922 | delayed | origin ORD, 837-mile route, airline UA | departure 09:00, arrival 11:20, 140-min block |
| Low risk, correct | WN PHL→BNA, 06:45, 2 May | 0.0381 | on time | origin PHL, 125-min block, 675-mile route | departure 06:45, calendar 05/02, destination BNA |

The middle case is the project in miniature: the model gets it just under the threshold, and the
explanation shows exactly why - ORD and the carrier push up, the early hour and the short block pull
down.

### 9.5 Wording rules

"Raises / lowers the risk score", never "causes". SHAP measures association, and airline and airport
stand in for route type, hub congestion and regional weather that the model never sees.

---

## 10. Application & Deployment

### 10.1 The app

`app/streamlit_app.py`: a form for the published schedule (date, airline, origin, destination,
scheduled departure, scheduled arrival, block time, distance). Features are derived with the same
`src/features.py` code as training; nothing is re-implemented. The first screen shows a typical flight
from the metadata (most common route, its usual times, median block and distance).

Output: a risk score at the fixed threshold, the three strongest factors raising it and the three
lowering it in plain language with their values, and a collapsed technical expander with all 13
per-feature SHAP values.

Validation and warnings: required custom category, unknown category, same origin and destination,
non-positive block time or distance, arrival inconsistent with departure plus block time by more than
three hours, late-evening/night departure (delay accumulation), early-morning caption (weakest
segment), and any year outside 2015 (extrapolation).

### 10.2 The artifact

`models/flight_delay_pipeline.joblib` (2.25 MB) + `models/metadata.json`. `scripts/build_artifacts.py`
refits the locked configuration, writes both files, then **reloads the artifact and asserts it
reproduces the Phase 6 confusion matrix**:

```
reloaded confusion matrix: [10765, 5513, 1395, 2327] | Phase 6: [10765, 5513, 1395, 2327]
reloaded F1 0.4025 | precision 0.2968 | recall 0.6252 | ROC-AUC 0.6975 | PR-AUC 0.3554
```

### 10.3 Tests

Eight `streamlit.testing.v1.AppTest` checks, 8/8 passing: valid input, missing field, unknown category,
same origin and destination, late-evening warning, SHAP section, grouped factor wording, out-of-range
year warning.

### 10.4 Month sensitivity

`reports/month_sensitivity.csv`: five fixed flights scored with only the month changed across all twelve
months. Mean score range **0.0226**, max **0.0443** - the seasonal feature nudges a flight's score
rather than dominating it.

### 10.5 Deployment status

**Not deployed.** Local launch (`streamlit run app/streamlit_app.py`) is the supported path.
`docs/deployment.md` documents the Streamlit Community Cloud steps and what the team must do
themselves; no credentials are stored in the repository and no deploy command was executed.

---

## 11. Limitations & Ethics

### 11.1 Statistical limitations

1. **One year, one country.** Any other period is an extrapolation; the unseen-period experiment
   quantifies how much that costs (F1 0.40 → 0.23 at a frozen threshold).
2. **Schedule-only features.** No weather, rotation, crew or demand data. The early-morning segment
   (recall 0.25) is a structural consequence, not a tuning failure.
3. **A 100,000-flight modelling sample.** Descriptive numbers use all 5.7 million rows, but the model
   itself saw 80,000. A larger sample would tighten the confidence intervals, not change the story.
4. **Single threshold.** 0.3929 favours recall; a different alert budget needs a different cut.

### 11.2 Interpretation risks

- **Association, not causation.** The SHAP ranking says which facts moved the score, not why a flight
  was late.
- **Proxy variables.** Airline and airport correlate with route economics and regional weather. A risk
  score could be misused to deprioritise a route; that would be a business decision, not a model
  output.
- **The delay-cause mix** shows the label is dominated by late aircraft and carrier-internal causes,
  which are precisely the factors a passenger cannot influence - worth remembering before anyone
  presents this as a passenger-facing tool.

### 11.3 Ethics

- No personal data is used, stored or needed: the file is flight-level operational data.
- The app is decision support: it never rebooks, cancels or penalises anything automatically, and it
  says so on the first screen.
- Every warning the app shows corresponds to a measured weakness of the model, not to a disclaimer
  reflex.

### 11.4 Risks if deployed carelessly

1. **Drift.** A model trained on 2015 will degrade on 2026 operations; retraining is mandatory.
2. **Threshold drift.** The unseen-period experiment shows the cut should follow the season.
3. **Over-trust.** The score is a ranking; a 0.92 is not "this flight will be late", it is "this flight
   looks like the ones that were late".

---

## 12. Conclusion

A schedule-only model can rank US domestic flights by delay risk well enough to be operationally
useful: F1 0.3459 on unseen operating days, ROC-AUC 0.6751, against a trivial floor of 0.1873 and a
linear baseline of 0.2935. It is strongest exactly where operations need it - afternoon and evening
departures, where delay has accumulated - and weakest where nothing has happened yet: early-morning
flights, where only a quarter of delays are caught.

The most valuable parts of the work are the honest ones: four performance estimates instead of one, a
threshold fixed before the test set was touched, calibration reported as a failure rather than hidden,
and an explanation that reproduces the EDA and admits its correlated-feature caveat. The biggest
improvements available are not more features of the same kind; they are weather and rolling history,
which this dataset does not contain.

---

## 13. How to Reproduce

```bash
pip install -r requirements.txt

# 1. data: one full pass over the 592 MB raw file (~2 min)
python scripts/build_dataset.py

# 2. queues for the measured runs
python scripts/make_queues.py            # ablation (90 fits) + search (200 fits)

# 3. run them in budgeted, resumable slices
python scripts/run_jobs.py --queue reports/_queue_ablation.json --results reports/_jobs_ablation.csv
python scripts/run_jobs.py --queue reports/_queue_tuned.json    --results reports/_jobs_tuned.csv

# 4. the final comparison table
python scripts/make_final_queue.py
python scripts/run_jobs.py --queue reports/_queue_final.json    --results reports/_jobs_final.csv
python scripts/aggregate_results.py      # -> reports/04_feature_ablation.csv, 05_model_comparison.csv

# 5. evaluation evidence
python scripts/run_jobs.py --queue reports/_queue_phase6.json   --results reports/_jobs_phase6.csv
python scripts/analyze_evaluation.py     # -> reports/06_*

# 6. artifacts and the app
python scripts/build_artifacts.py        # -> models/ + verification
python scripts/month_sensitivity.py      # -> reports/month_sensitivity.csv
python tests/test_app.py                 # 8 AppTest checks
python -m streamlit run app/streamlit_app.py
```

The seven notebooks run in order and re-create every figure in `reports/figures/` (and embed them).

**Environment:** Python 3.10.12, one CPU core, 1 GB RAM. Pinned versions in `requirements.txt`; the
app-only subset in `requirements-app.txt`.

---

## Appendix A - full model comparison (all 11 measured rows)

| Stage | Model | Validation | Folds | F1 | ROC-AUC | PR-AUC | Fit time |
|---|---|---|---|---|---|---|---|
| baseline | Dummy | stratified | 5 | 0.1873 | 0.5000 | 0.1861 | 0.3 s |
| baseline | Logistic Regression | stratified | 5 | 0.2992 | 0.6382 | 0.2711 | 2.8 s |
| baseline | Random Forest (100) | stratified | 5 | 0.3392 | 0.6658 | 0.3055 | 16.6 s |
| baseline | XGBoost (100) | stratified | 5 | 0.3610 | 0.6853 | 0.3432 | 5.7 s |
| tuned | Logistic Regression | stratified | 5 | 0.2980 | 0.6394 | 0.2718 | 1.8 s |
| tuned | Random Forest (300) | stratified | 5 | 0.3478 | 0.6800 | 0.3308 | 34.7 s |
| tuned | XGBoost (600) | stratified | 5 | **0.3704** | 0.6943 | 0.3549 | 31.6 s |
| grouped | Dummy | day-grouped | 5 | 0.1870 | 0.5000 | 0.1861 | 0.3 s |
| grouped | Logistic Regression | day-grouped | 5 | 0.2935 | 0.6368 | 0.2694 | 1.6 s |
| grouped | Random Forest (300) | day-grouped | 5 | 0.3272 | 0.6646 | 0.3081 | 33.2 s |
| grouped | XGBoost (600) | day-grouped | 2 | **0.3459** | 0.6751 | 0.3227 | 33.2 s |

One row needs a note. The tuned Logistic Regression (0.2980) is a hair *below* its default (0.2992) -
within one standard deviation, so tuning did nothing for the linear model. The day-grouped XGBoost row is
the mean of all five folds (0.3459, standard deviation 0.005), regenerated from the complete job file; an
earlier version of this table had been built from the first two folds only (0.3462), and the difference is
0.0003, well inside the fold-to-fold spread.

## Appendix B - feature ablation, all 18 measured rows

| Variant | LR F1 | LR PR-AUC | RF F1 | RF PR-AUC |
|---|---|---|---|---|
| `V3_minutes_swap` | **0.2992** | **0.2711** | **0.3429** | **0.3055** |
| `V1_engineered_core` | 0.2987 | 0.2709 | 0.3303 | 0.2942 |
| `V2_add_is_peak_hour` | 0.2983 | 0.2710 | 0.3241 | 0.2919 |
| `V7_minutes_no_day_of_year` | 0.2980 | 0.2710 | 0.3148 | 0.2807 |
| `V0_base_10` | 0.2979 | 0.2707 | 0.3238 | 0.2848 |
| `V5_drop_day_of_year` | 0.2979 | 0.2708 | 0.3081 | 0.2726 |
| `V8_minutes_no_day_no_doy` | 0.2979 | 0.2710 | 0.2874 | 0.2571 |
| `V4_drop_day_of_month` | 0.2977 | 0.2710 | 0.3168 | 0.2776 |
| `V6_minutes_no_day` | 0.2976 | 0.2710 | 0.3216 | 0.2851 |

The linear model is flat across all nine variants (0.2976-0.2992): it cannot use the interactions the new
features enable. The forest separates them, and the ordering there is the one that decided the feature
set.

## Appendix C - the error segments, in full

| Segment | n | Delay rate | Recall | False-alarm rate |
|---|---|---|---|---|
| hour 00-05 | 519 | 0.0886 | 0.3043 | 0.0550 |
| hour 06-09 | 5,229 | 0.1092 | 0.2539 | 0.1108 |
| hour 10-13 | 4,977 | 0.1716 | 0.5187 | 0.2884 |
| hour 14-17 | 4,942 | 0.2307 | 0.7342 | 0.4976 |
| hour 18-21 | 3,773 | 0.2616 | 0.8116 | 0.6023 |
| hour 22-23 | 560 | 0.2214 | 0.7016 | 0.4862 |
| distance < 400 | 5,441 | 0.1836 | 0.6066 | 0.3285 |
| distance 400-800 | 6,360 | 0.1774 | 0.6126 | 0.3207 |
| distance 800-1200 | 4,274 | 0.1947 | 0.6899 | 0.3762 |
| distance 1200-2000 | 2,615 | 0.2019 | 0.6288 | 0.3479 |
| distance 2000+ | 1,310 | 0.1794 | 0.5277 | 0.3302 |
| month 2 | 1,388 | 0.2241 | 0.8135 | 0.5664 |
| month 9 | 1,606 | 0.1276 | 0.3512 | 0.1492 |
| month 10 | 1,661 | 0.1192 | 0.2576 | 0.1169 |
| month 12 | 1,696 | 0.1999 | 0.6873 | 0.3906 |
| carrier AS | 582 | 0.1409 | 0.1707 | 0.1280 |
| carrier NK | 392 | 0.3010 | 0.7881 | 0.6460 |
| carrier DL | 3,098 | 0.1333 | 0.4673 | 0.1665 |
| carrier WN | 4,362 | 0.1859 | 0.6893 | 0.3562 |

The pattern: recall tracks the segment's base rate almost perfectly. Where delays are rare (September,
October, AS, the small hours) the model at a fixed threshold catches few of them; where they are common
(NK, February, the evening) it catches most. That is a consequence of one global threshold, and it is the
main thing a per-segment threshold would fix - at the cost of needing a base rate for the segment, which
is itself a forecast.

## Appendix D - the numbers you must be able to say without notes

- 5,819,079 raw flights; 5,714,007 after cleaning; 18.61% late.
- 13 features, 289 encoded columns, 100,000-flight modelling sample.
- Dummy 0.1873 -> Logistic 0.2980 -> Random Forest 0.3478 -> **XGBoost 0.3704** (stratified).
- Day-grouped: **0.3459** (XGBoost), 0.3272 (forest), 0.2935 (logistic).
- Threshold 0.3929, from out-of-fold training scores only.
- Test: F1 0.4025, precision 0.2968, recall 0.6252, ROC-AUC 0.6975, PR-AUC 0.3554.
- Confusion matrix [10765, 5513, 1395, 2327]; 39.2% of flights flagged.
- Top-k rule: 0.3783. Unseen period: 0.2297 (0.3299 if the threshold is retuned there).
- SHAP: `day_of_year` 0.31148, `dep_minute` 0.29196, `AIRLINE` 0.16128; reconstruction 3.31e-06;
  stability 0.978.
- Artifact 2.25 MB, 8/8 app tests, 354 measured fits, 35 figures, 169 notebook outputs.
