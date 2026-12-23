# Project Overview - Flight Delay Early Alert

This file is the map of the whole project: what it is, what each phase produced, the numbers you
must know cold, the rules that never change, and how to study the rest of the folder.

## 1. The project in one page

**Question.** Given only the published schedule of a US domestic flight, will it arrive 15 or more
minutes late?

**Why it matters.** Delay cascades. A late aircraft flies its next rotation late, crews run out of
duty time, passengers miss connections. An early warning - at schedule time, before the day of
operation - lets operations staff hold a connection, pre-position a spare aircraft, warn ground
staff, or tell passengers before they leave home. A warning issued at push-back is a report, not a
forecast.

**Data.** One year of every US domestic flight: *2015 Flight Delays and Cancellations*, the public
Bureau of Transportation Statistics on-time performance file, republished on Kaggle
(`usdot/flight-delays`). 5,819,079 scheduled flights, 31 columns, 14 carriers, 628 origin and 629
destination airports, 365 days.

**Label.** `is_delayed = 1` when `ARRIVAL_DELAY >= 15`. That is the BTS/industry definition of a late
arrival, so no threshold is invented (Decision #6). Cancelled and diverted flights are removed first,
because they never arrived and have no arrival delay.

**Features.** Only what is on the published schedule: date, day of week, airline, origin,
destination, scheduled departure and arrival clock times, planned block time, distance - plus five
derived time features. 13 features in total, 289 columns after one-hot encoding (Decision #26).

**Model.** A tuned XGBoost classifier (600 rounds, depth 7, learning rate 0.05,
`scale_pos_weight=3`), selected over a Dummy floor, a Logistic Regression and a Random Forest
(Decision #28).

**Output.** A risk score (0-1), a flag at the fixed threshold 0.3929, and the three or four factors
that moved that score, in plain language, inside a Streamlit app for operations staff (Phase 8).

**What it is not.** It is not a probability (calibration over-predicts by 5-25 points), not a
rebooking engine, and not a claim about 2026 - it knows 2015 only.

## 2. The dataset in detail

| Property | Value |
|---|---|
| Rows in the raw file | 5,819,079 |
| Columns | 31 |
| Cancelled | 89,884 (1.55%) |
| Diverted | 15,187 (0.26%) |
| Rows kept after cleaning | 5,714,007 |
| Delayed (label = 1) | 1,063,438 (18.61%) |
| Arrival delay, mean / sd | 4.41 / 39.27 minutes |
| Arrival delay, range | -87 (early) to 1,971 (32.8 h late) |
| Flights early or on time | 61.3% |
| Extreme delays kept | 868 flights > 12 h late, 32 > 24 h |
| Carriers / origin airports / destination airports | 14 / 628 / 629 |
| Exact duplicate rows | 0 |
| Days covered | 365 |

Three properties of the file drive the whole project:

1. **The answer is written three times.** `ARRIVAL_DELAY` is the label's source, `ARRIVAL_TIME` is
   the observed outcome, and the five delay-cause columns (`AIRLINE_DELAY`, `LATE_AIRCRAFT_DELAY`,
   `AIR_SYSTEM_DELAY`, `WEATHER_DELAY`, `SECURITY_DELAY`) sum **exactly** to the arrival delay on all
   1,063,438 delayed flights. All of them are forbidden as features.
2. **Missingness is structured, not random.** `ARRIVAL_DELAY` is missing exactly 105,071 times, which
   is precisely the number of cancelled plus diverted flights. That identity is the proof that the
   missing rows are the non-arrivals, not data errors.
3. **Days are wildly unequal.** The daily delay rate runs from 6.4% (13 October) to 43.7% (30
   December). This is why validation is done twice: a random split, and a day-grouped split.

## 3. The eight phases

| Phase | Question it answers | Main evidence |
|---|---|---|
| 1. Problem and data understanding | What is in the file, what is the label, what must never be used? | shape, missingness map, 18.61% delayed, forbidden list |
| 2. Data cleaning | Which rows are not usable flights? | 5,714,007 rows kept, 105,072 removed with reasons |
| 3. EDA | What actually drives delay? | 17 figures, 6 findings (hour accumulation first) |
| 4. Preprocessing | Which features deserve a place? | 9-variant ablation (90 fits), final 13 features |
| 5. Modelling | Which algorithm, and how honest is CV? | 11-row comparison table, day-grouped check, XGBoost locked |
| 6. Evaluation | How well does it do, and where does it fail? | 4 estimates, threshold curve, calibration, segment errors |
| 7. Explainability | Why did this flight get this score? | global ranking, 3 local cases, stability check |
| 8. Application | Can staff actually use it? | 2.25 MB artifact, 8/8 AppTest checks, launch guide |

## 4. The golden rules (and why each exists)

1. **Only the published schedule.** Anything observed on the day - actual times, taxi times, delay,
   cancellation, diversion - is forbidden. Without this rule the model learns the answer.
2. **The five delay-cause columns are diagnostic only.** They sum to the label; using them would be
   handing the model the answer with a bow on it.
3. **Learned transforms live inside the pipeline.** Imputation, one-hot encoding and scaling are
   fitted on training rows only, so no statistic of the test set leaks back into training.
4. **The test set is scored once.** Model selection and tuning use cross-validation on the 80,000
   training rows; the 20,000 test rows are touched at the end of Phase 6, once.
5. **One operating rule for every model.** Flag the highest-scoring 18.61% of held-out flights (the
   training delay rate). A 0.5 cut is meaningless at this prevalence.
6. **The threshold comes from training data only.** 0.3929 was chosen on day-grouped out-of-fold
   scores before the test set was scored.
7. **Call it a risk score.** Calibration shows the scores run 5-25 points above the observed rate.
8. **Every number in these documents comes from a run in the repository.** No estimates.

## 5. Numbers you should know cold

| Number | Meaning |
|---|---|
| 5,819,079 | flights in the raw file |
| 5,714,007 | flights after cleaning (18.61% delayed) |
| 1,063,438 | delayed flights in the cleaned data |
| 100,000 | modelling sample (80,000 train / 20,000 test) |
| 13 | features (10 numeric + 3 categorical) |
| 0.1873 | Dummy baseline F1 |
| 0.2980 | tuned Logistic Regression F1 |
| 0.3478 | tuned Random Forest F1 |
| 0.3704 | tuned XGBoost F1, random split |
| 0.3459 | tuned XGBoost F1, day-grouped |
| 0.3929 | frozen decision threshold |
| 0.4025 | test F1 at that threshold (precision 0.2968, recall 0.6252) |
| 0.6975 | test ROC-AUC |
| 0.1729 | test Brier score |
| 0.2297 | F1 on November-December at the frozen threshold |
| 0.3299 | F1 on the same period with the threshold re-tuned |
| 0.311 / 0.292 | mean abs SHAP of `day_of_year` / `dep_minute` |
| 2.25 MB | model artifact size |
| 8/8 | app checks passing |

## 6. Words you must be able to define

- **is_delayed** - arrival 15+ minutes late; the label.
- **Prediction moment** - schedule publication, before the day of operation.
- **Leakage** - using information that only exists after the outcome.
- **Prevalence / base rate** - 18.61% of flights are late; it sets the floor for every metric.
- **Top-k operating rule** - flag the highest-scoring 18.61% of held-out flights.
- **StratifiedKFold** - 5 folds that keep the class balance in each fold.
- **Day-grouped CV (GroupKFold)** - every flight of a calendar day stays in one fold.
- **Unseen period test** - train January-October, score November-December.
- **Precision / recall / F1** - of the flagged flights, how many were late / of the late flights, how
  many were flagged / their harmonic mean.
- **PR-AUC and ROC-AUC** - threshold-free ranking metrics.
- **Calibration** - whether a score of 0.3 means a 30% chance. Ours does not.
- **SHAP** - each feature's contribution to one score, in log-odds.
- **Risk score** - the model output, interpreted as a ranking, not a probability.

## 7. The 45-second version (say this first)

"We predict, from the published schedule alone, whether a US domestic flight will arrive fifteen or
more minutes late. The data is one year of every US flight - 5.8 million rows - and the label is the
industry definition of late, which is 18.6% of flights. The trap is leakage: the file contains the
actual times and a breakdown of why each flight was late, which sums exactly to the delay, so all of
that is forbidden and we keep only schedule facts. We compared four algorithms on 13 features, and a
tuned XGBoost won with an F1 of 0.37 on a random split and 0.35 when whole days are held out. On a
period it never saw, F1 drops to 0.23 - and we report that too, because it is the honest number. The
model is a ranking, not a probability: it says which flights to watch, not what will happen."

## 8. Where everything lives

| Path | Contents |
|---|---|
| `data/raw/` | `flights.csv` (592 MB), `airlines.csv`, `airports.csv` - never modified |
| `data/processed/` | cleaned file, modelling sample, split, full-data scan (git-ignored) |
| `notebooks/01-07` | one executed notebook per phase, with figures embedded |
| `src/` | `config`, `cleaning`, `features`, `pipeline`, `modeling`, `explain` |
| `scripts/` | `build_dataset`, `make_queues`, `run_jobs`, `make_final_queue`, `aggregate_results`, `analyze_evaluation`, `build_artifacts`, `month_sensitivity` |
| `models/` | `flight_delay_pipeline.joblib` + `metadata.json` |
| `reports/` | 35 figures, 4 evidence CSVs, 2 JSON summaries |
| `app/` | `streamlit_app.py` |
| `tests/` | `test_app.py` (8 AppTest checks) |
| `docs/` | this folder, plus `phases/` (presentation notes) and `study/` (learning guide) |

## 9. Status at a glance

Phases 1-8 complete. Seven notebooks executed with real outputs and 35 embedded figures. Model
artifact built and verified against the Phase 6 confusion matrix. App passes 8/8 checks. Not
deployed (local launch documented; cloud steps in `docs/deployment.md`).

## 10. How to study with this folder

1. Read this page once, slowly, and say the 45-second version out loud.
2. Read `docs/study/00_START_HERE.md` for the plain-English version and the reading order.
3. For each phase you present, read `phase_0N.md` in this folder: it has the numbers, the decisions,
   what we deliberately did not do, and the likely questions with answers.
4. Rehearse `docs/defense_notes.md`: 20 questions, short answers.
5. Keep `docs/03_decisions_log.md` open during the defense - if a question starts with "why did you
   not…", the answer is almost always a numbered decision there.

---

## 11. The evidence behind each claim

| Claim you might make | The file that proves it |
|---|---|
| "18.61% of flights are late" | `data/processed/full_data_scan.json: target.delayed_rate` |
| "We removed 105,072 flights, and only flights that never arrived" | `full_data_scan.json: cleaning` |
| "The delay-cause columns are the answer" | `full_data_scan.json: cause_minutes_total` and the identity in notebook 01 |
| "Nine feature sets were compared" | `reports/04_feature_ablation.csv` (18 rows) |
| "The final model is tuned XGBoost" | `reports/05_best_configs.json` |
| "XGBoost is best in both validation schemes" | `reports/05_model_comparison.csv` (11 rows) |
| "The threshold came from training data only" | `reports/06_test_metrics.json: oof.threshold` |
| "The test score is 0.4025" | `06_test_metrics.json: test_at_oof_threshold` |
| "An unseen period gives 0.2297" | `06_test_metrics.json: time_split` |
| "The scores are not probabilities" | `reports/06_calibration.csv` |
| "Where the model fails" | `reports/06_error_by_segment.csv` (37 rows) |
| "SHAP is verified against the model" | `reports/07_shap_summary.json` reconstruction error |
| "The explanation is stable" | same file, Spearman 0.978 |
| "The app works and reproduces the test matrix" | `tests/test_app.py`, `scripts/build_artifacts.py` |

## 12. The three questions a professor will actually ask

**"Why is your score not higher?"** Because the label is mostly set by weather and by the aircraft's
previous legs, and neither is in the schedule. With 13 schedule features, ROC-AUC 0.70 is close to the
ceiling; anything much higher would mean a leaked column.

**"How do you know it generalises?"** Two ways. Folds grouped by calendar day: 0.3459 against 0.3704. And
an unseen two-month period scored once with the same threshold: 0.2297. Both are reported next to the
optimistic number, never instead of it.

**"Why should operations trust a score they cannot read?"** They do not read the score, they read the
factors: departure time, calendar, arrival time, route and carrier, grouped and signed. The explanation is
verified arithmetic, not a story.

## 13. If you have ten minutes before the presentation

1. Read §7 (the 45-second version) out loud twice.
2. Read the four estimates in §5 until you can say them without the paper.
3. Open `reports/figures/06_estimate_comparison.png` and `reports/figures/03_departure_hour_vs_delay.png`.
4. Read `defense_notes.md` questions 1-5.
