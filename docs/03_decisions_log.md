# Decisions Log - Flight Delay Early Alert

Every decision that affects data, features, modelling, evaluation or the app is recorded here so a
later session knows **what** was decided, **why**, and what was rejected.

## How to use this log

- **Add a row, do not edit one.** If a decision changes, add a new row that supersedes the old one and
  say why. The history is the point: it shows the project reasoning rather than its final state.
- **Quote the number.** Every reason cites the measurement that produced it (a count, an F1, a
  correlation). "It seemed better" is not a reason.
- **Name the alternative.** The "Alternatives considered" column is what a defense question usually
  asks about ("why did you not just…"). If the alternative was measured, say what it measured.
- **Keep it short but specific.** One sentence of reason, one sentence of evidence.
- **The code cites these numbers.** `src/config.py`, `src/features.py`, `src/modeling.py`,
  `src/explain.py`, the scripts and the notebooks all reference decision numbers in their comments, so a
  reader can jump from a line of code to the argument behind it.

## Reading order for a defense

1. #6 and #7 - the label and the prediction moment (everything else follows from these).
2. #16 and #17 - why there is no duplicate protocol, and why the delay causes are not features.
3. #20 and #29 - the day-grouped check and the operating rule (the two validation decisions).
4. #26 and #28 - the final feature set and the locked model.
5. #30 and #31 - the threshold and the "risk score" wording.
6. #32 and #33 - how SHAP was computed and how it is presented.
7. #38 and #39 - the compute constraints that shaped the build.

| # | Phase | Decision | Reason | Alternatives considered |
|---|---|---|---|---|
| 1 | Setup | Python 3.10 with pandas, numpy, matplotlib, seaborn, scikit-learn, xgboost, shap, joblib, streamlit. | Simple stack for tabular ML + XAI + a Streamlit app; everything needed is in `requirements.txt`. | Adding a deep-learning framework; a BI tool instead of Streamlit. |
| 2 | Setup | `RANDOM_STATE = 42` everywhere. | Reproducible comparisons across phases. | A different seed per phase. |
| 3 | Setup | Primary split: stratified 80/20 on `is_delayed`; row indices persisted. | Keeps the class balance in both halves and prevents silent split drift. | Time-based split as the primary split (used as an extra check instead, #28). |
| 4 | Setup | All learned transforms inside a `Pipeline`/`ColumnTransformer`, fitted on training rows only. | Prevents leakage and guarantees identical preprocessing in training and app inference. | Manual preprocessing per notebook. |
| 5 | Setup | Model set: `DummyClassifier`, `LogisticRegression`, `RandomForestClassifier`, `XGBClassifier`. | Trivial floor + linear reference + two different nonlinear ensembles. | Only one complex model. |
| 6 | Setup | Target: `is_delayed = ARRIVAL_DELAY >= 15`. | The industry definition of a late arrival (BTS and most carriers), so no arbitrary threshold is invented. | 5, 10 or 30 minutes; predicting the delay in minutes (regression). |
| 7 | Setup | Prediction moment = schedule publication. Forbidden: all actual times, delays, taxi and air times, cancellation/diversion, the five delay causes, `TAIL_NUMBER`, `FLIGHT_NUMBER`. | Aligns features with the real decision point; anything observed on the day leaks the outcome. | Predicting at push-back (would allow departure delay); keeping the aircraft tail. |
| 8 | Setup | Figures saved as `reports/figures/NN_description.png`. | Reproducible reporting, easy reuse in the report. | Figures only inside notebooks. |
| 9 | Phase 2 | Drop the 89,884 cancelled flights. | They never arrived: no arrival delay exists, and predicting cancellations is a different problem. | Treat them as "not delayed" (false); a separate cancellation model. |
| 10 | Phase 2 | Drop the 15,187 diverted flights. | Same reason: the flight did not arrive at its scheduled destination. | Keep them with the arrival delay of the diversion airport. |
| 11 | Phase 2 | The 6 rows without `SCHEDULED_TIME` need no separate rule. | All six were cancelled, so rule #9 already removed them (verified: 0 remain). | Impute the block time. |
| 12 | Phase 2 | Drop the 1 row whose `SCHEDULED_ARRIVAL` is `2400`. | `2400` is not a valid `HH:MM` value (midnight is `0000`); a data-entry error. | Map it to `0000`. |
| 13 | Phase 2 | Keep extreme arrival delays (868 flights > 12 h, 32 > 24 h). | The label is a 15-minute threshold, so an 8-hour and a 32-hour delay are both simply "delayed"; the values are plausible. | Cap or winsorise the delay; drop the tail. |
| 14 | Phase 2 | No imputation in cleaning. | Imputation belongs in the pipeline so it is fitted on training rows only. | Fill missing values in the cleaned file. |
| 15 | Phase 2 | Keep all 31 raw columns in the cleaned file (plus `is_delayed`); enforce the forbidden list in `src/config.py`. | Nothing is silently lost, the EDA can still use the diagnostic columns, and one list governs the model. | Drop forbidden columns from the file. |
| 16 | Phase 1/2 | No duplicate handling is needed: 0 exact duplicate rows and 0 repeated flight identities. | Every row is a distinct scheduled operation; the booking-dataset duplicate problem does not exist here. | Deduplicate by airline/route/date anyway. |
| 17 | Phase 1 | The five delay-cause columns are diagnostic only. | They sum **exactly** to `ARRIVAL_DELAY` on all 1,063,438 delayed flights (verified on the full file), so they are pure leakage. They still explain what the label means in EDA. | Use them as features (leakage); delete them from the file. |
| 18 | Phase 1 | `TAIL_NUMBER` and `FLIGHT_NUMBER` are forbidden identifiers. | The aircraft is assigned near the day of operation (14,721 missing) and the flight designator has 7,000+ values with no transferable meaning. | Target-encode the flight number; treat the tail as a "has aircraft" flag. |
| 19 | Phase 3 | Six EDA findings drive the feature and validation design (hour accumulation, seasonality, day-level shocks, carrier and airport spread, weak distance effect, delay-cause mix). | Each finding maps to a concrete decision below (#20, #22, #23, #26, #28). | Explore more variables without acting on them. |
| 20 | Phase 5 | In addition to StratifiedKFold, run a **GroupKFold by calendar day** (5 folds) in which every flight of a day stays in one fold. | Daily delay rates range from 6.4% to 43.7%: a random split lets the model recognise a bad day rather than predict a bad flight. Grouping removes that advantage before the test set is touched. | Random split only; deduplicate by day before splitting (changes the class balance). |
| 21 | Phase 4 | Nine-variant feature ablation, two learners, 5 folds, training rows only. | Feature choices must be measured, not argued. 90 measured fits. | Pick features by intuition; a single 3-variant comparison. |
| 22 | Phase 4 | Engineer five schedule features: `dep_minute`, `arrival_minute`, `dep_hour`, `is_weekend_flight`, `day_of_year`. | All are deterministic functions of the published schedule (no leakage) and encode the hour-accumulation and seasonality findings from Phase 3. | No engineered features; adding rush-hour and holiday flags. |
| 23 | Phase 4 | Reject `is_peak_hour` (06-09 and 16-19). | V2 scored below V1 for both learners (RF 0.3241 vs 0.3303): a hand-made rush-hour flag adds nothing on top of `dep_hour`. | Keep it because it "makes business sense". |
| 24 | Phase 5 | Search budget: 20 Logistic Regression candidates, 6 Random Forest, 10 XGBoost; every fit runs as a resumable job and candidates are ranked by PR-AUC. | One CPU core: a 5-fold search cannot run in one process. The job runner makes the search interruptible and auditable (200 measured fits in `reports/_jobs_tuned.csv`). | `RandomizedSearchCV` in one process (would need hours); a larger grid. |
| 25 | Phase 4 | `OneHotEncoder(handle_unknown="ignore", min_frequency=0.001)`; `StandardScaler` only in the Logistic Regression pipeline. | 628 origin airports collapse to a few hundred stable indicators; scaling is needed by the linear solver and unnecessary for trees. | No `min_frequency` (hundreds of tiny dummies); scaling everything. |
| 26 | Phase 4 | **Final feature set: `V3_minutes_swap`** - 10 numeric (`MONTH`, `DAY`, `DAY_OF_WEEK`, `SCHEDULED_TIME`, `DISTANCE`, `dep_minute`, `arrival_minute`, `dep_hour`, `is_weekend_flight`, `day_of_year`) + 3 categorical (`AIRLINE`, `ORIGIN_AIRPORT`, `DESTINATION_AIRPORT`). | Best Random Forest variant (F1 0.3429 vs 0.3303 for V1, 0.3148 for V7) and tied-best for Logistic Regression. Dropping the raw `HHMM` columns removes an exact collinearity with the minute versions. | V1 (15 features), V6/V7/V8 (calendar drops: 1.3-3.5 pp worse), V0 (raw only). |
| 27 | Phase 4 | No capping and no resampling in preprocessing. | Distance and block time are bounded by the route; the training-only p99 cap moved Logistic Regression F1 by less than 0.001. Imbalance is handled by `scale_pos_weight` in tuning, where it can be measured. | Winsorising distance; SMOTE; class weights frozen into the feature set. |
| 28 | Phase 6 | Report **four** numbers side by side: day-grouped CV F1 0.3459, random-split test F1 0.4025, unseen period (Nov-Dec) F1 0.2297 at the frozen threshold, and 0.3299 with a threshold re-tuned on that period. | Each answers a different question. Quoting the 0.40 alone would overstate next-month performance; quoting the 0.23 alone would hide that much of the drop is threshold drift. | Quote only the random-split test; quote only the unseen period. |
| 29 | Phase 5/6 | Operating rule for model comparison: flag the highest-scoring share of held-out flights equal to the training delay rate (18.61%). | A 0.5 cut labels almost nothing as delayed at this prevalence, and a cut tuned on a model's own training scores is biased for tree ensembles (their scores saturate). The top-k rule is identical for every model, including the Dummy. | F1 at 0.5 (degenerate: 0.08 for the forest); F1 at a per-model tuned cut (biased). |
| 30 | Phase 6 | Fix the decision threshold at **0.3929**, chosen by maximising F1 on the day-grouped out-of-fold scores of the 80,000 training rows, before the test set was scored. | Training-only evidence, no test row involved. The test set is then scored once. | Tune the threshold on the test set; keep 0.5 (under-flags by 20 points of recall). |
| 31 | Phase 6 | Call the output a **risk score**, never a probability. | Calibration shows the scores run 5-25 points above the observed delay rate in every bin (Brier 0.1729); `scale_pos_weight=3` deliberately shifts them. | Fit a calibrator; rename nothing and let readers assume probabilities. |
| 32 | Phase 7 | Compute SHAP values with XGBoost's `pred_contribs=True` instead of `shap.TreeExplainer`. | `TreeExplainer` in this environment cannot parse the booster's saved config (`base_score` stored as the string `[4.079273E-1]`) and raises `ValueError`. `pred_contribs` computes the same TreeSHAP values and reconstructs the margin to 3.3e-06. | Pin older xgboost/shap versions; drop SHAP for permutation importance. |
| 33 | Phase 7 | Group related columns into three staff-facing factors: **calendar / season**, **departure time of day**, **arrival time of day**; keep the 13 per-feature values in a technical expander. | Staff think in "when does it leave", not in `dep_minute` vs `dep_hour`. The grouped sum keeps the reconstruction exact. | Show 13 raw columns only; drop correlated columns from the explanation. |
| 34 | Phase 7 | Global ranking leads with `day_of_year` (0.31148) and `dep_minute` (0.29196), then `AIRLINE` (0.16128); the ranking is stable on early-morning flights (Spearman 0.978). State that SHAP is association, not causation. | Confirms the Phase 3 story on the model itself, and the stability check shows the explanation is not an artefact of one segment. | Present the ranking as causal; skip the stability check. |
| 35 | Phase 8 | Derive `MONTH`, `DAY`, `DAY_OF_WEEK` in the app from a date picker using `date.isoweekday()` (1 = Monday), matching the dataset convention. | Verified against the data in Phase 1 (`DAY_OF_WEEK` 4 = Thursday for 2015-01-01); avoids an off-by-one weekday. | ISO week numbering; hard-coded defaults. |
| 36 | Phase 8 | App warnings: late-evening/night departure (delay accumulation), early-morning caveat (weakest segment), arrival time inconsistent with departure + block time (> 3 h), flight year outside 2015 (extrapolation), unknown category. | Each warning maps to measured evidence from Phases 3, 6 and 8; staff should see the model's blind spots, not just its score. | Show the score alone. |
| 37 | Phase 8 | Track the 2.25 MB artifact and `metadata.json`; eight `AppTest` checks; a month-sensitivity script (`reports/month_sensitivity.csv`, mean score range 0.0226, max 0.0443). | A deployable app that needs no dataset, and a measured statement about how much the month feature can move a score. | Ship without tests; ignore the month sensitivity. |
| 38 | Phase 1/2 | Modelling runs on a **stratified 100,000-flight sample** (18.61% delayed, seed 42) of the 5,714,007 cleaned flights; cleaning and EDA use every row. | The build environment has one CPU core and 1 GB of memory: one XGBoost fit on 4.57 million training rows takes about ten minutes, so the 290 measured fits in this project would take days. The sample keeps the delay rate and every airline and airport. | Use one month of data instead (loses seasonality); reduce the number of measured fits; train on the full file and skip cross-validation. |
| 39 | Project | Cleaning lives in `notebooks/02_data_cleaning.ipynb` and `src/cleaning.py`, with the full-file pass in `scripts/build_dataset.py`; validation lives inline in the app. | The raw file is 592 MB and a notebook must re-run in about a minute, so the full pass runs once in a script and the notebook displays the recorded evidence and verifies the file. `src/validation.py` stays a pointer because the app is the only input surface. | Cleaning inline in the notebook only (too slow to re-run); moving everything into `src/` and leaving thin notebooks. |
| 40 | Phase 3 | EDA rates are computed on **all 5,714,007 cleaned rows** by streamed chunk aggregation; plots that need individual rows (boxplots, scatters, correlation matrix) use the 100,000-flight sample, and every such cell says so in its title. | A 5.7 M-row scatter would be unreadable and would not fit in 1 GB of memory, but a sampled *rate* would be a weaker claim than an exact one. Splitting the two keeps the numbers exact and the pictures honest. | Sample everything (fast, weaker numbers); plot everything (impossible here); plot full-file histograms and sample the rest without labelling which is which. |
| 41 | Phase 5 | Search candidates are ranked by **mean PR-AUC**, not by F1. | F1 at any cut depends on the cut; PR-AUC is threshold-free, so it ranks candidates on ranking quality rather than on where a fixed rule happens to land. The top-k F1 is still reported for the winner and for every model in the final table. | Rank by F1 at the top-k rule (noisier, and dominated by the cut); rank by ROC-AUC (optimistic under class imbalance). |
| 42 | Phase 6 | **No probability calibrator** was fitted. | It would improve the Brier score, but the operational decision needs a ranking and a threshold, and a calibrator has to be refitted for every deployment period - which would hide the drift the unseen-period test exposes. The honest alternative is to call the output a risk score (#31) and report the calibration table as evidence. | Fit isotonic/Platt calibration and report calibrated probabilities; report raw scores as probabilities (rejected: over-predicts by up to 25 points). |
| 43 | Phase 6 | Error-analysis bands are **fixed before looking at the results**: six departure-hour bands, five distance bands, all 14 airlines, all 12 months. | Choosing bands after seeing the errors is how a report accidentally finds a flattering story. Fixed bands mean the hour-band weakness is a finding, not a selection. | Data-driven bins (quantiles); a single overall error table; hand-picked "interesting" segments. |
| 44 | Phase 7 | Global SHAP uses **800 fixed-seed test rows**; the segment-stability check uses **400 early-morning rows**. | The ranking is stable at that size (Spearman 0.978 against the segment ranking) and each row costs a TreeSHAP pass over 600 trees. 800 rows keeps the notebook under a minute and the conclusion unchanged. | All 20,000 test rows (slow, no change in ranking); 100 rows (noisy, unstable). |
| 45 | Phase 7 | The `day_of_year` first place is reported **with its caveat**: it carries seasonality *and*, because the data is one year, specific weeks. | Without the caveat the ranking would imply the model has learned a seasonal law; in fact part of that importance is 2015's own day-level events, which is exactly why the unseen-period test degrades. | Report the ranking without interpretation; drop `day_of_year` to make the explanation cleaner (rejected: it costs 2.2 F1 points). |
| 46 | Phase 8 | App defaults (route, times, block time, distance) come from `models/metadata.json`, not from hard-coded values in the app. | The first screen should show a **typical** flight, and "typical" is a property of the training data. Storing it in metadata means the defaults change automatically if the model is retrained. | Hard-code a plausible flight; leave the form empty (bad first impression, and the score is meaningless without values). |
| 47 | Phase 8 | The app **never reads the dataset**; it loads the artifact and metadata only. | Serving from the CSV would need 592 MB at runtime, would be slower, and would let feature code drift between training and serving. The artifact is 2.25 MB and self-describing. | Score from the cleaned CSV at runtime; re-derive features in the app with a second implementation (rejected: two implementations drift). |
| 48 | Project | Every fit runs through `scripts/run_jobs.py` with a time budget, one configuration and one fold per job, appended to a CSV. | One core, and a session can be interrupted: a single long search would lose everything on a stop, and a notebook cannot hold a 200-fit search. The job runner makes the work resumable and auditable, and it is how all 354 measured fits in this project were produced. | `RandomizedSearchCV` in one process (hours, all-or-nothing); one notebook cell per model (loses the search). |
| 49 | Project | The notebooks are executed with `%matplotlib inline` so that **figures are embedded in the notebook**, not only saved to `reports/figures/`. | The first execution pass used `matplotlib.use("Agg")`, which writes files but renders nothing inside a cell: the notebooks looked empty even though the analysis had run. A notebook that does not show its own evidence is not evidence. | Keep `Agg` and rely on the PNG files; embed images by hand afterwards (fragile). |
| 50 | Project | Documentation is written to **presentation depth**: every phase file carries the numbers, the decisions, what was deliberately not done, the 45-second version, the likely questions with answers, and what to show. | The project is graded on understanding, not on code volume, and the team has to defend it. A one-page summary per phase would leave the defense to improvisation. | Keep the docs as short summaries; rely on the notebooks alone. |
| 51 | Project | Modelling runs on the sample but **every descriptive number uses all cleaned rows**, and the documents say which is which. | Mixing sample-based and full-file numbers silently would be a subtle dishonesty: "18.61% of flights are late" is a full-file fact, "F1 0.3704" is a sample fact. Each document labels them. | Use the sample everywhere (simpler, weaker descriptive claims); use the full file for everything (not possible here). |
| 52 | Project | Two validation schemes are reported for every model, and the **lower** one is the one used in the abstract. | A single scheme invites cherry-picking; reporting both and quoting the pessimistic one is the only version that survives a "how do you know?" question. | Report the random split only; report both but quote the flattering one. |
| 53 | Project | Publish the completed repository as **public** on GitHub (`ZiadAmin-Dev/flight-delay-early-alert`) with the existing `.gitignore` unchanged. | The team needs a shareable submission; 114 tracked files (~6.9 MB) contain code, docs, executed notebooks, figures, evidence and the 2.25 MB model artifact, while the 592 MB raw CSV, derived data and job queues stay ignored and no credentials or personal data are committed. Publishing the code is separate from #37, which still declines to deploy a public prediction endpoint on 2015 data. | Keep the project local only; commit the raw dataset or private credentials; deploy the app publicly. |
| 54 | Project | For a fresh local checkout, run the app with `scikit-learn==1.7.2`, `streamlit` and `xgboost`; regenerate `data/processed/` with `scripts/build_dataset.py` only when re-running the analysis. | The saved pipeline is pickled with scikit-learn 1.7.2; version 1.9.1 raises `AttributeError: 'SimpleImputer' object has no attribute '_fill_dtype'` on prediction, while 1.7.2 has a Python 3.14 wheel and passes 8/8 app checks. The app reads only `models/`, so the git-ignored derived CSVs are not needed to serve it. | Rebuild the tracked artifact on a newer scikit-learn (would change the delivered model); commit derived data to git. |
| 55 | Project | Deliver the presentation as a **30-slide 16:9 PDF** (`reports/Flight_Delay_Early_Alert_Presentation.pdf`) generated by `scripts/build_presentation.py` from the phase docs and all **35/35** figures, rendered through Microsoft Edge headless. | Every number is copied from already-measured evidence in `docs/phases/` and `reports/`; Edge is already installed, so no PDF library was added, and the output has selectable text with figures verified visually on representative slides. | Hand-written slide images (not editable/searchable); installing a new PDF library; omitting figures or writing new numbers. |
| 56 | Project | Publish a **cumulative per-phase PDF series** in `presentations/` (`phase_00_introduction.pdf`, then `phase_01.pdf` … `phase_08.pdf`), built by `scripts/build_phase_pdfs.py --phase N` from `docs/phases/` and the verified slide definitions in `scripts/build_presentation.py`. | The team wants each phase PDF to build on the previous one; reusing the same measured numbers and slide definitions guarantees the series is consistent with the full deck and has no invented findings. | Rewriting each phase from scratch (risks number drift); independent non-cumulative phase decks. |

## Decisions that were reconsidered

Two decisions changed after their first version, and both are recorded rather than rewritten:

- **The operating rule (#29) replaced an earlier "F1 at 0.5" convention.** The first ablation run
  reported F1 0.005 for Logistic Regression and 0.08 for the forest, which measured the cut rather than
  the model. The top-k rule was adopted and every table was re-run with it.
- **The feature set (#26) started as `V7_minutes_no_day_of_year` in the code**, because it looked like
  the natural combination of the two candidate changes. The ablation said otherwise: `day_of_year` is
  worth 2.2 F1 points, so `V3_minutes_swap` was locked and the default in `src/features.py` was
  corrected before any model was tuned.

## Decisions that look odd until you read the reason

- **#13 keep the 32 flights that arrived more than 24 hours late.** The label is a threshold, so their
  magnitude never enters the model.
- **#16 no duplicate protocol.** There are zero duplicates; the equivalent risk is same-day overlap, and
  that is what #20 and #28 address.
- **#32 not using `shap.TreeExplainer`.** A version incompatibility, proven by the reconstruction check
  rather than assumed.
- **#38 modelling on 100,000 flights.** A compute constraint, stated openly, with every descriptive
  number still computed on the full file.

---

## Decisions indexed by phase

| Phase | Decisions |
|---|---|
| 1 - problem and data | #6, #7, #8, #16, #17, #18 |
| 2 - cleaning | #9, #10, #11, #12, #13, #14, #15 |
| 3 - EDA | #19, #22, #26 (evidence), #20, #28 (evidence) |
| 4 - preprocessing | #21, #23, #25, #26, #27, #38 |
| 5 - modelling | #20, #24, #28, #29, #41 |
| 6 - evaluation | #30, #31, #42, #43 |
| 7 - explainability | #32, #33, #34, #44, #45 |
| 8 - application | #35, #36, #37, #46, #47 |
| project-wide | #39, #48, #49, #50, #51, #52, #53, #54, #55, #56 |

## Ideas that were measured and rejected

These are the decisions that cost real time. They are listed together because a defense question often
starts with "did you consider…".

| Idea | Measured result | Why it was rejected |
|---|---|---|
| Cap delays at the 99th percentile before the split | would be a learned statistic applied before the split | leaks a test-set statistic into training; the label is a threshold so magnitude never enters |
| Impute `SCHEDULED_TIME` | the six gaps were cancelled flights | nothing to impute |
| Keep cancelled flights labelled "delayed" | would mix two different outcomes | a cancellation is not a late arrival |
| `is_peak_hour` as an extra feature | RF 0.3241 vs 0.3303 without it | it adds nothing over `dep_minute` |
| Keep `DAY` (day of month) | RF 0.3168 vs 0.3429 without it | noise once `day_of_year` exists |
| Drop `day_of_year` | RF 0.3148 vs 0.3429 | it is worth 2.8 F1 points in validation, and its 2015-specific part is disclosed |
| Target-encode the airports | not measured as the final candidate | a learned statistic that must be fitted per fold; fragile at 322 levels |
| `class_weight="balanced"` for XGBoost | beaten by `scale_pos_weight=3` in the search | the search covered it |
| Rank candidates by F1 at 0.5 | F1 0.005 for the linear model | measures the cut, not the model |
| Fit a probability calibrator | would improve the Brier score | hides the drift the unseen-period test exposes; the app does not need probabilities |
| Report only the random-split test score | 0.4025 | it is the optimistic number; the report always carries four estimates |
| Tune the threshold on the unseen period | 0.3299 at 0.2201 | that would make the period not unseen; reported as a measurement only |
| Deploy the app publicly | - | a public endpoint on 2015 data invites misuse; steps documented instead |
| Train on the full 5.7 M rows | not attempted | one core, 1 GB RAM; the sample is disclosed and the ranking is stable |

## How a decision gets written here

The template is deliberately boring, because a decision that needs three paragraphs to explain is usually
two decisions:

1. **Number.** Next integer, never reused.
2. **Phase.** Which phase it belongs to.
3. **The decision.** One sentence, imperative.
4. **Why.** The reason, with the measurement that supports it.
5. **Alternatives considered.** What else was on the table, and why not.

If a decision is later reversed, the old row stays and a new row says "supersedes #N". That way the
document shows the reasoning, not just the outcome.
