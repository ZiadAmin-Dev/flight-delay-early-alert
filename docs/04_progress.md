# Progress - Flight Delay Early Alert

## Current Phase

**Project COMPLETE - Phase 8 (Application & Deployment) finished.** All seven notebooks are executed
with real outputs and 35 embedded figures, the model artifact and metadata are built and verified
against the Phase 6 confusion matrix, the app passes 8/8 checks, and all documentation is written.
Nothing is pending except the team's own presentation and any deployment they choose to do themselves.

**Next:** final submission audit, rehearse `docs/defense_notes.md`, and decide about deployment.
The completed project is published as a public repository at
`https://github.com/ZiadAmin-Dev/flight-delay-early-alert` (Decision #53).

## Done

**Setup**
- Created the project skeleton: `src/`, `scripts/`, `notebooks/`, `docs/` (+ `phases/`, `study/`),
  `app/`, `tests/`, `models/`, `reports/figures/`, `data/raw/`, `data/processed/`.
- Wrote `AGENTS.md`, `README.md`, `data/README.md`, `requirements.txt`, `requirements-app.txt`,
  `.gitignore`.
- Wrote `src/config.py` with the paths, `RANDOM_STATE = 42`, the target name and the forbidden-column
  list, plus `src/cleaning.py`, `src/features.py`, `src/pipeline.py`, `src/modeling.py`,
  `src/explain.py`, `src/validation.py`.

**Phase 1 - Problem and data understanding**
- Downloaded the dataset (public Kaggle file, no login required) and recorded its provenance and licence
  in `data/README.md`.
- Ran a full-file scan (`scripts/build_dataset.py`) producing `data/processed/full_data_scan.json`:
  5,819,079 rows x 31 columns, 89,884 cancelled, 15,187 diverted, 0 duplicates, 365 days, 14 carriers,
  628 origin and 629 destination airports.
- Established the target (`ARRIVAL_DELAY >= 15`) and the missingness identity (cancelled + diverted =
  105,071 = the missing arrival delays).
- Proved the five delay-cause columns sum exactly to `ARRIVAL_DELAY` on all 1,063,438 delayed flights,
  which makes them leakage (Decision #17).
- Wrote and executed `notebooks/01_problem_and_data_understanding.ipynb` (27 cells, 2 figures).

**Phase 2 - Data cleaning**
- Implemented the four rules in `src/cleaning.py` and applied them to the whole file in
  `scripts/build_dataset.py`: drop 89,884 cancelled, drop 15,187 diverted, drop 0 missing-block-time
  rows (all six were cancelled), drop 1 row with `SCHEDULED_ARRIVAL = 2400`. **5,714,007 rows kept.**
- Wrote `data/processed/flights_clean.csv` (5,714,007 x 32), the stratified 100,000-flight modelling
  sample, and `data/processed/split_indices.csv` (80,000 train / 20,000 test).
- Wrote and executed `notebooks/02_data_cleaning.ipynb` (14 cells, 1 figure): before/after table,
  the rules re-derived on a million-row slice, and a chunked verification of the written file.

**Phase 3 - EDA**
- Computed exact full-file rates by hour, weekday, month, airline, origin and day; stored them in the
  scan JSON.
- Wrote and executed `notebooks/03_eda.ipynb` (37 cells, **17 figures**): delay distribution (linear and
  log), hour/volume, hour boxplot, hour x weekday heatmap, month/weekday, monthly volume, daily series,
  airline rate and volume, top-20 origins, origin volume vs rate, distance bands, block time vs
  distance, delay-cause breakdown (share and by month), correlation matrix, airport frequency and
  rank-size, rare-category counts.
- Six findings, each tied to the decision it changed (Decision #19).

**Phase 4 - Preprocessing and features**
- Wrote `src/features.py` (9 feature-set variants, 5 engineered features, split helper, day grouping,
  `assert_no_forbidden`) and `src/pipeline.py` (`ColumnTransformer` + `Pipeline`, `QuantileClipper` for
  the rejected capping experiment).
- Ran a 9-variant x 2-learner x 5-fold ablation on training rows only: **90 measured fits**
  (`reports/04_feature_ablation.csv`).
- Locked `V3_minutes_swap` (13 features, 289 encoded columns) - Decision #26.
- Wrote and executed `notebooks/04_preprocessing_and_features.ipynb` (28 cells, 1 figure).

**Phase 5 - Modelling**
- Wrote `src/modeling.py` (estimator factories, search spaces, complexity summaries, fold helpers) and
  the resumable job runner `scripts/run_jobs.py` with its queue builders.
- Ran the search: **200 fits** (20 Logistic Regression candidates, 6 Random Forest, 10 XGBoost, 5 folds
  each), ranked by PR-AUC.
- Ran the final comparison table: **55 fits** - 4 baselines, 3 tuned, 4 day-grouped
  (`reports/05_model_comparison.csv`, 11 rows).
- Locked XGBoost (Decision #28) with 600 rounds, depth 7, lr 0.05, `scale_pos_weight=3`,
  `reg_lambda=5`, `min_child_weight=10`, `subsample=0.8`, `colsample_bytree=1.0`.
- Wrote and executed `notebooks/05_modeling.ipynb` (17 cells, 3 figures).

**Phase 6 - Evaluation**
- Ran the day-grouped out-of-fold pass (5 fits), fixed the threshold at **0.3929** from those 80,000
  scores, then scored the test set **once**.
- Ran the unseen-period experiment (train Jan-Oct, score Nov-Dec) and the test predictions for the two
  comparison models.
- Wrote `scripts/analyze_evaluation.py` producing `reports/06_test_metrics.json`,
  `06_threshold_tradeoff.csv`, `06_calibration.csv`, `06_error_by_segment.csv`.
- Wrote and executed `notebooks/06_evaluation.ipynb` (23 cells, 5 figures).

**Phase 7 - Explainability**
- Wrote `src/explain.py`: TreeSHAP via `pred_contribs`, one-hot to feature aggregation, staff-facing
  groups, plain-language phrases, margin reconstruction check.
- Ran the global ranking (800 rows), the early-morning stability check (400 rows) and three
  deterministic local cases; saved `reports/07_shap_summary.json`.
- Wrote and executed `notebooks/07_explainability.ipynb` (18 cells, 6 figures).

**Phase 8 - Application**
- Wrote `scripts/build_artifacts.py`: refits the locked configuration, writes
  `models/flight_delay_pipeline.joblib` (2.25 MB) + `models/metadata.json`, reloads and asserts the
  Phase 6 confusion matrix.
- Wrote `app/streamlit_app.py` (form, derived features, validation, five warnings/captions, score,
  grouped SHAP factors, technical expander) and `tests/test_app.py` (8 AppTest checks, 8/8 passing).
- Wrote `scripts/month_sensitivity.py` -> `reports/month_sensitivity.csv` (mean score range 0.0226, max
  0.0443).
- Wrote `docs/deployment.md` (steps documented, nothing executed).

## Headline numbers (all measured, none estimated)

| Quantity | Value |
|---|---|
| Raw flights / cleaned flights | 5,819,079 / 5,714,007 |
| Delayed share (cleaned) | 18.61% (1,063,438 flights) |
| Modelling sample | 100,000 flights (80,000 train / 20,000 test) |
| Features / encoded columns | 13 / 289 |
| Dummy baseline F1 | 0.1873 |
| Logistic Regression F1 (tuned, stratified) | 0.2980 |
| Random Forest F1 (tuned, stratified) | 0.3478 |
| XGBoost F1 (tuned, stratified) | **0.3704** |
| XGBoost F1 (day-grouped) | **0.3459** |
| XGBoost ROC-AUC / PR-AUC (day-grouped) | 0.6751 / 0.3227 |
| Test F1 at the frozen threshold 0.3929 | 0.4025 (precision 0.2968, recall 0.6252) |
| Test ROC-AUC / PR-AUC | 0.6975 / 0.3554 |
| Test Brier | 0.1729 |
| Unseen period (Nov-Dec) F1, frozen cut | 0.2297 |
| Unseen period F1, cut re-tuned on the period | 0.3299 |
| Same-day overlap between train and test | 100% of test rows |
| Between-day share of delay variance | 0.054 |
| SHAP reconstruction error | 3.31e-06 |
| Month sensitivity (score range) | mean 0.0226, max 0.0443 |
| App checks | 8/8 |
| Notebooks / figures / docs | 7 executed / 35 / 33 files |

## Phase 5 - completed state in detail

### Final measured results (5-fold CV on 80,000 training rows, seed 42)

| Stage | Model | F1 | ROC-AUC | PR-AUC | Mean fit | Notes |
|---|---|---|---|---|---|---|
| baseline | DummyClassifier | 0.1873 | 0.5000 | 0.1861 | 0.3 s | the floor |
| baseline | LogisticRegression | 0.2992 | 0.6382 | 0.2711 | 2.7 s | `C=1.0`, no weights |
| baseline | RandomForest | 0.3392 | 0.6658 | 0.3055 | 16.0 s | 100 trees, library defaults |
| baseline | XGBoost | 0.3610 | 0.6853 | 0.3432 | 11.6 s | library defaults, `hist` |
| tuned | LogisticRegression | 0.2980 | 0.6394 | 0.2718 | 2.8 s | `C=0.0383`, no class weight |
| tuned | RandomForest | 0.3478 | 0.6800 | 0.3308 | 32.1 s | 300 trees, depth 30, `min_samples_leaf=2`, balanced |
| tuned | XGBoost | **0.3704** | **0.6943** | **0.3549** | 31.9 s | 600 rounds, depth 7, lr 0.05, `scale_pos_weight=3` |

Tuning gains: XGBoost +0.9 points, Random Forest +0.9, Logistic Regression -0.1.

### Day-grouped check (Decision #20)

| Model (tuned) | Stratified F1 | Day-grouped F1 | Difference |
|---|---|---|---|
| DummyClassifier | 0.1873 | 0.1870 | -0.0003 |
| LogisticRegression | 0.2980 | 0.2935 | -0.0045 |
| RandomForest | 0.3478 | 0.3272 | -0.0206 |
| XGBoost | 0.3704 | 0.3459 | -0.0242 |

Zero days shared between training and validation in all five folds; validation delay rates 0.355-0.381.

### Selection and the Phase 6 rule

XGBoost is locked (Decision #28): it wins both schemes, is the best calibrated of the three, and needs
600 shallow trees (about 25,500 leaves) instead of 300 depth-30 trees (about 1.6 million leaves).
Decision #28 also fixes the reporting rule: the stratified 0.3704 is never quoted alone; the
day-grouped 0.3459 and the two unseen-period numbers sit next to it.

## Problems hit (do not repeat these)

1. **A 0.5 probability cut is meaningless at 18.6% prevalence.** The first ablation run reported F1
   0.005 for Logistic Regression and 0.08 for the forest, because almost nothing scored above 0.5. Fixed
   by adopting the top-k operating rule (Decision #29) and by fixing the threshold from out-of-fold
   scores in Phase 6 (Decision #30).
2. **A threshold tuned on a model's own training scores is biased for trees.** Their training scores
   saturate near 0 and 1, so the tuned cut lands near 0.5 and held-out F1 collapses. Replaced by the
   top-k rule, which uses training labels only and is identical for every model.
3. **`shap.TreeExplainer` cannot read an xgboost 3.x booster in this environment** (`base_score` stored
   as the string `[4.079273E-1]`). Switched to `pred_contribs=True`, the same TreeSHAP values, with a
   reconstruction check (Decision #32).
4. **One CPU core and 1 GB of memory shape the build.** Every fit is a resumable job
   (`scripts/run_jobs.py`), each command has to finish in about two minutes, and modelling uses a
   100,000-flight sample (Decision #38). The full-file passes live in `scripts/`, not in notebooks.
5. **`SCHEDULED_ARRIVAL` is a local clock time at the destination.** Only 51.4% of rows match departure
   + block time within a minute; the rest differ by the time-zone offset. It is kept as its own input,
   and the app warns when arrival, departure and block time disagree by more than three hours.
6. **The notebooks originally had no embedded figures.** The notebook header set
   `matplotlib.use("Agg")`, so `plt.show()` produced nothing inside the cell and the figures only landed
   in `reports/figures/`. Switching to `%matplotlib inline` and re-executing gave 35 embedded figures.
   Lesson: check for `image/png` outputs, not just for files on disk.

## Next Steps (final submission / defense)

1. Run the final submission audit: every checklist item ticked or explained, no placeholders, tracked
   artifacts, clean-clone reproducibility, no large or sensitive files.
2. ~~Commit and push the completed project; verify the remote is clean.~~ Done (Decision #53).
3. Prepare the presentation from `docs/phases/phase_0*.md` and rehearse `docs/defense_notes.md`
   (20 questions with short answers).
4. **Team-owned action:** decide whether to deploy to Streamlit Community Cloud and follow
   `docs/deployment.md`; no credentials are held by this repository's automation.
5. No further modelling, threshold changes or test-set scoring: the delivered model and metadata are
   final.

## Open Questions

- **Deployment:** local launch is the supported path; the cloud steps are documented but not executed.
  The team decides.
- **Threshold as a business dial:** 0.3929 gives 62.5% recall at 29.7% precision and flags 39.2% of
  flights. A smaller alert budget means a higher cut; the curve is in
  `reports/06_threshold_tradeoff.csv`.
- **Larger modelling sample:** the job runner already supports resuming, so the same code scales to the
  full 4.57 million training rows on a machine with more cores. Nothing else would change.
- **Weather and rolling history:** the two biggest missing signals. Both are legitimate at schedule
  time if lagged properly, and both are listed as future work rather than quietly promised.
- **Retraining cadence:** the unseen-period test shows the threshold should follow the season; a real
  deployment would retrain monthly and re-tune the cut per quarter.

## Session History

- **Setup:** project skeleton, config, forbidden-column list, empty module placeholders, requirements,
  documentation skeleton. No analysis.
- **Phase 1:** full-file scan; shape, missingness, target balance, duplicate check, delay-cause leakage
  proof; notebook 01 executed.
- **Phase 2:** four cleaning rules applied to 5.8 million rows in chunks; cleaned file, modelling
  sample, split and evidence JSON written; notebook 02 executed and the written file verified.
- **Phase 3:** streamed aggregates over all cleaned rows; 17 figures; six findings; notebook 03
  executed.
- **Phase 4:** five engineered features, nine-variant ablation (90 fits), final 13-feature set;
  notebook 04 executed.
- **Phase 5:** 200 search fits + 55 final-table fits, stratified and day-grouped; XGBoost locked;
  notebook 05 executed.
- **Phase 6:** day-grouped OOF threshold 0.3929 fixed before a single test scoring; four estimates;
  calibration; segment error analysis; notebook 06 executed.
- **Phase 7:** TreeSHAP via `pred_contribs`, global ranking, three deterministic local cases, stability
  check; notebook 07 executed.
- **Phase 8:** artifact + metadata built and verified, app written, 8/8 checks, month sensitivity,
  deployment guide; documentation completed.
- **Presentation pass:** all seven notebooks re-executed with `%matplotlib inline` so the figures are
  embedded (35 images, 155 outputs), and the docs expanded to presentation depth.
- **Publication:** initialized git on `main`, created the public GitHub repository
  `ZiadAmin-Dev/flight-delay-early-alert`, and committed 114 tracked files (~6.9 MB): code, docs,
  executed notebooks, figures, evidence reports and the tracked model artifact. The 592 MB raw CSV,
  derived data files and job queues stay git-ignored; no credentials or personal data are tracked.
- **Local app check (Python 3.14):** installed `streamlit` and `xgboost`, pinned `scikit-learn==1.7.2`
  to match the artifact's pickle version (1.9.1 broke `SimpleImputer` at prediction time).
  `python tests/test_app.py` passes 8/8 and `streamlit run app/streamlit_app.py` serves HTTP 200.
  No project files were changed; `data/processed/` CSVs are not needed by the app (Decision #54).
- **Derived data rebuilt on the local machine:** `python scripts/build_dataset.py` completed in
  2,411 s, writing `flights_clean.csv` (5,714,007 rows), `flights_model_sample.csv` (100,000 rows,
  18.61% delayed), `split_indices.csv` (80,000 / 20,000) and refreshing `full_data_scan.json` —
  all matching the documented numbers exactly.
- **Presentation PDF:** `scripts/build_presentation.py` renders a 30-slide 16:9 deck from the phase
  docs to `reports/Flight_Delay_Early_Alert_Presentation.pdf` (1.74 MB, 35/35 figures embedded,
  selectable text, 0 overflow on spot-checked slides) using Microsoft Edge headless — no new
  libraries installed (Decision #55).
- **Cumulative phase PDFs:** `scripts/build_phase_pdfs.py --phase N` builds a series in
  `presentations/` where each phase PDF builds on the previous one from `docs/phases/`.
  the full cumulative series is done (Decision #56): `phase_00_introduction.pdf` (7 slides),
  `phase_01.pdf` (11), `phase_02.pdf` (14), `phase_03.pdf` (22), `phase_04.pdf` (26),
  `phase_05.pdf` (31), `phase_06.pdf` (37), `phase_07.pdf` (43) and `phase_08.pdf` (50).
  Each PDF contains the introduction plus every phase up to N, with that phase's documented
  decisions and "what we deliberately did not do" slides; the final deck embeds all 35/35 figures.
- **Short demo deck:** `scripts/build_short_presentation.py` produced
  `presentations/demo-presentation.pdf` (15 slides, 14 selected figures, 0.78 MB) — a clean,
  minimised Phase 0→8 overview for demonstrating the work without the full detail.
  `presentations/full-presentation.pdf` (the 50-slide cumulative deck) is left untouched.
- **Notebook study PDF:** `scripts/build_notebook_explanation.py` reads the 12 embedded PNGs
  directly from `notebooks/00_complete_project.ipynb` and produces
  `presentations/notebook_explanation.pdf` (21 slides, 0.89 MB) — a section-by-section study guide
  with the notebook's own numbers, including its data-driven correction that the worst day is
  4 January (not 30 December at 43.7%).

---

## Every number in one place

Everything below is a measured value from a run that exists in this repository. If a document quotes a
number that is not here or in `reports/`, one of the two is wrong.

### Data

| Quantity | Value | Source |
|---|---|---|
| Raw rows x columns | 5,819,079 x 31 | `full_data_scan.json: raw` |
| Cancelled / diverted | 89,884 / 15,187 | `cleaning` |
| Removed for invalid `SCHEDULED_ARRIVAL` | 1 | `cleaning.invalid_arrival_time` |
| Kept rows | 5,714,007 | `cleaning.kept_rows` |
| Delayed / on time | 1,063,438 / 4,650,569 | `target` |
| Delay rate | 0.1861 | `target.delayed_rate` |
| Flights over 6 h / 12 h / 24 h late | 6,089 / 868 / 32 | `delay.extreme` |
| Duplicate rows | 0 | `identity_duplicate_rows` |
| Days covered | 365 | `n_dates` |
| Modelling sample | 100,000 (80,000 / 20,000) | `sample` |

### Features

| Quantity | Value | Source |
|---|---|---|
| Candidate feature sets measured | 9 x 2 learners x 5 folds = 90 fits | `04_feature_ablation.csv` |
| Final feature set | `V3_minutes_swap`, 13 features | `05_best_configs.json`, `src/features.py` |
| Encoded columns | 289 | notebook 04 |
| Best ablation F1 (RF) | 0.3429 | `04_feature_ablation.csv` |
| Worst ablation F1 (RF) | 0.2874 | same |
| Cost of dropping `day_of_year` (RF) | 0.3429 -> 0.3148 | same |

### Models (5-fold CV, 80,000 training rows)

| Model | Stratified F1 | Day-grouped F1 | ROC-AUC (strat / grouped) | PR-AUC (strat) |
|---|---|---|---|---|
| Dummy | 0.1873 | 0.1870 | 0.500 / 0.500 | 0.1861 |
| Logistic Regression | 0.2980 | 0.2935 | 0.6394 / 0.6368 | 0.2718 |
| Random Forest | 0.3478 | 0.3272 | 0.6800 / 0.6646 | 0.3308 |
| XGBoost | **0.3704** | **0.3459** | 0.6943 / 0.6751 | 0.3549 |

### Test set (20,000 rows, threshold 0.3929)

| Metric | Value |
|---|---|
| F1 / precision / recall | 0.4025 / 0.2968 / 0.6252 |
| ROC-AUC / PR-AUC / Brier | 0.6975 / 0.3554 / 0.1729 |
| Accuracy | 0.6546 |
| Confusion matrix | [10765, 5513, 1395, 2327] |
| Flagged rate | 39.2% |
| Top-k rule F1 | 0.3783 |

### Other estimates

| Estimate | F1 | ROC-AUC |
|---|---|---|
| Out-of-fold (80,000) | 0.3847 | 0.6751 |
| Random test | 0.4025 | 0.6975 |
| Unseen period (Nov-Dec, 16,281 flights) | 0.2297 | 0.5936 |
| Unseen period, threshold retuned on the period | 0.3299 (at 0.2201) | - |

### Explainability and app

| Quantity | Value |
|---|---|
| SHAP reconstruction max abs error | 3.31e-06 |
| SHAP base value | -0.3504 |
| Top three mean abs SHAP | 0.31148 / 0.29196 / 0.16128 |
| Spearman, global vs early-morning ranking | 0.978 |
| Artifact size | 2.25 MB |
| App tests passing | 8 / 8 |
| Month sensitivity (mean / max) | 0.0226 / 0.0443 |
| Total measured fits | 354 (90 + 200 + 55 + 9) |
| Figures | 35 |
| Notebook outputs / embedded images | 169 / 35 |

---

## What is finished, phase by phase

| Phase | Deliverable | State |
|---|---|---|
| 1 | Problem, users, label, leakage map, forbidden list in code | done |
| 2 | Four cleaning rules, cleaned file, split, full-data scan | done |
| 3 | 17 figures, six findings, each tied to a decision | done |
| 4 | 13 features, 289 columns, 90-fit ablation, pipeline | done |
| 5 | 11-row comparison, day-grouped check, locked configuration | done |
| 6 | Threshold, one test scoring, four estimates, calibration, segments | done |
| 7 | SHAP ranking, three local cases, stability check | done |
| 8 | Artifact, app, 8 tests, month sensitivity, deployment doc | done |
| - | Docs: brief, requirements, dictionary, decisions, progress, report, 8 phase files, 14 study files | done |
| - | Notebooks 01-07 executed with embedded figures | done |

## What is not done, and why

| Item | Why not |
|---|---|
| Full-data training (5.7 M rows) | One core and 1 GB of RAM: a single XGBoost fit on the full file would take hours and could not be tuned. Recorded as Decision #38; every descriptive number still uses the full file. |
| Probability calibration | Deliberately not fitted (Decision #42): it would hide the drift the unseen-period test exposes. The output is labelled a risk score. |
| Multi-year validation | The dataset is 2015 only. This is the project's largest limitation and is stated in the report's limitations section. |
| Live deployment | Documented in `docs/deployment.md`, not executed (Decision #37): a public endpoint on 2015 data invites misuse. |
| Weather or aircraft-rotation features | Not in the dataset. Their absence is the main reason the ceiling is around 0.70 ROC-AUC. |
| Cancellation prediction | A different target; would need its own label and threshold. Noted as future work. |

## Reproducing the numbers from a clean checkout

```bash
pip install -r requirements.txt
# put flights.csv, airlines.csv, airports.csv in data/raw/
python3 scripts/build_dataset.py          # ~2 min, writes cleaned file + sample + split + scan
python3 scripts/make_queues.py            # writes the ablation and tuning queues
python3 scripts/run_jobs.py --queue reports/_queue_ablation.json --results reports/_jobs_ablation.csv
python3 scripts/run_jobs.py --queue reports/_queue_tuned.json --results reports/_jobs_tuned.csv
python3 scripts/make_final_queue.py && python3 scripts/run_jobs.py \
    --queue reports/_queue_final.json --results reports/_jobs_final.csv
python3 scripts/aggregate_results.py      # 04_feature_ablation.csv, 05_model_comparison.csv
python3 scripts/run_jobs.py --queue reports/_queue_phase6.json --results reports/_jobs_phase6.csv
python3 scripts/analyze_evaluation.py     # 06_* evidence
python3 scripts/build_artifacts.py        # artifact + verification
python3 scripts/month_sensitivity.py
python3 tests/test_app.py                 # 8 checks
```
The job runner is resumable: it skips rows already present in the results file, so a stopped session
costs nothing but time.

## Build environment and the constraints it imposed

The whole project was built on one CPU core with about 1 GB of available memory, in sessions that could be
interrupted. That single constraint explains most of the unusual parts of the repository:

- **chunked reads** instead of loading 592 MB (`chunksize=500_000`),
- **a job queue** instead of `RandomizedSearchCV` in one process,
- **a 100,000-flight modelling sample** instead of the full file,
- **notebooks that display recorded evidence** instead of recomputing 354 fits,
- **every fit as a row in a CSV**, so a lost session loses at most one fit.

None of these are shortcuts in the analysis; they are engineering responses to the environment, and they
are all stated openly in the report.

## Risk register (what could still be wrong)

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| A number in a document drifts from the run | medium | a defense question we cannot answer | every number is traceable to a `reports/` file; the tables above are the index |
| `day_of_year` overfits 2015 | high (it does, partly) | optimistic expectations | unseen-period test reported at 0.2297 next to every optimistic number |
| Sample-based model behaves differently on full data | low-medium | model choice could shift | ablation and comparison are all on the same sample; the ranking is stable across folds |
| Reader treats the score as a probability | medium | wrong operational decisions | calibration table, "risk score" wording, bands in the app |
| Notebook outputs go stale after a code change | medium | notebook disagrees with the docs | notebooks are re-executed after every change; the last pass was 169 outputs, 0 errors |
