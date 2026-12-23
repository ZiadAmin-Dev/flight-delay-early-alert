# Requirements Checklist - Flight Delay Early Alert

Course project requirements (8 phases). Items are ticked only when the evidence exists in
notebooks, docs or code.

**Phase -> evidence**
- Phase 01 -> `notebooks/01_problem_and_data_understanding.ipynb`
- Phase 02 -> `notebooks/02_data_cleaning.ipynb` + `scripts/build_dataset.py`
- Phase 03 -> `notebooks/03_eda.ipynb`
- Phase 04 -> `notebooks/04_preprocessing_and_features.ipynb` + `src/features.py`
- Phase 05 -> `notebooks/05_modeling.ipynb` + `reports/05_model_comparison.csv`
- Phase 06 -> `notebooks/06_evaluation.ipynb` + `reports/06_*`
- Phase 07 -> `notebooks/07_explainability.ipynb` + `src/explain.py`
- Phase 08 -> `app/streamlit_app.py` + `tests/test_app.py` + `models/`

## Phase 01 - Problem Definition and Data Understanding
- [x] State the problem, users and why ML is useful (`docs/00_project_brief.md`).
- [x] Objectives, expected output and measurable success criteria.
- [x] Dataset source, licence, collection method and limitations (`data/README.md`, report §2).
- [x] Load the data, inspect records, report shape and dtypes (notebook 01).
- [x] Review columns, statistics and unique counts.
- [x] Task type, target definition and meaningful inputs (Decision #6, #7).
- [x] Target balance: 18.61% delayed of 5,714,007 arriving flights.
- [x] Flag identifiers and leakage risks (Decision #17, #18).
- [x] Explain who benefits and how the app is used.

## Phase 02 - Data Cleaning
- [x] Missing values found and justified: arrival delay missing for 105,071 non-arriving flights;
      block time missing on 6 cancelled flights; tail number missing on 14,721.
- [x] Duplicates: 0 exact duplicates and 0 repeated flight identities (Decision #16).
- [x] Invalid values: one `SCHEDULED_ARRIVAL = 2400` row removed (Decision #12).
- [x] Outliers: extreme arrival delays examined and kept (Decision #13).
- [x] Before/after evidence with exact counts (notebook 02, `data/processed/full_data_scan.json`).
- [x] Cleaning implemented once in `src/cleaning.py` and applied by `scripts/build_dataset.py`.

## Phase 03 - Exploratory Data Analysis
- [x] **A. Univariate:** delay distribution, delay rate by hour, month, weekday, airport volume.
- [x] **B. Bivariate:** rate by airline, origin volume vs rate, distance bands, correlation matrix.
- [x] **C. Multivariate and quality:** day-level variation, heavy-tailed airport frequencies,
      delay-cause decomposition.
- [x] **D. Insights:** six evidence-based findings, each tied to a feature or validation decision.

## Phase 04 - Data Preprocessing
- [x] X and y defined; stratified 80/20 split persisted to `data/processed/split_indices.csv`.
- [x] Learned transforms inside `Pipeline`/`ColumnTransformer`, fitted on training rows only.
- [x] Five engineered schedule features (Decision #22), each verified deterministic.
- [x] Nine-variant ablation with two learners, training rows only (Decision #21).
- [x] Final feature set chosen by measurement: `V3_minutes_swap`, 13 features (Decision #26).
- [x] Class imbalance addressed in Phase 5 (`scale_pos_weight`), not frozen into preprocessing.

## Phase 05 - Build and Train Models
> Status: complete. 4 algorithms, 5-fold StratifiedKFold plus 5-fold GroupKFold by day.
> `reports/05_model_comparison.csv` holds 11 rows; the search log holds 200 measured fits.
- [x] Three meaningfully different algorithms implemented: Logistic Regression, Random Forest,
      XGBoost (plus DummyClassifier as the floor).
- [x] Same features and pipeline structure for a fair comparison.
- [x] Default baselines before tuning.
- [x] Validation scores, runtime and model complexity recorded per fold.
- [x] Randomised search on training rows only, ranked by PR-AUC (Decision #24).
- [x] Default vs tuned compared; XGBoost selected (Decision #28).

## Phase 06 - Model Evaluation, Error Analysis and Reliability
> Status: complete. Threshold fixed from day-grouped OOF scores (Decision #30) before the test set
> was scored once.
- [x] Accuracy, precision, recall, F1, ROC-AUC, PR-AUC, confusion matrix.
- [x] Error analysis by departure hour, distance band, airline and month.
- [x] Reliability: calibration table and diagram; scores labelled risk scores (Decision #31).
- [x] Three estimates reported side by side, plus a fourth with a re-tuned threshold (Decision #28).

## Phase 07 - Explainable AI
> Status: complete. 800-row global sample, three deterministic local cases, segment stability check.
- [x] SHAP values computed with TreeSHAP (`pred_contribs`), aggregated to the 13 features.
- [x] Global behaviour: bar chart and grouped beeswarm.
- [x] Local behaviour: three waterfall plots, including a missed early-morning delay.
- [x] Plain-language factors, association-not-causation wording, bias and limitations.

## Phase 08 - Application and Deployment
> Status: complete. `models/flight_delay_pipeline.joblib` (2.25 MB) + `metadata.json`, 8/8 AppTest
> checks, local launch guide; online deployment documented but not executed.
- [x] Pipeline + metadata saved and reloaded, reproducing the Phase 6 confusion matrix exactly.
- [x] Streamlit form for the published schedule.
- [x] Validation: required fields, unknown categories, same origin/destination, inconsistent times.
- [x] Same feature schema as training, derived with the same code.
- [x] Risk score, threshold flag and SHAP factors for the flight.
- [x] Output labelled a risk score, never a probability.

## Final submission
- [x] Organised source, dataset provenance, pinned dependencies.
- [x] Written workflow: objectives, EDA, cleaning and feature choices.
- [x] Baseline/tuned comparison, error analysis, reliability and XAI findings.
- [x] Saved model, working app, launch guide and a built-in demo form.

---

## Cross-cutting requirements

| Requirement | Where it is satisfied | Evidence |
|---|---|---|
| Reproducibility: same rows, same seed, same scores | `RANDOM_STATE = 42`, persisted split, job runner | `data/processed/split_indices.csv`, `reports/_jobs_*.csv` |
| No leakage of the outcome into features | `FORBIDDEN_COLUMNS` + `assert_no_forbidden` | notebook 04 demonstrates the rejection |
| Test set used once | threshold fixed from OOF scores before scoring | `reports/06_test_metrics.json: oof.threshold` |
| Every number traceable to a run | `reports/` evidence files | `docs/04_progress.md` "Every number in one place" |
| Documentation of decisions with alternatives | 39+ numbered decisions | `docs/03_decisions_log.md` |
| Working application | Streamlit app + 8 AppTest checks | `app/streamlit_app.py`, `tests/test_app.py` |
| Honest reporting of limitations | limitations in report §11, unseen-period estimate everywhere | `docs/05_final_report.md` |
| Clean repository hygiene | raw and derived data git-ignored, one script per artifact | `.gitignore`, `data/README.md` |

## What the grader will look for, and where it is

1. **A clear problem statement with users** - `docs/00_project_brief.md` §1-2.
2. **A label definition with a justification** - brief §3, decisions #6.
3. **Data provenance and licence** - `data/README.md`.
4. **Evidence of cleaning rather than assertion** - `reports/figures/02_cleaning_removed.png`,
   `full_data_scan.json`.
5. **EDA that changes decisions** - `docs/phases/phase_03.md`, six findings each with a decision number.
6. **A preprocessing pipeline that cannot leak** - `src/pipeline.py`, notebook 04.
7. **At least three algorithms compared fairly** - `reports/05_model_comparison.csv`.
8. **A tuning budget that is stated, not implied** - 200 fits, 66-67 candidates per model.
9. **Evaluation beyond accuracy, with a confusion matrix** - `reports/06_test_metrics.json`.
10. **Error analysis by segment** - `reports/06_error_by_segment.csv`.
11. **Explainability with a verification step** - `reports/07_shap_summary.json`.
12. **A working interface** - `streamlit run app/streamlit_app.py`, 8 tests.

## Honest gaps against the checklist

- **No multi-year validation.** The dataset is 2015 only, so "does this hold next year?" cannot be
  answered from this data. Stated in the report's limitations.
- **Modelling on a 100,000-flight sample**, not the full 5.7 M, because of the build environment
  (Decision #38). Every descriptive number uses the full file.
- **No probability calibration** (Decision #42): the output is a risk score, and the calibration table is
  reported as evidence rather than corrected.
- **Deployment documented, not executed** (Decision #37).
