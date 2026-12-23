# Phase Guide - what each phase produces and why

## Global rules (apply to every phase)

1. **Evidence before conclusions.** No finding is written down unless a run in the repository produced
   it.
2. **One phase at a time.** Do not tune a model in Phase 4 or clean data in Phase 6.
3. **Decisions are recorded, not remembered.** Anything that affects data, features, modelling,
   evaluation or the app goes into `docs/03_decisions_log.md` with its reason and the alternatives that
   were rejected.
4. **The forbidden list is code, not documentation.** `src/config.py` plus `assert_no_forbidden`.
5. **The test set is scored once.** Cross-validation on training rows for every choice.
6. **Every fit is a job.** `scripts/run_jobs.py`, one configuration and one fold, appended to a CSV, so
   a session can stop and resume.
7. **Notebooks stay under about a minute.** Anything slower becomes a script with a queue; the notebook
   displays the recorded evidence and verifies the artifact.

## Phase map

| Phase | Notebook / code | Question it answers | Evidence produced |
|---|---|---|---|
| 01 Problem and data understanding | `notebooks/01_*.ipynb` | What is in the data, what is the label, what must never be used? | 5,819,079 x 31 shape, missingness map, 18.61% delayed, forbidden list |
| 02 Data cleaning | `notebooks/02_*.ipynb`, `src/cleaning.py`, `scripts/build_dataset.py` | Which rows are not usable flights? | 5,714,007 rows kept, 105,072 removed with reasons |
| 03 EDA | `notebooks/03_*.ipynb` | What actually drives delay? | 17 figures, 6 findings (hour accumulation first) |
| 04 Preprocessing | `notebooks/04_*.ipynb`, `src/features.py`, `src/pipeline.py` | Which features deserve a place? | 9-variant ablation (90 fits), final 13 features |
| 05 Modelling | `notebooks/05_*.ipynb`, `src/modeling.py`, `scripts/run_jobs.py` | Which algorithm, and how honest is CV? | 11-row comparison table, day-grouped check, XGBoost locked |
| 06 Evaluation | `notebooks/06_*.ipynb`, `scripts/analyze_evaluation.py` | How well does it do on unseen data, and where does it fail? | 4 estimates, threshold curve, calibration, segment errors |
| 07 Explainability | `notebooks/07_*.ipynb`, `src/explain.py` | Why did this flight get this score? | global ranking, 3 local cases, stability check |
| 08 Application | `app/streamlit_app.py`, `tests/test_app.py`, `scripts/build_artifacts.py` | Can staff actually use it? | 2.25 MB artifact, 8/8 checks, launch guide |

## Phase details

### Phase 1 - Problem definition and data understanding
Establishes what a row is, what the label is, and the leakage map. The single most important output is
the forbidden list; the second is the identity "cancelled + diverted = 105,071 = the missing arrival
delays". Notebook 01, decisions #6, #7, #16, #17, #18.

### Phase 2 - Data cleaning
Four fixed rules applied to 5.8 million rows in chunks. Keeps extreme delays and all raw columns; adds
no imputation. Notebook 02 plus `scripts/build_dataset.py`, decisions #9-#15.

### Phase 3 - EDA
Seventeen figures on full-file aggregates and a 100k sample. Six findings, each attached to the decision
it changed: the hour effect (#22), seasonality (#26), day-level shocks (#20, #28), carrier and airport
spread (#26), the weak distance effect, and the delay-cause mix (the app's wording). Notebook 03,
decision #19.

### Phase 4 - Preprocessing and feature engineering
X and y, the persisted split, the `ColumnTransformer`, five engineered features, and a 9-variant x
2-learner x 5-fold ablation (90 fits) that selects `V3_minutes_swap` (13 features, 289 encoded columns).
Notebook 04, decisions #21-#23, #25-#27.

### Phase 5 - Build and train models
Four algorithms, default baselines first, then a randomised search (200 fits) ranked by PR-AUC, then a
day-grouped re-run of the best configuration (55 fits in the final table). XGBoost locked. Notebook 05,
decisions #20, #24, #28, #29.

### Phase 6 - Evaluation, error analysis and reliability
Threshold fixed from day-grouped OOF scores (0.3929) before a single test scoring; four estimates
reported together; calibration table showing the scores are not probabilities; error analysis by hour
band, distance band, airline and month. Notebook 06, decisions #28-#31.

### Phase 7 - Explainable AI
TreeSHAP via `pred_contribs`, aggregated to the 13 features; global ranking led by `day_of_year` and
`dep_minute`; three deterministic local cases including a missed early-morning delay; stability check
(Spearman 0.978); staff-facing grouping into calendar, departure time and arrival time. Notebook 07,
decisions #32-#34.

### Phase 8 - Application and deployment
Artifact + metadata that reproduce the Phase 6 confusion matrix, a Streamlit form with derived
features, five validation/warning paths, a risk score at the fixed threshold and grouped SHAP factors,
eight AppTest checks, and a month-sensitivity measurement. Decisions #35-#37.

## Practical note

If you have one hour before a presentation, read in this order: `docs/study/00_START_HERE.md`, then the
four tables in `docs/phases/00_project_overview.md` (§2, §5, §7, §9), then `docs/defense_notes.md`. If
you have a day, add the phase file for each phase you will be asked about, and open the notebook that
produced each figure you plan to show.

---

## How the phases depend on each other

```
Phase 1 (label + forbidden list)
   -> Phase 2 (rows that can carry the label)
      -> Phase 3 (what drives the label)
         -> Phase 4 (features, split, ablation)
            -> Phase 5 (model choice, validation scheme)
               -> Phase 6 (threshold, test score, errors)
                  -> Phase 7 (explanation of that model)
                     -> Phase 8 (the model in a form a person can use)
```

Every arrow is a real dependency, not a narrative one. Phase 5 cannot start before the split exists
(Phase 2/4); Phase 6 cannot choose a threshold before there are OOF scores (Phase 5); Phase 7 explains
the exact model Phase 5 locked; Phase 8 saves that model. If a later phase changes something earlier, the
earlier phase's evidence must be regenerated - which is why the job runner exists.

## What each phase would cost to redo

| Phase | Redo cost | What has to be regenerated |
|---|---|---|
| 1 | minutes | `full_data_scan.json` (one full pass, ~2 min) |
| 2 | minutes | cleaned file, sample, split, scan |
| 3 | minutes | 17 figures, nothing numeric downstream |
| 4 | ~25 min of fits | `04_feature_ablation.csv` (90 fits) |
| 5 | ~70 min of fits | `05_model_comparison.csv` (200 + 55 fits) |
| 6 | ~10 min | `06_*` evidence (9 fits + analysis) |
| 7 | ~2 min | `07_shap_summary.json`, 6 figures |
| 8 | ~1 min | artifact, tests, sensitivity |

The asymmetry is the reason for the job queue: the two expensive phases write append-only CSVs, so a
redo resumes instead of restarting.

## The order to present the phases in a defense

Do not go 1 to 8. Present in this order:

1. **The question and the constraint** (Phase 1): schedule only, and the file contains the answer three
   ways.
2. **The honest number** (Phases 5-6): 0.3459 grouped, 0.4025 random test, 0.2297 unseen period.
3. **The evidence it is not luck** (Phases 4-5): the ablation, the day-grouped check, the search budget.
4. **The explanation** (Phase 7): the ranking, the reconstruction check, one local case including a miss.
5. **The product** (Phase 8): the app, the five validation paths, 8 tests.
6. **What we would do next** (report §11): multi-year data, weather, calibration if the use case needs
   probabilities.

Phase 2 and 3 are supporting material: mention them, do not lead with them.

## Common mistakes when working on a phase

- Doing EDA on the sample and then quoting the rates as if they were full-file (they are close, but the
  claim must match the source).
- Choosing a threshold before the model is locked, then re-tuning the model.
- Adding a feature "because it looks useful" without re-running the ablation.
- Re-executing a notebook after changing code and forgetting that the saved outputs are now stale.
- Reporting the random-split number alone.
