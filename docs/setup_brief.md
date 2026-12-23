# Project Setup Brief - Flight Delay Early Alert

This is the document you would hand to a new teammate (or a new agent) so they can pick the project up
without re-deriving anything: what it is, what the rules are, what already exists, how to run it, and
what "done" looks like.

---

## 1. Who we are and how we work

- University ML course project, team of students, eight phases.
- The team must understand every step: no black-box pipeline, no unexplained number.
- One phase at a time. Each phase has a notebook, evidence files, a decision log entry and a section in
  the final report.
- Plan before code. For any choice with alternatives (drop or keep rows, impute or not, which features,
  which model, which threshold, which operating rule) the options are written down, one is recommended
  with a reason, and the team approves it. The approval is recorded in `docs/03_decisions_log.md`.
- Explain as you go: every notebook section opens with a markdown cell saying what we do and why, and
  closes with a plain-language interpretation of the result.

## 2. The project

**Question.** From the published schedule alone, will a US domestic flight arrive 15 or more minutes
late?

**Label.** `is_delayed = ARRIVAL_DELAY >= 15` (the BTS/industry definition).

**Users.** Airline operations control and airport ground staff.

**Deliverable.** A tuned XGBoost classifier (13 schedule features), a SHAP explanation per flight, a
Streamlit decision-support app, and full documentation of every choice.

**What it is not.** Not a probability (calibration over-predicts by 5-25 points), not a rebooking
engine, not a claim about any year other than 2015.

## 3. The dataset

| Property | Value |
|---|---|
| Source | Kaggle `usdot/flight-delays` (US Bureau of Transportation Statistics, public domain) |
| Raw files | `flights.csv` 592 MB / 5,819,079 x 31, `airlines.csv` (14), `airports.csv` (322) |
| Period | 1 January - 31 December 2015, 365 days, US domestic |
| After cleaning | 5,714,007 flights, 18.61% delayed |
| Modelling sample | 100,000 flights, stratified (80,000 train / 20,000 test) |

### 3.1 Leakage: the most important risk in this project

The file contains the answer three times:

1. `ARRIVAL_DELAY` - the label's own source.
2. `ARRIVAL_TIME` - the observed outcome, and everything that leads to it (`DEPARTURE_TIME`,
   `DEPARTURE_DELAY`, `TAXI_OUT`, `WHEELS_OFF`, `ELAPSED_TIME`, `AIR_TIME`, `WHEELS_ON`, `TAXI_IN`).
3. The five delay-cause columns (`AIRLINE_DELAY`, `LATE_AIRCRAFT_DELAY`, `AIR_SYSTEM_DELAY`,
   `WEATHER_DELAY`, `SECURITY_DELAY`), which **sum exactly to `ARRIVAL_DELAY` on all 1,063,438 delayed
   flights** - verified on the full file, not a sample.

Two more columns are forbidden for timing and identity reasons: `TAIL_NUMBER` (the aircraft is assigned
close to the day; 14,721 flights have none at schedule time) and `FLIGHT_NUMBER` (7,190 distinct values
with no transferable meaning).

The forbidden list lives in `src/config.py: FORBIDDEN_COLUMNS` and is enforced by
`src/features.py: assert_no_forbidden`, which the Phase 4 notebook demonstrates by trying to use
`ARRIVAL_DELAY` as a feature and showing the rejection.

### 3.2 Known data-quality issues (found in Phase 1, handled in Phase 2)

| Issue | Count | Handling |
|---|---|---|
| Cancelled flights (no arrival delay) | 89,884 | dropped (Decision #9) |
| Diverted flights (no scheduled-arrival outcome) | 15,187 | dropped (Decision #10) |
| Missing `SCHEDULED_TIME` | 6 | all six cancelled, already dropped (Decision #11) |
| `SCHEDULED_ARRIVAL = 2400` (invalid clock) | 1 after cleaning | dropped (Decision #12) |
| Missing `TAIL_NUMBER` | 14,721 | column forbidden anyway |
| Extreme arrival delays | 868 > 12 h, 32 > 24 h | kept (Decision #13) |
| Duplicate rows | 0 | no protocol needed (Decision #16) |
| Class imbalance | 18.61% positive | handled by `scale_pos_weight` in Phase 5 |

### 3.3 One subtlety worth knowing before you touch the data

`SCHEDULED_DEPARTURE` and `SCHEDULED_ARRIVAL` are `HHMM` integers in **local** time, and the arrival is
local at the **destination**. So `SCHEDULED_ARRIVAL` is not departure + block time: only 51.4% of rows
match within a minute, and the rest differ by the time-zone offset. That is why `arrival_minute` is a
genuine feature and why the app warns when arrival, departure and block time disagree by more than
three hours.

## 4. Course requirements (the grading checklist)

The full, ticked checklist is `docs/01_requirements.md`. In short, each phase must produce:

**Phase 1 - Problem definition and data understanding.** Problem, users, why ML, objectives, success
criteria, dataset provenance and licence, shape and dtypes, column review, target definition and
balance, leakage and identifier flags, who benefits.

**Phase 2 - Data cleaning.** Missing values found and justified, duplicates checked, invalid values
corrected, outliers detected and a decision made, before/after evidence.

**Phase 3 - EDA.** Univariate, bivariate, multivariate/quality, and at least three evidence-based
insights that are tied to later decisions.

**Phase 4 - Preprocessing.** X and y, a stratified split, learned transforms inside a pipeline, new
features justified, an ablation that compares feature sets, imbalance addressed without leaking.

**Phase 5 - Modelling.** Three meaningfully different algorithms, same features and folds, default
baselines before tuning, validation scores plus runtime and complexity, cross-validation on training
rows, a documented tuning budget, default vs tuned comparison, a justified selection.

**Phase 6 - Evaluation.** Accuracy/precision/recall/F1/ROC-AUC/PR-AUC/confusion matrix, error analysis
by segment, a reliability check (calibration), and the test set used once at the end.

**Phase 7 - XAI.** SHAP for the tree model, global behaviour, local behaviour for 2-3 flights including
an error, plain-language explanation, comparison with domain knowledge, bias and limitations.

**Phase 8 - Application.** Saved pipeline + metadata, a Streamlit interface for the use case,
validation that never crashes, the same feature schema as training, a risk score with explanation, and
a deployment story (local launch is acceptable).

## 5. Folder structure

```
flight-delay-early-alert/
├── AGENTS.md                  rules for agents and humans
├── README.md                  what it is, how to run it, results table
├── requirements.txt           pinned analysis environment
├── requirements-app.txt       lighter app-only set
├── .gitignore                 raw data and derived files excluded
├── data/
│   ├── raw/                   flights.csv, airlines.csv, airports.csv (never modified)
│   ├── processed/             cleaned file, modelling sample, split, full-data scan (git-ignored)
│   └── README.md              provenance, licence, download steps, handling rules
├── docs/
│   ├── 00_project_brief.md    problem, users, objectives, scope
│   ├── 01_requirements.md     the ticked grading checklist
│   ├── 02_data_dictionary.md  all 31 columns + engineered features + statuses
│   ├── 03_decisions_log.md    39 numbered decisions with reasons and rejected alternatives
│   ├── 04_progress.md         current state, headline numbers, problems hit, open questions
│   ├── 05_final_report.md     the report, sections 1-13
│   ├── 06_phase_guide.md      the phase map
│   ├── defense_notes.md       20 examiner questions with short answers
│   ├── deployment.md          Streamlit Cloud steps (documented, not executed)
│   ├── setup_brief.md         this file
│   ├── phases/                00 overview + one file per phase (presentation notes)
│   └── study/                 learning guide: start here, glossary, figures, per-phase study, exam prep
├── notebooks/                 01-07, executed, figures embedded
├── src/
│   ├── config.py              paths, RANDOM_STATE, TARGET, FORBIDDEN_COLUMNS
│   ├── cleaning.py            the four cleaning rules + chunk dtypes
│   ├── features.py            9 feature sets, 5 engineered features, split, day groups, guards
│   ├── pipeline.py            ColumnTransformer + Pipeline builders
│   ├── modeling.py            estimator factories, search spaces, complexity, fold helpers
│   ├── explain.py             TreeSHAP, aggregation, staff-facing groups, plain phrases
│   └── validation.py          pointer only: validation lives in the app
├── scripts/                   build_dataset, make_queues, run_jobs, make_final_queue,
│                              aggregate_results, analyze_evaluation, build_artifacts, month_sensitivity
├── app/streamlit_app.py
├── tests/test_app.py          8 AppTest checks
├── models/                    flight_delay_pipeline.joblib + metadata.json
└── reports/                   35 figures, 04/05 evidence CSVs, 06_* tables, 07_shap_summary.json
```

## 6. Technical decisions already made (defaults you should not silently change)

| Area | Default | Why |
|---|---|---|
| Seed | `RANDOM_STATE = 42` everywhere | reproducibility across phases |
| Split | stratified 80/20, indices persisted | same rows in every phase |
| Validation | 5-fold StratifiedKFold **and** 5-fold GroupKFold by day | days differ sevenfold |
| Operating rule | flag the top 18.61% of held-out flights | a 0.5 cut is useless at this prevalence |
| Threshold | 0.3929 from day-grouped OOF scores | training-only, fixed before the test |
| Encoding | one-hot, `handle_unknown="ignore"`, `min_frequency=0.001` | keeps 289 columns, handles unseen |
| Scaling | `StandardScaler` only for Logistic Regression | the linear solver needs it; trees do not |
| Imbalance | `scale_pos_weight` searched (1 / 4.37 / 3) | measured, not assumed |
| Model | tuned XGBoost, 600 rounds, depth 7, lr 0.05 | best in both schemes, smallest artifact |
| Output label | "risk score", never "probability" | calibration over-predicts |
| Modelling data | 100,000-flight stratified sample | one core, 1 GB RAM (Decision #38) |

## 7. Order of operations (what was actually run)

1. `python scripts/build_dataset.py` - cleans 5.8 M rows in chunks, writes the cleaned file, the
   modelling sample, the split and the full-data evidence JSON (~2 minutes).
2. `python scripts/make_queues.py` - writes `_queue_ablation.json` (90 fits) and `_queue_tuned.json`
   (200 fits).
3. `python scripts/run_jobs.py --queue ... --results ...` repeatedly until each queue is empty. Each
   call runs as many fits as fit in a time budget and appends results per fold, so nothing is lost if a
   session stops.
4. `python scripts/make_final_queue.py` then `run_jobs.py` for `_queue_final.json` (55 fits: 4
   baselines, 3 tuned, 4 day-grouped).
5. `python scripts/aggregate_results.py` - writes `reports/04_feature_ablation.csv` and
   `reports/05_model_comparison.csv`.
6. `python scripts/run_jobs.py` for `_queue_phase6.json` (5 OOF fits + test predictions + unseen-period
   predictions), then `python scripts/analyze_evaluation.py` for `reports/06_*`.
7. `python scripts/build_artifacts.py` (artifact + verification), `python scripts/month_sensitivity.py`.
8. Notebooks 01-07 in order, then `python tests/test_app.py`.

## 8. Conventions

- **Notebooks** `notebooks/NN_name.ipynb`, executed top to bottom, no errors, figures embedded (the
  header uses `%matplotlib inline`; never set `matplotlib.use("Agg")`, or `plt.show()` will produce
  nothing inside the notebook).
- **Figures** `reports/figures/NN_description.png`, numbered by phase.
- **Evidence tables** `reports/0N_description.csv`; machine-readable summaries as JSON.
- **Jobs** every fit is a job (`scripts/run_jobs.py`), one configuration and one fold, appended to
  `reports/_jobs_*.csv`. Never run a long search inline.
- **Documents** English; when chatting with the team, reply in the language they write in.
- **Numbers** every number in a document must come from a run that exists in the repository.

## 9. What a new agent should read first

1. `docs/04_progress.md` - where the project stands.
2. `docs/00_project_brief.md` - what it is and why.
3. `docs/01_requirements.md` - the checklist for the phase being worked on.
4. `docs/03_decisions_log.md` - what has already been decided (do not re-decide silently).
5. `docs/02_data_dictionary.md` - column meanings and statuses.

## 10. Definition of done

- All eight phases have a ticked checklist, an executed notebook (where applicable), evidence files and
  a report section.
- `reports/05_model_comparison.csv` holds every model that was compared, with per-fold means and
  standard deviations.
- `models/` holds an artifact that reloads and reproduces the Phase 6 confusion matrix.
- `tests/test_app.py` passes 8/8.
- No placeholders anywhere; every claim traceable to a number in the repository.
- The team can explain every decision in `docs/03_decisions_log.md` without reading the code.

## 11. The commands, exactly as run

```bash
# environment
pip install -r requirements.txt

# 1. data: one full pass over the 592 MB raw file (~2 minutes)
python3 scripts/build_dataset.py

# 2. queues for the measured runs (90 ablation fits, 200 tuning fits)
python3 scripts/make_queues.py

# 3. run them in budgeted, resumable slices (repeat until each queue is empty)
python3 scripts/run_jobs.py --queue reports/_queue_ablation.json --results reports/_jobs_ablation.csv
python3 scripts/run_jobs.py --queue reports/_queue_tuned.json    --results reports/_jobs_tuned.csv

# 4. the final comparison table (baselines, tuned, day-grouped)
python3 scripts/make_final_queue.py
python3 scripts/run_jobs.py --queue reports/_queue_final.json --results reports/_jobs_final.csv
python3 scripts/aggregate_results.py

# 5. evaluation evidence (OOF, test, unseen period)
python3 scripts/run_jobs.py --queue reports/_queue_phase6.json --results reports/_jobs_phase6.csv
python3 scripts/analyze_evaluation.py

# 6. artifacts, sensitivity, tests
python3 scripts/build_artifacts.py
python3 scripts/month_sensitivity.py
python3 tests/test_app.py

# 7. the interface
streamlit run app/streamlit_app.py
```

`run_jobs.py` appends one row per fold to the results file and skips any job already recorded, so it can
be stopped at any time and restarted. That is the only reason 354 fits were possible in interrupted
sessions.

## 12. Environment and constraints

| Constraint | Consequence in the repository |
|---|---|
| One CPU core | fits are seconds to a minute each; no parallel search |
| ~1 GB RAM | 592 MB CSV never loaded whole; chunked reads; 100k modelling sample |
| Interruptible sessions | every fit is a job row in `reports/_jobs_*.csv` |
| Python 3, pandas, scikit-learn, xgboost, streamlit, nbformat/nbclient | pinned in `requirements.txt`; the app has a lighter `requirements-app.txt` |
| No GPU | TreeSHAP via `pred_contribs`, no deep models |

## 13. Common failure modes, and the fix

| Symptom | Cause | Fix |
|---|---|---|
| `plt.show()` produces nothing inside a notebook | `matplotlib.use("Agg")` was set | use `%matplotlib inline` (Decision #49) |
| `MemoryError` while reading the raw file | whole-file `read_csv` | `chunksize=500_000` |
| `FLIGHT_NUMBER` reads as a different dtype per chunk | no dtype map | `RAW_DTYPES` from `src/cleaning.py` |
| A model scores suspiciously high | a forbidden column got in | `assert_no_forbidden` in `src/features.py` |
| `Unknown category` at prediction time | encoder without `handle_unknown` | `handle_unknown="ignore"` |
| The app's score disagrees with the notebook | stale artifact | re-run `scripts/build_artifacts.py`, which verifies the confusion matrix |
| A job queue stops halfway | session timeout | re-run the same command; recorded jobs are skipped |

## 14. What a reviewer should check first

1. `docs/01_requirements.md` - is every grading requirement ticked with evidence?
2. `reports/05_model_comparison.csv` - does every model appear in both validation schemes?
3. `reports/06_test_metrics.json` - are the four estimates consistent with the report's claims?
4. `src/features.py` - is the forbidden list actually enforced?
5. `tests/test_app.py` - do the 8 checks pass on a clean checkout?
6. `docs/03_decisions_log.md` - can every unusual choice be traced to a reason and a rejected
   alternative?
