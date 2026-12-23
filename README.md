# Flight Delay Early Alert

University ML project: predict, from the **published schedule alone**, whether a US domestic flight
will arrive 15 or more minutes late, explain the prediction with SHAP, and serve it in a Streamlit
decision-support app for airline operations staff. Data: Kaggle *2015 Flight Delays and
Cancellations* (US Bureau of Transportation Statistics, public domain), 5,819,079 flights.

**This is a decision-support prototype.** It never rebooks, cancels or penalises a flight
automatically, and no passenger data is entered or stored. Staff make the final decision.

## Project summary
- **Task:** supervised binary classification; primary metric F1 for the delayed class at a fixed
  operating rule, with ROC-AUC and PR-AUC as support.
- **Final model:** XGBoost (selected in Phase 5, see report section 6.5), threshold 0.3929 (Decision #30),
  SHAP explanations via `src/explain.py`.
- **Honest performance:** see [Results](#results). **Do not quote 0.40 alone.**
- **Source of truth:** `docs/04_progress.md`, `docs/03_decisions_log.md`, `docs/01_requirements.md`,
  `docs/05_final_report.md`, `docs/defense_notes.md`.

## Folder structure
- `AGENTS.md` - project rules for agents and humans (read first)
- `docs/` - brief, requirements, data dictionary, decisions, progress, final report, phase guide,
  defense notes, deployment guide, setup brief
- `docs/phases/` - `00_project_overview.md` plus `phase_01.md` ... `phase_08.md` study notes
- `docs/study/` - English study guide for a teammate learning the project from zero; start at
  `docs/study/00_START_HERE.md`
- `data/raw/` - original dataset (never modified; download separately, see `data/README.md`)
- `data/processed/` - locally generated cleaned data, modelling sample, split (git-ignored)
- `notebooks/` - one executed notebook per phase, run in order
- `src/` - reusable code: config, cleaning, features, pipeline, modeling, explain
- `models/` - tracked artifact `flight_delay_pipeline.joblib` (2.25 MB) and `metadata.json`
- `reports/figures/` - saved plots; `reports/04_feature_ablation.csv`,
  `reports/05_model_comparison.csv`, `reports/06_*`, `reports/month_sensitivity.csv`
- `app/` - Streamlit app
- `scripts/` - `build_dataset.py`, `make_queues.py`, `run_jobs.py`, `make_final_queue.py`,
  `aggregate_results.py`, `analyze_evaluation.py`, `build_artifacts.py`, `month_sensitivity.py`
- `tests/` - `test_app.py` (Streamlit `AppTest` checks)

## Setup
Python 3.10 in this project's environment (3.11+ should also work):

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

For a lighter deployment environment use `pip install -r requirements-app.txt` (no notebook
tooling). To rebuild the data artifacts, download the raw files as described in `data/README.md` and
run `python scripts/build_dataset.py`.

## Run the app

```bash
python -m streamlit run app/streamlit_app.py
```

Open the URL Streamlit prints (usually `http://localhost:8501`). The app loads **only** the tracked
model artifact and metadata; it does not need the dataset. The first screen shows a typical flight
(the most common route, its usual departure and arrival times, median block time and distance).

Optional demo URL parameter: `?year=2026` previews the extrapolation warning for a future year.

## Run the app tests

```bash
python tests/test_app.py
```

Eight built-in `streamlit.testing.v1.AppTest` checks: valid input, missing field, unknown category,
same origin and destination, late-evening warning, SHAP section, grouped factor wording, out-of-range
year warning. No extra test library is needed.

## Rebuild the model artifact (optional)

```bash
python scripts/build_artifacts.py
python scripts/month_sensitivity.py
```

The build script refits the locked configuration on the 80,000 training rows, writes
`models/flight_delay_pipeline.joblib` + `models/metadata.json`, and verifies that the reloaded
pipeline reproduces the Phase 6 confusion matrix exactly.

## Results

Four measured F1 numbers for the delayed class, reported together:

| Evidence | F1 | ROC-AUC | Interpretation |
|---|---|---|---|
| Day-grouped 5-fold CV | **0.3459** | 0.6751 | honest within-2015 estimate: unseen operating days |
| Random-split test (20,000 flights) | **0.4025** | 0.6975 | optimistic: every test day also appears in training |
| Nov-Dec period, frozen threshold | **0.2297** | 0.5936 | a period the model never saw |
| Nov-Dec period, re-tuned threshold | **0.3299** | 0.5936 | the same period with an adapted cut |

The Dummy floor is 0.1873 and the tuned Logistic Regression is 0.2980. Realistic performance on a
future period is **0.23-0.33**, not 0.40. See `docs/05_final_report.md` §8 and
`docs/defense_notes.md`. Scores are risk scores, not probabilities (calibration over-predicts by
5-25 points).

## Deployment

**Not deployed.** Local launch is the supported path. `docs/deployment.md` documents the Streamlit
Community Cloud steps and lists exactly what the team must do themselves. No credentials or deploy
command are executed by this repository's automation.

## Project status
Phases 1-8 complete. Notebook order:

1. `01_problem_and_data_understanding.ipynb`
2. `02_data_cleaning.ipynb`
3. `03_eda.ipynb`
4. `04_preprocessing_and_features.ipynb`
5. `05_modeling.ipynb`
6. `06_evaluation.ipynb`
7. `07_explainability.ipynb`

Phase 8 evidence: `app/streamlit_app.py`, `tests/test_app.py`, `scripts/`, `models/`.

## Final submission
- Dataset provenance/licence: `data/README.md` and report §2.
- Workflow, cleaning and feature choices: report §3-§6; `docs/phases/`.
- Baseline/tuned comparison, error analysis, reliability and XAI: report §7-§9.
- Saved model, working app and launch guide: `models/`, `app/`, this README.
- Likely examiner questions: `docs/defense_notes.md`.
