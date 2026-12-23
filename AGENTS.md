# AGENTS.md - Rules for AI agents on this project

## Read first, every session
1. `docs/04_progress.md` - where we are and what is next.
2. `docs/00_project_brief.md` - what we are building and why.
3. `docs/01_requirements.md` - the grading checklist for the current phase.
4. `docs/03_decisions_log.md` - decisions already made (do not re-decide them silently).
5. `docs/02_data_dictionary.md` - column meanings and which columns are forbidden.

## Project in one paragraph
Binary classification on the Kaggle "2015 Flight Delays and Cancellations" dataset: predict
`is_delayed` (arrival 15+ minutes late) from the published schedule only, explain the predictions
with SHAP, and serve them in a Streamlit app for airline operations staff. University team project;
the team must understand every step.

## How we work
- One phase at a time. Do not jump ahead to later phases.
- Plan before code: for any non-trivial step, propose a short plan with reasons and wait for approval.
- Humans decide. For any choice with alternatives (dropping data, imputation, feature removal, model
  choice, threshold, operating rule), present the options, recommend one with a reason, then wait.
- Explain as you go: every notebook section starts with a markdown cell saying what we do and why,
  and ends with a markdown cell interpreting the result in plain language.
- Keep code simple and readable. Reuse `src/` instead of pasting long cells.

## Hard rules (never break)
- Never modify files in `data/raw/`. Write outputs to `data/processed/`.
- Never use a forbidden column as a feature: anything observed on the day (`DEPARTURE_TIME`,
  `DEPARTURE_DELAY`, `TAXI_OUT`, `WHEELS_OFF`, `ELAPSED_TIME`, `AIR_TIME`, `WHEELS_ON`, `TAXI_IN`,
  `ARRIVAL_TIME`, `ARRIVAL_DELAY`), the outcome (`CANCELLED`, `DIVERTED`, `CANCELLATION_REASON`),
  the five delay causes, or the identifiers (`TAIL_NUMBER`, `FLIGHT_NUMBER`). The list lives in
  `src/config.py` and is enforced by `assert_no_forbidden`.
- Fit every learned transform (imputer, encoder, scaler) on training rows only, inside a
  scikit-learn Pipeline.
- The test set is scored once, at the end of Phase 6. Model selection and tuning use cross-validation
  on the training rows.
- Use `RANDOM_STATE` from `src/config.py` everywhere.
- Never invent findings. Every number in a notebook or doc must come from an output you actually
  computed. If you cannot see a plot, describe the numbers behind it instead of guessing.
- Do not call risk scores "probabilities" - calibration was checked and the scores are shifted.
- Do not install new libraries without asking. If one is approved, add it to `requirements.txt`.
- Every heavy fit runs through `scripts/run_jobs.py` so it can be resumed; a single process must
  stay under about two minutes of compute in this environment.

## End of every session (mandatory)
1. Update `docs/04_progress.md`: what was done, what is next, open questions.
2. Add any new decision to `docs/03_decisions_log.md`.
3. Tick completed items in `docs/01_requirements.md`.
4. Add the phase's findings to the matching section of `docs/05_final_report.md`.
5. Handle git (see below).

## Git (agent responsibility)
- At the end of every completed phase or session, after updating the docs:
  1. Run `git status` and show what changed.
  2. `git add .`
  3. `git commit -m "<clear message, e.g. Phase 1: problem and data understanding>"`
  4. `git push`

## Conventions
- Notebooks: `notebooks/NN_name.ipynb`, run top to bottom without errors.
- Figures: `reports/figures/NN_description.png`.
- Model artifacts: `models/flight_delay_pipeline.joblib` + `models/metadata.json`.
- `docs/study/` is human study material; agents do not need to read it at session start and must not
  edit it unless explicitly asked.
- Code, comments and docs in English. When chatting with the team, reply in the language they write in.
