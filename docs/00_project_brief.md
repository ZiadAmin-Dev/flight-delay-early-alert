# Project Brief - Flight Delay Early Alert

## Problem
Late arrivals cascade. A delayed aircraft flies its next rotation late, crews run out of duty
time, and passengers miss connections. If operations staff know **at schedule time** which flights
are likely to arrive 15+ minutes late, they can act early: hold a connection, pre-assign a spare
aircraft, warn ground staff, or tell passengers before they leave home.

## Users
Airline operations control and airport ground staff, working from the published schedule.

## Why ML is useful
Delay risk depends on interacting factors: the time of day (delay accumulates through the
operating day), the season, the carrier, the airport, and the route. A model can learn those
interactions from a year of operations and produce a consistent risk score for every scheduled
flight. Hand-written rules ("flights after 18:00 are risky") capture one dimension and miss the
combinations.

## Objectives
- Build a supervised binary classifier that predicts `is_delayed` (arrival 15+ minutes late) from
  schedule information only.
- Produce a risk score and a plain-language explanation of the main factors for each flight.
- Ship a Streamlit prototype operations staff can use.
- Keep every step reproducible and explainable, so each team member can defend it.

## Expected output
- A trained scikit-learn pipeline (preprocessing + model) saved as an artifact with metadata.
- Per-flight output: risk score, a flag at a fixed threshold, and SHAP-based factors.
- Evaluation evidence: cross-validation, a day-grouped check, an unseen-period test, calibration,
  error analysis by segment, and SHAP.

## Success criteria
- Clearly beat a trivial baseline (`DummyClassifier`, F1 0.187) and a linear baseline
  (`LogisticRegression`, F1 0.298).
- Primary metric: **F1 for the delayed class** at a fixed operating rule, with ROC-AUC and PR-AUC
  as support.
- Explanations make operational sense (time of day first, then calendar and route).
- The app validates input and shows a score plus explanation without crashing.

## Scope and limitations
- **Decision support only.** The app does not rebook, cancel or penalise anything automatically.
- **Data scope:** US domestic flights in 2015 (5,819,079 scheduled flights, 31 columns), the
  public BTS on-time performance file published on Kaggle.
- **Modelling sample:** the 100,000-flight stratified sample explained in Decision #38 (compute
  budget). Cleaning and EDA use all 5.7 million cleaned rows.
- **Known blind spots:** no weather, no aircraft rotation, no crew, no booking data. Early-morning
  delays are structurally hard because no delay has accumulated yet.
- **No leakage:** only information available when the schedule is published may be used.
