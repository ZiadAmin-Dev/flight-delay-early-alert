# Phase 08 - Application and Deployment (Streamlit)

## 1. In one sentence (with an everyday analogy)
A saved model is a formula in a drawer; the app is the counter where someone can actually use it - like
turning a recipe into a working kitchen with labels on everything.

## 2. Why this phase exists
The project's user is an operations controller who has the timetable in front of them and needs a
number in seconds. That means three things must be true: the model must reload exactly as it was
trained, the interface must accept only what the user really knows at schedule time, and nothing the
user types may crash it.

## 3. Concepts you must understand first
- **Artifact**: the fitted pipeline plus its metadata, saved with joblib so preprocessing travels with
  the model.
- **Feature parity**: the app must build the same 13 features in the same units as training, or the
  score is meaningless.
- **Validation paths**: every way a user can enter something impossible, and what the app says.
- **AppTest**: Streamlit's headless test harness, which runs the app and inspects its widgets.
- **Deployment**: local `streamlit run` is acceptable; Streamlit Cloud steps are documented in
  `docs/deployment.md` but not executed.

## 4. What we actually did, step by step
1. **Built the artifact** with `scripts/build_artifacts.py`: `models/flight_delay_pipeline.joblib`
   (2.25 MB) and `models/metadata.json`.
2. **Verified it reproduces Phase 6**: reloading the artifact and scoring the persisted test rows gives
   the same confusion matrix, [10765, 5513, 1395, 2327].
3. **Wrote the app** (`app/streamlit_app.py`): a form with origin, destination, airline, date, scheduled
   departure, scheduled arrival, block time and distance; defaults come from `metadata.json` so the first
   screen shows a typical flight.
4. **Built the features in the app** from those inputs - the five engineered ones derived, not asked for.
5. **Added validation and warning paths**, each one reachable from the form: a missing required field,
   an unknown category typed through "Other..." (accepted, encoded as all-zero indicators, with a warning),
   origin equal to destination, a block time or distance that is not positive, an arrival time that
   disagrees with departure + block time by more than three hours, a late-evening or night departure, the
   early-morning caveat, and a flight year outside 2015. Errors stop the run; warnings do not.
6. **Showed the result** as a risk score at the fixed threshold 0.3929, a band, and the four grouped
   SHAP factors with their direction.
7. **Wrote 8 AppTest checks** in `tests/test_app.py`; all 8 pass.
8. **Measured sensitivity**: changing the month on five sample flights moves the score by at most
   **0.0443** and by **0.0226** on average (`reports/month_sensitivity.csv`).

## 5. Decisions made in this phase
- **#31** The interface says "risk score" and shows a band, never "probability".
- **#35** `MONTH`, `DAY` and `DAY_OF_WEEK` are derived from a date picker with `date.isoweekday()`, matching
  the dataset convention (1 = Monday), so there is no off-by-one weekday.
- **#36** The app warns about late-evening accumulation, the weak early-morning segment, an arrival time
  inconsistent with departure + block time, and a year outside the training window.
- **#37** The 2.25 MB artifact and `metadata.json` are tracked, eight `AppTest` checks pass, and a
  month-sensitivity script quantifies how far `day_of_year` can move a score.
- **#46** App defaults come from `metadata.json` (a typical training flight), not hard-coded values.
- **#47** The app loads the artifact and metadata only; it never reads the dataset.
- Deployment is documented in `docs/deployment.md` and deliberately not executed.

## 6. Traps and examiner questions
**"What happens if I type an airport that was not in training?"** The encoder uses
`handle_unknown="ignore"`, so it is folded into the infrequent level and the app shows a note that the
route is unseen. No crash, no silent wrong answer.
**"How do you know the app uses the same features as training?"** The metadata lists the exact feature
order and the encodings, and the artifact contains the fitted preprocessor; the app builds a one-row
DataFrame with those column names and nothing else.
**"Could the app disagree with the notebook?"** Only if the artifact were stale, which is why the build
script verifies the confusion matrix after saving.
**"Why not deploy it publicly?"** It was not needed for the deliverable and a public endpoint with a
model trained on 2015 data invites misuse; the steps are documented in `docs/deployment.md` so it can
be done deliberately.
**"The month changes the score by 4 points - is that a bug?"** No, it is the model using
`day_of_year`; the sensitivity table exists precisely so the size of that effect is known.

## 7. Files to study, in reading order
| File | What it is / what to look for | Safe to skim | Time |
|---|---|---|---|
| `app/streamlit_app.py` | The form, the feature builder, the five validation paths | - | 10 min |
| `models/metadata.json` | Feature order, threshold, defaults, metrics | - | 4 min |
| `tests/test_app.py` | The 8 checks and what each one asserts | - | 5 min |
| `scripts/build_artifacts.py` | Save, reload, verify the confusion matrix | - | 4 min |
| `docs/deployment.md` | Streamlit Cloud steps, environment, caveats | - | 4 min |
| `reports/month_sensitivity.csv` | Score range across months for five flights | - | 2 min |

## 8. Hands-on (verified, under 10 minutes)
```bash
python3 tests/test_app.py
python3 - <<'PY'
import joblib, json, pandas as pd
from pathlib import Path
m = json.loads(Path("models/metadata.json").read_text())
print("threshold:", m["threshold"], "| features:", m["features"]["n_total"],
      "| encoded columns:", m["features"]["n_encoded"])
pipe = joblib.load("models/flight_delay_pipeline.joblib")
print("loaded:", type(pipe).__name__, "| artifact size MB:", round(Path("models/flight_delay_pipeline.joblib").stat().st_size/1e6, 2))
PY
```
Expected: 8 checks pass, threshold 0.3929, 13 features and 289 encoded columns, artifact about 2.25 MB.
Read-only.
To run the interface: `streamlit run app/streamlit_app.py`.

## 9. Self-test
1. What two files make up the artifact, and what does each hold?
2. How do you know the artifact reproduces the Phase 6 numbers?
3. Name three validation paths and what the app says in each.
4. Why do the defaults come from metadata instead of the code?
5. What does the app display besides the score?
6. How much does the month change a score, and why does that matter?

## Answers
1. The joblib pipeline (preprocessing + model) and `metadata.json` (feature order, threshold, defaults,
   training metrics).
2. `build_artifacts.py` reloads the saved artifact and recomputes the test confusion matrix, which must
   equal [10765, 5513, 1395, 2327].
3. Unknown airport (accepted as infrequent, with a note), missing field (blocked with a message),
   arrival/departure disagreeing with block time by more than three hours (warning shown).
4. Because "typical" is a property of the training data, so it should change automatically on retraining.
5. The risk band and the four grouped SHAP factors with their direction.
6. At most 0.0443 on the five sampled flights, 0.0226 on average; it shows how strongly `day_of_year`
   drives the score, which is the same caveat the SHAP section states.

## 10. Explain it in 2 minutes
"The app is the only part a user touches, so it has one job: turn a timetable row into a risk score and
explain it. It loads a 2.25 MB artifact - the fitted pipeline plus metadata - and never reads the
dataset. The form asks only for what is knowable at schedule time: route, airline, date, scheduled
times, block time, distance. The five engineered features are derived inside the app, so the model sees
exactly the columns it was trained on. Five validation paths cover what a person can type wrong, and
none of them crash: an unseen airport is folded into the infrequent level with a note. The output is a
risk score at the locked threshold of 0.3929, a band, and the four grouped factors that pushed it up or
down. Eight headless tests pass, the artifact reproduces the Phase 6 confusion matrix exactly, and the
month-sensitivity table shows the score moving by about two points on average when only the date
changes."
