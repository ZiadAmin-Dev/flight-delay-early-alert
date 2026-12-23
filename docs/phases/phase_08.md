# Phase 8 - Application & Deployment

**App:** `app/streamlit_app.py`
**Tests:** `tests/test_app.py` (8 AppTest checks, 8/8 passing)
**Artifact:** `models/flight_delay_pipeline.joblib` (2.25 MB) + `models/metadata.json`
**Scripts:** `scripts/build_artifacts.py`, `scripts/month_sensitivity.py`
**Decisions logged:** #35, #36, #37

## 1. What this phase is for

Everything before this phase produced evidence. This phase produces **something an operations
controller can use in ten seconds** - and, just as importantly, something that refuses to be misused.

Three requirements shaped it:

1. **The app must not need the dataset.** It loads the saved pipeline and a metadata JSON, nothing
   else, so it can run anywhere without 592 MB of CSV.
2. **The app must derive features exactly as training did.** It imports `add_engineered_features` and
   `schedule_parts` from `src/features.py`; there is no second implementation to drift.
3. **The app must show the model's blind spots**, not just its score: the late-evening accumulation,
   the weak early-morning segment, the 2015-only training window, and unknown categories.

## 2. What we actually did

**Step 1 - build and verify the artifact.** `scripts/build_artifacts.py` refits the locked
configuration on the 80,000 training rows, writes the joblib pipeline and a metadata JSON, then
**reloads the artifact and checks it reproduces the Phase 6 confusion matrix exactly**:

```
reloaded confusion matrix: [10765, 5513, 1395, 2327] | Phase 6: [10765, 5513, 1395, 2327]
reloaded F1 0.4025 | precision 0.2968 | recall 0.6252 | ROC-AUC 0.6975 | PR-AUC 0.3554
artifact size: 2.25 MB
```

The metadata carries everything the app needs to be self-describing: the 13 feature names, the
categories seen in training, the most common values, a typical flight (route, times, block time,
distance), numeric ranges for the warnings, the threshold and its provenance, the four performance
numbers, and the warning texts.

**Step 2 - the form.** Date, airline, origin, destination, scheduled departure, scheduled arrival,
block time, distance. Everything else is derived:

- `MONTH`, `DAY`, `DAY_OF_WEEK` from the date, using `date.isoweekday()` (1 = Monday), verified against
  the dataset convention in Phase 1 (Decision #35).
- `dep_minute`, `dep_hour`, `arrival_minute`, `is_weekend_flight`, `day_of_year` from
  `add_engineered_features`.
- `SCHEDULED_DEPARTURE` / `SCHEDULED_ARRIVAL` as `HHMM` integers from the two time pickers.

The first screen shows a **typical** flight, not a rare one: the most common route, its usual departure
and arrival times, the median block time and distance from training (stored in metadata).

**Step 3 - validation and warnings (Decision #36).**

| Type | Condition | Message |
|---|---|---|
| Error | custom category left empty | "… is required when 'Other...' is selected." |
| Error | origin = destination | "Origin and destination must be different airports." |
| Error | block time or distance ≤ 0 | "… must be positive." |
| Warning | unknown category | "Unknown category … the model ignores unseen categories (all-zero indicators)…" |
| Warning | arrival ≠ departure + block time by > 3 h | "… usually a time-zone change or an entry error…" |
| Warning | departure ≥ 21:00 or ≤ 05:59 | "… delay accumulates through the operating day. In 2015, 24.5% of 17:00 departures were late against 9.0% of 06:00 departures." |
| Caption | departure 06:00-09:59 | "… the model's weakest segment - only about 25% of delays starting 06:00-09:59 were caught in evaluation." |
| Warning | year ≠ 2015 | "… outside the training window 2015. This prediction is an extrapolation…" |

**Step 4 - the output.** A risk score at the fixed threshold 0.3929 with the sentence "this is a risk
score, not a probability"; the three strongest factors raising the score and the three lowering it, in
plain language with the actual values ("departure at 17:40", "airline: UA"); and a collapsed
"Technical details" expander with all 13 per-feature SHAP values.

**Step 5 - tests.** Eight `streamlit.testing.v1.AppTest` checks, no extra test library:

```
[PASS] valid input
[PASS] missing field
[PASS] unknown category
[PASS] same origin and destination
[PASS] late-evening warning
[PASS] SHAP section renders
[PASS] grouped factor wording
[PASS] out-of-range year warning
8/8 app checks passed
```

**Step 6 - one more measured caveat.** `scripts/month_sensitivity.py` scores five fixed test flights
with only the month changed, across all twelve months: the score moves by **0.0226 on average and 0.0443
at most**. So the seasonal feature nudges a single flight's score rather than dominating it - a useful
sentence when someone asks "does the model just say 'June is bad'?".

## 3. The numbers to remember

| Number | Meaning |
|---|---|
| 2.25 MB | artifact size |
| 13 / 289 | features / encoded columns in the artifact |
| 0.3929 | threshold shipped in metadata |
| 8/8 | AppTest checks passing |
| 0.0226 / 0.0443 | mean / max score movement when only the month changes |
| [10765, 5513, 1395, 2327] | the confusion matrix the reloaded artifact reproduces |

## 4. Decisions taken in this phase

- **#35 - derive the calendar columns in the app with `isoweekday()`.** Reason: matches the dataset
  convention, verified in Phase 1; an off-by-one weekday would silently shift every prediction.
- **#36 - ship the five warnings/captions.** Reason: each maps to measured evidence from Phases 3, 6
  and 8; staff should see the blind spots.
- **#37 - track the artifact, eight tests, and the month-sensitivity evidence.** Reason: a deployable
  app that needs no dataset, plus a measured statement about the seasonal feature.

## 5. What we deliberately did **not** do

- **We did not deploy to Streamlit Community Cloud.** The steps are written down in
  `docs/deployment.md`; running them needs the team's GitHub and Streamlit accounts, and the project
  holds no credentials.
- **We did not let the app read the dataset.** It would be slower, would need the 592 MB file at
  runtime, and would let feature code drift between training and serving.
- **We did not show a bare probability.** The score is labelled a risk score, with the reason on
  screen.
- **We did not hide the weak segments.** The early-morning caption and the year warning are visible,
  not buried in a footnote.
- **We did not build a batch-scoring page or a database.** A single-flight form answers the use case;
  anything more would be scope creep.

## 6. The 45-second version

"The app is a form for the published schedule. You enter the flight - date, airline, route, scheduled
times, block time, distance - and it gives you a risk score at the fixed threshold plus the three
factors that pushed it up and the three that pulled it down, in plain language. It refuses impossible
input, like the same airport twice or an arrival time that contradicts the block time, and it warns you
when the flight is late-evening, when it is in the weak early-morning window, and when the date is
outside 2015. The model is loaded from a 2.25 MB artifact that reproduces our test confusion matrix
exactly, and eight automated checks confirm the app still behaves. Everything it shows is a risk score,
never a probability, and the staff make the call."

## 7. If the professor asks…

**"Why does the app not need the dataset?"**
Because the artifact contains the fitted preprocessing and the model, and the metadata contains the
categories, defaults and ranges. Serving from the dataset would be slower, would require 592 MB at
runtime, and would risk the app pre-processing differently from training.

**"What happens if someone enters an airline the model has never seen?"**
The one-hot encoder is configured with `handle_unknown="ignore"`, so the unseen airline becomes an
all-zero indicator - the model still scores the flight, using the rest of the features. The app warns
that this happened, because an all-zero indicator is a weaker input than a known category.

**"Why warn about the year?"**
Because the model only knows 2015. A 2026 date is an extrapolation: `day_of_year` and `MONTH` still
mean something, but the model has never seen that year's day-level events. The warning says so instead
of quietly producing a confident number.

**"Is the threshold a business decision?"**
Yes, and it is exposed as one: the trade-off curve in `reports/06_threshold_tradeoff.csv` shows what
happens to precision, recall and the flagged share at every cut. 0.3929 was chosen for a balanced F1;
an operations team with a smaller alert budget would raise it.

**"How do you know the app and the notebook use the same model?"**
The build script reloads the artifact and asserts that the confusion matrix on the test rows equals the
Phase 6 matrix. If the artifact were stale or the pipeline different, the build would fail.

**"What would break first in production?"**
The distribution shift. The unseen-period experiment already shows F1 falling to 0.23 on a later
period, and a real deployment would drift further. The mitigation is retraining on recent data and
re-tuning the threshold per season, both listed as future work.

**"Could two staff get different answers for the same flight?"**
No: the pipeline is deterministic, and the score depends only on the inputs. The explanation is
deterministic too (TreeSHAP is exact for trees), so the same flight always produces the same factors.

**"Why eight tests and not a full test suite?"**
Because the app is thin - the model is tested in Phases 5-7 - and the eight checks cover the paths that
can break: validation, warnings, the SHAP section, the grouped wording and the year extrapolation. A
unit-test suite for the pipeline itself lives in the notebooks and the build script's assertions.

## 8. What to show in the presentation

1. **A live demo** (or a screenshot): enter the typical flight, show the score, then change the
   departure to 22:30 and show the warning and the score moving.
2. **The warning table** - five conditions, each with the measured evidence behind it.
3. **The reload check** - `[10765, 5513, 1395, 2327]` in both places, printed by the build script.
4. **The metadata file** - show that the app is self-describing (features, categories, defaults,
   threshold, metrics).
5. **`8/8 app checks passed`** - the tests are part of the deliverable.
6. **The month sensitivity** - 0.0226 mean movement, as the answer to "is it just seasonality?".
