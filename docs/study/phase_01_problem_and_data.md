# Phase 01 - Problem Definition and Data Understanding

## 1. In one sentence (with an everyday analogy)
Before the flight leaves, can we tell from the timetable alone whether it will land late? It is like
looking at a bus timetable in the morning and guessing which buses will run behind schedule - using only
the printed timetable, not the traffic cameras.

## 2. Why this phase exists
Two things must be settled before a single model is fitted: **what exactly counts as "delayed"**, and
**which columns are allowed to be used**. Get either wrong and the whole project is worthless - the
second one silently, because a leaked column produces a beautiful score and a useless model. Phase 01
therefore spends its time on the data's structure, not on modelling.

## 3. Concepts you must understand first
- **Row = one scheduled flight leg**, identified by date + airline + flight number + origin + destination.
- **The prediction moment.** Everything must be knowable when the schedule is published, weeks ahead.
  Any column recorded during or after the flight is off-limits.
- **Leakage**: a feature that contains information about the answer. It inflates the score in
  validation and disappears in real use.
- **Class imbalance**: 18.61% of flights are late, so accuracy is a misleading metric (a "never late"
  model scores 81.39%).
- **BTS definition**: a flight is late if it arrives 15 or more minutes after schedule. That is the
  industry convention, not our invention.

## 4. What we actually did, step by step
1. Loaded `flights.csv` in chunks (592 MB, 5,819,079 rows x 31 columns) - never whole in memory.
2. Counted the target's missingness: `ARRIVAL_DELAY` is missing **105,071** times, and
   cancelled (89,884) + diverted (15,187) = 105,071 exactly. That identity is the proof that a missing
   arrival delay means "no arrival", not "lost data".
3. Defined `is_delayed = ARRIVAL_DELAY >= 15` on the 5,714,007 flights that arrived: **1,063,438
   delayed, 18.61%**.
4. Built the leakage map. Three separate routes to the answer exist in the file:
   `ARRIVAL_DELAY` itself; the arrival-side timings (`ARRIVAL_TIME`, `DEPARTURE_TIME`,
   `DEPARTURE_DELAY`, `TAXI_OUT`, `WHEELS_OFF`, `AIR_TIME`, `ELAPSED_TIME`, `WHEELS_ON`, `TAXI_IN`);
   and the five delay-cause columns, which **sum exactly to `ARRIVAL_DELAY` on all 1,063,438 delayed
   flights** (verified on the full file).
5. Flagged two identifier columns as unusable: `TAIL_NUMBER` (14,721 flights have none at schedule
   time, and the aircraft is assigned close to the day) and `FLIGHT_NUMBER` (7,190 distinct values with
   no transferable meaning).
6. Checked duplicates: **0 exact duplicate rows** in 5.8 M.
7. Recorded the ten usable schedule columns and the shape of the problem: 365 days, 14 airlines, 322
   airports, mean distance 809 miles.
8. Wrote the forbidden list into `src/config.py: FORBIDDEN_COLUMNS` so the rule is code, not prose.

## 5. Decisions made in this phase (with decision-log numbers)
- **#6** Label = `ARRIVAL_DELAY >= 15`; rejected "more than 15" (excludes the industry boundary) and
  regression on minutes (the operational question is a flag).
- **#7** Prediction moment = schedule publication; every post-departure column forbidden.
- **#8** Drop cancelled and diverted flights from training; they have no arrival delay.
- **#16** No duplicate protocol; there are none.
- **#17** Forbid the five delay-cause columns explicitly, even though they are "explanations" - they are
  the answer written out.
- **#18** Forbid `TAIL_NUMBER` and `FLIGHT_NUMBER` as identity/timing leaks.

## 6. Traps and "what the examiner could ask here"
**"Your model predicts delay - so you used `DEPARTURE_DELAY`?"** No. By the time departure delay is
known the flight has already left; the question is asked weeks earlier.
**"The delay causes are explanations, not the label - why not use them?"** Because they sum to the
label on every delayed flight. They are a decomposition of the answer.
**"Why not predict the number of minutes?"** The user acts on a flag ("warn the gate"), and minutes are
much harder to predict; the flag is also what the industry measures.
**"Isn't 18.6% balanced enough?"** No. A trivial model is 81.4% accurate. That is why every table in
this project reports F1, precision, recall, ROC-AUC and PR-AUC, never accuracy alone.
**"Where does the data come from and may you use it?"** Kaggle `usdot/flight-delays`, from the US Bureau
of Transportation Statistics, public domain, 2015 only.

## 7. Files to study, in reading order
| File | What it is / what to look for | Safe to skim | Time |
|---|---|---|---|
| `docs/00_project_brief.md` | Problem, users, objectives, scope | - | 4 min |
| `docs/01_requirements.md` §Phase 1 | The checklist this phase ticks | Other phases | 3 min |
| `notebooks/01_problem_and_data.ipynb` | Missingness, the 105,071 identity, the leakage map | Plot code | 10 min |
| `src/config.py` | `TARGET`, `FORBIDDEN_COLUMNS`, `RANDOM_STATE` | - | 3 min |
| `reports/figures/01_target_balance.png` | 18.61% vs 81.39% in one picture | - | 1 min |
| `docs/02_data_dictionary.md` | Every column and its status | Full table | 6 min |

## 8. Hands-on (verified, under 10 minutes)
**Prerequisites:** the raw Kaggle files in `data/raw/`.
```bash
python3 - <<'PY'
import pandas as pd
cols = ["CANCELLED","DIVERTED","ARRIVAL_DELAY"]
n = c = d = miss = late = 0
for ch in pd.read_csv("data/raw/flights.csv", usecols=cols, chunksize=500_000):
    n += len(ch)
    c += int(ch.CANCELLED.sum()); d += int(ch.DIVERTED.sum())
    miss += int(ch.ARRIVAL_DELAY.isna().sum())
    late += int((ch.ARRIVAL_DELAY >= 15).sum())
print(n, c, d, miss, c + d, late, round(late / (n - c - d), 4))
PY
```
Expected: `5819079 89884 15187 105071 105071 1063438 0.1861`. Read-only, about 40 seconds.

## 9. Self-test
1. How many rows, and what is one row?
2. Why does `ARRIVAL_DELAY` have exactly 105,071 missing values?
3. Name the three routes to the answer that must be blocked.
4. Why is `TAIL_NUMBER` forbidden if it is not the answer?
5. What is the delay rate, and why is accuracy a bad metric here?
6. What is the prediction moment, and which column is the first one that violates it?

## Answers
1. 5,819,079 rows; one row is one scheduled flight leg on one date.
2. Cancelled 89,884 + diverted 15,187 = 105,071; those flights never arrived, so there is no arrival
   delay to record.
3. The label itself; the arrival-side timing chain; the five delay-cause columns (which sum to the
   label).
4. The aircraft is assigned close to the day, so knowing it is knowledge from after the prediction
   moment; it is also missing on 14,721 flights.
5. 18.61% delayed; a constant "on time" prediction is 81.39% accurate and catches zero delays.
6. Schedule publication. `DEPARTURE_TIME` (and `DEPARTURE_DELAY`, `TAXI_OUT`, ...) is the first
   violation.

## 10. Explain it in 2 minutes
"The data is 5.8 million US domestic flights from 2015 with 31 columns. The target is whether a flight
arrives 15 or more minutes late - 18.6% of them do. The whole phase is about one risk: the file tells
you the answer three times, through the arrival delay, through the arrival and departure timings, and
through a five-column breakdown of the delay causes that adds up exactly to the delay. All of that is
forbidden, because the question is asked when the schedule is published, weeks before the flight. What
is left is the timetable: airline, airports, scheduled times, distance, day of week, day of year. That
constraint is the project. It is also why 0.70 ROC-AUC is a real result and not a disappointment."
