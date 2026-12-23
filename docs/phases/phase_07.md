# Phase 7 - Explainable AI (XAI)

**Notebook:** `notebooks/07_explainability.ipynb` (18 cells, 6 figures)
**Code:** `src/explain.py` (TreeSHAP → feature aggregation → staff-facing groups → plain phrases)
**Evidence:** `reports/07_shap_summary.json`, `reports/figures/07_*.png`
**Decisions logged:** #32, #33, #34

## 1. What this phase is for

A score nobody can explain is a score nobody will act on. This phase answers three questions:

1. **Globally:** which schedule facts move the risk score across all flights?
2. **Locally:** why did *this* flight get *this* score?
3. **Honestly:** is the explanation stable, is it causal, and where does it stop being trustworthy?

The method is TreeSHAP: SHAP values are the per-feature contributions that sum, together with a base
value, to the model's own output margin. Because the locked model uses `scale_pos_weight=3`, that
margin is deliberately shifted, so the values are in **log-odds of a risk score, not probabilities**.

## 2. What we actually did

**Step 1 - get the values, and prove them.** `shap.TreeExplainer` cannot read the booster saved by
xgboost 3.2 in this environment: the saved config stores `base_score` as the string `[4.079273E-1]`
and the library raises `ValueError: could not convert string to float`. XGBoost computes the same
TreeSHAP values itself with `pred_contribs=True`, so `src/explain.py` uses that (Decision #32).

The proof that the values are right is a reconstruction check: for every explained row,
`base_value + Σ SHAP` must equal the model's margin. Measured over 800 test flights:
**max absolute error 3.31e-06** (floating-point noise), base value **-0.3504** log-odds.

**Step 2 - aggregate 289 encoded columns back to 13 features.** One-hot encoding turns `AIRLINE` into
14 columns and the two airports into hundreds. Each encoded column is mapped back to its source feature
and the contributions are summed, so an explanation names schedule facts ("airline: DL", "departure at
17:40") instead of dummy columns. The mapping is exact: it is the same sum, re-grouped.

**Step 3 - the global ranking** (mean |SHAP| over 800 fixed-seed test flights):

| Rank | Feature | Mean abs SHAP |
|---|---|---|
| 1 | `day_of_year` | 0.31148 |
| 2 | `dep_minute` | 0.29196 |
| 3 | `AIRLINE` | 0.16128 |
| 4 | `DESTINATION_AIRPORT` | 0.13327 |
| 5 | `ORIGIN_AIRPORT` | 0.12313 |
| 6 | `arrival_minute` | 0.11224 |
| 7 | `SCHEDULED_TIME` | 0.08922 |
| 8 | `DISTANCE` | 0.08871 |
| 9-13 | `dep_hour`, `day_of_week`, `is_weekend_flight`, `DAY`, `MONTH` | ≤ 0.08 |

The ranking reproduces the EDA without being told to: the calendar and the clock dominate, the carrier
and the airports come next, and the route length contributes least. Two notes for the defense:
`dep_hour` ranks below `dep_minute` because the two carry the same information and SHAP splits credit
between correlated features; and `day_of_year` ranks first because it encodes both the season and, in
a single-year dataset, specific weeks (a storm week, a holiday peak).

**Step 4 - three local cases, chosen by rule.** Not by hand: the highest-scoring correctly flagged
delay, the highest-scoring *missed* delay in the 06:00-09:59 band (the segment Phase 6 identified as
weakest), and a typical correctly cleared early flight.

| Case | Flight | Score | Actual | Top factors raising the score | Top factors lowering it |
|---|---|---|---|---|---|
| High risk, correct | UA, DEN→IAH, dep 17:40, 4 Jan | **0.9155** | delayed | calendar 01/04, origin DEN, departure 17:40 | destination IAH, 140-min block time, airline UA |
| Missed delay | UA, ORD→MSY, dep 09:00, 16 Jul | 0.3922 | delayed | origin ORD, 837-mile route, airline UA | departure 09:00, arrival 11:20, 140-min block |
| Low risk, correct | WN, PHL→BNA, dep 06:45, 2 May | 0.0381 | on time | origin PHL, 125-min block, 675-mile route | departure 06:45, calendar 05/02, destination BNA |

The middle case is the most instructive one in the project: the model got the flight just under the
threshold, and the explanation shows exactly why - ORD and the airline push the score up, while the
early hour and the short scheduled block pull it down. That is the Phase 6 blind spot rendered as a
picture.

**Step 5 - is the ranking stable?** Recompute it on early-morning flights only (400 rows, the weakest
segment) and compare: **Spearman rank correlation 0.978**. The explanation is not an artefact of one
segment.

**Step 6 - staff-facing grouping (Decision #33).** Three concepts are shown as one factor each by
summing their SHAP values: **calendar / season** (`MONTH`, `DAY`, `DAY_OF_WEEK`, `is_weekend_flight`,
`day_of_year`), **departure time of day** (`dep_minute`, `dep_hour`), **arrival time of day**
(`arrival_minute`). All 13 per-feature values stay available in a technical expander, and the grouped
sum keeps the reconstruction exact.

## 3. The numbers to remember

| Number | Meaning |
|---|---|
| 3.31e-06 | max reconstruction error over 800 rows |
| -0.3504 | base value, log-odds |
| 0.311 / 0.292 | mean abs SHAP of `day_of_year` / `dep_minute` |
| 0.161 / 0.133 / 0.123 | `AIRLINE` / destination / origin |
| 0.978 | Spearman, full ranking vs early-morning ranking |
| 0.9155 / 0.3922 / 0.0381 | the three local case scores |
| 289 → 13 | encoded columns aggregated to features |

## 4. Decisions taken in this phase

- **#32 - `pred_contribs` instead of `shap.TreeExplainer`.** Reason: a version incompatibility, proven
  by the reconstruction check rather than assumed.
- **#33 - group related columns into three staff-facing factors.** Reason: staff think in "when does it
  leave", not in `dep_minute` vs `dep_hour`; the grouped sum stays exact.
- **#34 - report the ranking as association, with a stability check.** Reason: `day_of_year` first is a
  single-year artefact as much as a seasonal effect, and saying so is part of explaining it.

## 5. What we deliberately did **not** do

- **We did not present SHAP as causal.** "Airline NK raises the risk score" means the model learned
  that NK flights were late more often in 2015; it does not mean NK causes delay.
- **We did not hide the correlated-feature effect.** `dep_minute` and `dep_hour` split their credit;
  the notebook says so instead of pretending the ranking is clean.
- **We did not cherry-pick flattering examples.** All three cases are selected by rule, and one of them
  is a failure.
- **We did not show percentages.** SHAP values are log-odds; converting them to "percentage points"
  would be a fabrication.
- **We did not explain all 20,000 test rows.** 800 rows for the global picture, plus three local cases,
  is enough to answer the question and keeps the notebook under a minute.

## 6. The 45-second version

"The explanation matches the EDA. The calendar day and the departure minute carry most of the score,
then the airline and the two airports, and distance least. On a real flight that scored 0.92 - a 17:40
departure from Denver in early January - the model points at the date, the airport and the hour, which
is exactly what an operations controller would say. And on the flights it misses, the reason is
visible: an early-morning departure where ORD and the airline push the score up but the early hour
pulls it back down. The ranking is stable when we recompute it on early-morning flights only - rank
correlation 0.98 - and we always say association, not causation."

## 7. If the professor asks…

**"Why did you not use `shap.TreeExplainer`?"**
Because it cannot read the booster written by this xgboost version: the saved config stores
`base_score` as a string and the library fails to parse it. `pred_contribs=True` computes the same
TreeSHAP values inside XGBoost, and we verify them by reconstructing the model's margin - error 3.3e-06.

**"What do the SHAP values mean, in one sentence?"**
They are each feature's contribution to the model's log-odds score for one flight, relative to the
average prediction; add them all to the base value and you get exactly the score the model produced.

**"Is `day_of_year` being first a problem?"**
It is honest but it needs a caveat. It carries the seasonal shape (real) and, because the data is one
year, it can also encode specific weeks (a storm, a holiday peak). That is part of why the unseen-period
test in Phase 6 is the pessimistic one: a new year has new day-level events.

**"Why does `dep_hour` rank below `dep_minute` when the hour is the thing the EDA showed?"**
They carry the same information, so SHAP splits their contribution. The grouped view - "departure time
of day" - sums them, and that group is the second most important factor overall. This is the classic
correlated-features caveat, and we state it in the notebook.

**"Does the explanation mean these are the causes of delay?"**
No. It means these are the facts the model used for this flight. Causation would require an experiment
or a causal model, neither of which this project has.

**"Could a staff member use the explanation to argue with the score?"**
Yes, and that is the point: the explanation makes the model auditable. If it says "airline: NK" is the
main reason, a controller can say "that is not relevant today, we have a crew issue" and override it.
The app is decision support, not decision making.

**"Why only 800 rows for the global explanation?"**
The ranking is stable at that size (the segment check confirms it), and each row costs a TreeSHAP pass
over 600 trees. 800 rows is a good trade between stability and notebook runtime.

**"What is the base value -0.35?"**
It is the model's average margin in log-odds, i.e. what a flight would score with no feature
information. Positive SHAP values push a flight above that, negative ones below.

## 8. What to show in the presentation

1. **`07_global_bar.png`** - the ranking, with the two dominant bars named out loud.
2. **`07_global_beeswarm.png`** - the direction of the effects, grouped into the three staff-facing
   concepts.
3. **`07_local_1.png`** (0.9155, correct) and **`07_local_2.png`** (0.3922, missed) side by side: the
   same model, one success and one failure, each with its reasons.
4. **`07_dependence_dep_minute.png`** - the SHAP value rising with the time of day; the EDA finding,
   now measured on the model.
5. **The stability number** - Spearman 0.978 - as the answer to "is this explanation robust?".
6. **The wording rule** - "raises / lowers the risk score", never "causes".
