# Phase 07 - Explainable AI (SHAP)

## 1. In one sentence (with an everyday analogy)
SHAP is the itemised bill behind the score: not "this flight is risky", but "it is risky because it
leaves at 7:40 pm, and that costs it 0.2; being in September helps it, and that is worth -0.1".

## 2. Why this phase exists
A gate agent cannot act on 0.61. An explanation is also how the project stays honest: if the model's
reasoning is led by a feature nobody can defend, that is a finding about the model, not a detail to
hide. Phase 7 therefore explains the global behaviour, explains three individual flights including one
the model got wrong, and checks that the explanation does not change when the data slice changes.

## 3. Concepts you must understand first
- **Shapley value**: the average marginal contribution of a feature over all orders in which features
  could be added. It is the only attribution that satisfies additivity and consistency.
- **Additivity**: base value + sum of the SHAP values = the model's output for that row. This is what
  the reconstruction check tests.
- **`pred_contribs`**: XGBoost's built-in TreeSHAP, which returns the contributions directly.
- **Global vs local**: mean absolute SHAP over many rows (which features matter overall) against one
  row's signed values (why this flight).
- **Direction matters**: a large negative value for `dep_minute` means "early in the day, safer", not
  "important".
- **Stability**: whether the ranking survives a change of segment.

## 4. What we actually did, step by step
1. **Reconstruction check first**: for 200 rows, `base_value + sum(shap)` against the model output.
   Maximum absolute error **3.31e-06**; base value **-0.3504** (log-odds). If this failed, nothing else
   in the notebook would be worth reading.
2. **Global ranking** over 800 fixed-seed test rows, mean absolute SHAP:

   | Rank | Feature | mean abs SHAP |
   |---|---|---|
   | 1 | `day_of_year` | 0.31148 |
   | 2 | `dep_minute` | 0.29196 |
   | 3 | `AIRLINE` | 0.16128 |
   | 4 | `DESTINATION_AIRPORT` | 0.13327 |
   | 5 | `ORIGIN_AIRPORT` | 0.12313 |
   | 6 | `arrival_minute` | 0.11224 |
   | 7 | `SCHEDULED_TIME` | 0.08922 |
   | 8 | `DISTANCE` | 0.08871 |
   | 9 | `DAY_OF_WEEK` | 0.07397 |

   The remaining four are `DAY` 0.07051, `MONTH` 0.0116, `dep_hour` 0.00423 and `is_weekend_flight` 0.0.
3. **Grouped for a human**: the features collapsed into three operating factors - calendar/season,
   departure time of day, arrival time of day - by summing absolute contributions, with the airline and the
   two airports kept as their own items. That is the view the app shows.
4. **Three local cases**, picked by fixed index: a high-risk flight that was correctly flagged, a
   low-risk flight that was correctly cleared, and a **missed delay** - the model scored it below the
   threshold and it arrived late.
5. **Stability check**: the ranking recomputed on 400 early-morning flights and compared with the
   global ranking: Spearman **0.978**.

## 5. Decisions made in this phase
- **#32** Use XGBoost's `pred_contribs` rather than `shap.TreeExplainer` (a version incompatibility),
  proven equivalent by the reconstruction check rather than assumed.
- **#33** Present the explanation as three staff-facing factors (calendar/season, departure time of day,
  arrival time of day) plus the airline and the two airports, not as 13 separate numbers.
- **#34** Report the `day_of_year` caveat with the ranking: it carries season *and* 2015's own events.
- **#44** 800 rows for the global ranking, 400 for the stability check.
- **#45** Keep `day_of_year` despite its caveat, because dropping it costs 2.8 F1 points on the forest.

## 6. Traps and examiner questions
**"SHAP values are not causal - what can you actually claim?"** Only that the model's output is
decomposed this way. A high `day_of_year` contribution means the model treats that day as risky; it
does not mean the day caused the delay. The wording in the app and the report keeps that line.
**"Why is `day_of_year` first? Is that not suspicious?"** It is suspicious in an informative way: it
carries the season and, because the data is one year, specific weeks. That is why the unseen-period
test degrades and why the caveat travels with the ranking.
**"You explain 13 features but the model sees 289 columns - how?"** The encoded columns are summed back
to their parent feature before aggregation, so the explanation is at the level a person reads, not at
the level of one-hot columns.
**"How do you know the explanation is right?"** The reconstruction check: the contributions add up to
the model's own output to within 3e-06. That is arithmetic, not interpretation.
**"Is the ranking stable, or did you pick a slice that flattered it?"** It was checked on the hardest
segment (early morning), chosen for that reason, and it holds at Spearman 0.978.

## 7. Files to study, in reading order
| File | What it is / what to look for | Safe to skim | Time |
|---|---|---|---|
| `reports/07_shap_summary.json` | The ranking and the three local cases | - | 5 min |
| `src/explain.py` | TreeSHAP call, aggregation, grouping, plain phrases | - | 6 min |
| `notebooks/07_explainability.ipynb` | Reconstruction, ranking, three cases, stability | - | 12 min |
| `reports/figures/07_global_bar.png` | The ranking as a bar chart | - | 2 min |
| `reports/figures/07_global_beeswarm.png` | Direction as well as size | - | 3 min |
| `reports/figures/07_local_1.png` | One flight's waterfall | - | 2 min |

## 8. Hands-on (verified, under 10 minutes)
```bash
python3 - <<'PY'
import json
s = json.load(open("reports/07_shap_summary.json"))
print("base value:", s["base_value"], "| reconstruction error:", s["reconstruction_error"])
for r in s["ranking"][:5]:
    print(f"{r['feature']:22s} {r['mean_abs_shap']:.5f}")
PY
```
Expected: base -0.3504, reconstruction error 3.31e-06, `day_of_year` 0.31148 first, `dep_minute`
0.29196 second. The Spearman stability figure (0.978) is computed and printed inside notebook 07, not
stored in the JSON. Read-only.

## 9. Self-test
1. What does the reconstruction check prove?
2. Name the top three features and say what each one means operationally.
3. Why is the explanation grouped into four categories for the app?
4. What is the third local case, and why is it in the notebook?
5. What is the caveat attached to `day_of_year`, and what evidence supports it?
6. Would you say the model "knows" that late-day flights are riskier? Explain the limit.

## Answers
1. That the SHAP values really do decompose the model's output - the explanation is the same function
   as the model, not a lookalike.
2. `day_of_year` (season and specific weeks), `dep_minute` (position in the day's rotation), `AIRLINE`
   (carrier risk level).
3. Because 13 signed numbers is not an interface; four groups with a direction is.
4. A missed delay - the model scored it under the threshold and it was late; it is there so the
   notebook shows a failure.
5. That it mixes seasonality with 2015's own events; supported by the unseen-period drop to F1 0.2297.
6. It has learned an association between the time of day and delay, which is real and useful; it has not
   learned a causal mechanism, and the explanation does not claim one.

## 10. Explain it in 2 minutes
"SHAP gives us the itemised bill behind every score. First the arithmetic check: contributions plus base
value reproduce the model output to within three parts in a million, so the explanation is the model.
Globally, two features dominate - the day of the year, 0.31, and the departure minute, 0.29 - then the
airline at 0.16, the two airports, the arrival minute, block time and distance. That matches the EDA: the
model's risk is mostly about when in the year and when in the day. For a single flight we show the
signed contributions, which is what the app displays grouped into calendar, departure time, arrival time
and route. We include one case the model got wrong on purpose. And we check the ranking is not an
artefact of the slice: on the hardest segment, early morning, it is the same ranking, Spearman 0.978.
The one caveat we always state is that day-of-year carries 2015's own bad weeks, not just the season."
