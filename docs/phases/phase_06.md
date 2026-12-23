# Phase 6 - Evaluation, Error Analysis & Reliability

**Notebook:** `notebooks/06_evaluation.ipynb` (23 cells, 5 figures)
**Code:** `scripts/run_jobs.py` (the `oof`, `test` and `time` job kinds), `scripts/analyze_evaluation.py`
**Evidence:** `reports/06_test_metrics.json`, `06_threshold_tradeoff.csv`, `06_calibration.csv`,
`06_error_by_segment.csv`, `reports/predictions/`
**Decisions logged:** #28, #29, #30, #31

## 1. What this phase is for

Phase 5 answered "which model". This phase answers the harder questions:

1. **How well does the locked model do on data it has never seen?** - and "never seen" has more than
   one meaning, which is why four numbers are reported, not one.
2. **Where exactly does it fail?** - a single F1 hides the segments that matter to operations.
3. **Can the score be read as a probability?** - no, and this phase proves it with a calibration table.

The rule that governs the whole phase: **the test set is scored once, at a threshold fixed beforehand.**

## 2. What we actually did

**Step 1 - fix the threshold from training-only evidence (Decision #30).** The locked XGBoost was run
through a 5-fold **day-grouped** cross-validation on the 80,000 training rows, producing an
out-of-fold score for every training row. The threshold that maximises F1 on those 80,000 scores is
**0.3929** (OOF F1 0.3847, precision 0.2856, recall 0.5891). No test row was involved, and the number
was written down before the test set was touched.

**Step 2 - score the test set once.** 20,000 flights, threshold 0.3929:

| Metric | Value |
|---|---|
| F1 (delayed class) | **0.4025** |
| Precision | 0.2968 |
| Recall | 0.6252 |
| Accuracy | 0.6546 |
| ROC-AUC | 0.6975 |
| PR-AUC | 0.3554 |
| Brier score | 0.1729 |
| Flagged share | 39.2% |
| Confusion matrix (TN, FP, FN, TP) | 10,765 / 5,513 / 1,395 / 2,327 |

The same rows under the model-comparison rule (flag the top 18.61%): precision 0.3783, recall 0.3783,
F1 0.3783. Both numbers are reported because they answer different questions: "what does this threshold
do?" versus "how good is the ranking at a fixed alert budget?".

**Step 3 - the four estimates.** One number cannot describe this model:

| Estimate | Rows | F1 | ROC-AUC | What it measures |
|---|---|---|---|---|
| Day-grouped CV (training rows) | 80,000 | 0.3847 | 0.6751 | unseen operating days, same year |
| Random-split test | 20,000 | 0.4025 | 0.6975 | unseen flights, **same days** as training |
| Nov-Dec period, frozen threshold | 16,281 | 0.2297 | 0.5936 | a period the model never saw |
| Nov-Dec period, threshold re-tuned | 16,281 | 0.3299 | 0.5936 | the same period, adapted cut |

**Step 4 - explain the gap between the middle two.** 100% of test flights share their calendar day with
training flights, and the between-day share of delay variance in the test set is 0.054. The model is
partly recognising days, which is why the day-grouped estimate is 1.8 points lower than the random-split
one before any time shift is involved.

**Step 5 - the unseen-period test.** Train on January-October, score November-December (16,281 flights,
17.95% delayed). At the frozen threshold the model flags 14.94% of flights, catches 21.0% of delays and
scores **F1 0.2297, ROC-AUC 0.5936**. Re-tuning the threshold on that period lifts F1 to **0.3299** at a
cut of 0.2201. So the drop is two effects at once: the ranking degrades (ROC-AUC 0.70 → 0.59) and the
frozen cut is calibrated for a busier part of the year. Both numbers belong in the report; quoting only
the second would hide the drift, quoting only the first would hide that the ranking still works.

**Step 6 - calibration.** Ten score bins against the observed delay rate:

| Score bin | Flights | Mean score | Observed rate | Gap |
|---|---|---|---|---|
| 0.0-0.1 | 457 | 0.081 | 0.028 | -0.053 |
| 0.1-0.2 | 2,961 | 0.158 | 0.070 | -0.088 |
| 0.2-0.3 | 4,660 | 0.251 | 0.110 | -0.141 |
| 0.3-0.4 | 4,367 | 0.348 | 0.167 | -0.182 |
| 0.4-0.5 | 3,446 | 0.447 | 0.219 | -0.229 |
| 0.5-0.6 | 2,240 | 0.545 | 0.313 | -0.232 |
| 0.6-0.7 | 1,283 | 0.644 | 0.396 | -0.248 |

Every bin over-predicts, by 5 to 25 points. That is the evidence for Decision #31: the output is a
**risk score**, not a probability, and the app says so on screen.

**Step 7 - error analysis by segment.** The clearest pattern is the clock:

| Departure band | Flights | Actual delay rate | Recall | False-alarm rate |
|---|---|---|---|---|
| 00:00-05:59 | 519 | 8.9% | 0.304 | 0.055 |
| 06:00-09:59 | 5,229 | 10.9% | **0.254** | 0.111 |
| 10:00-13:59 | 4,977 | 17.2% | 0.519 | 0.288 |
| 14:00-17:59 | 4,942 | 23.1% | 0.734 | 0.498 |
| 18:00-21:59 | 3,773 | 26.2% | **0.812** | 0.602 |
| 22:00-23:59 | 560 | 22.1% | 0.702 | 0.486 |

Recall triples across the day. Early in the morning nothing has gone wrong yet, so a late flight is
late for a reason the schedule cannot see; by the evening the day's accumulated delay is written into
the departure time itself. Distance bands show no comparable trend (recall 0.53-0.69), and the airline
spread is wide but small in absolute terms - both are in `reports/06_error_by_segment.csv`.

## 3. The numbers to remember

| Number | Meaning |
|---|---|
| 0.3929 | the frozen threshold, from training-only OOF scores |
| 0.4025 | test F1 at that threshold |
| 0.2968 / 0.6252 | test precision / recall |
| 0.6975 / 0.3554 | test ROC-AUC / PR-AUC |
| 0.1729 | Brier score |
| 10,765 / 5,513 / 1,395 / 2,327 | TN / FP / FN / TP |
| 0.2297 → 0.3299 | unseen period F1, frozen → re-tuned threshold |
| 100% | test rows whose day also appears in training |
| 0.054 | between-day share of delay variance |
| 0.25 → 0.81 | recall from the morning band to the evening band |

## 4. Decisions taken in this phase

- **#28 - four numbers, always together.** Reason: each answers a different question, and quoting one
  alone misleads in a specific direction.
- **#29 - the top-k rule stays the comparison metric.** Reason: it is the only rule that is identical
  for every model at this prevalence.
- **#30 - threshold 0.3929 from day-grouped OOF scores.** Reason: training-only, written down before
  the test set was scored, and it lands far from the useless 0.5.
- **#31 - call it a risk score.** Reason: the calibration table over-predicts in every bin.

## 5. What we deliberately did **not** do

- **We did not tune the threshold on the test set.** The tempting version - "choose the cut that
  maximises test F1" - would have produced a better headline (0.4025 → about 0.43) and a dishonest
  report.
- **We did not fit a probability calibrator.** It would fix the Brier score, but it would add a step
  that has to be refitted for every deployment period, and the operational decision needs a ranking and
  a threshold, not a probability. It is listed as future work.
- **We did not remove the hard segments** (early morning, the unseen period) from the report to make
  the headline cleaner. They are the most useful part of it.
- **We did not re-score the test set after any change.** One pass, one number.
- **We did not report accuracy as a headline**, even though 0.6546 sounds respectable, because the base
  rate is 0.8139 and accuracy hides the thing that matters.

## 6. The 45-second version

"We fixed the threshold on training-only out-of-fold scores - 0.3929 - and then scored the test set
once. On unseen flights of the same year the model gets 0.40 F1, catching 62% of delays at 30%
precision. But every test flight shares its calendar day with training flights, so that number is
optimistic; grouping by day costs 1.8 points, and testing a period the model never saw - November and
December - drops F1 to 0.23, or 0.33 if you re-tune the cut for that period. Two things explain it: the
ranking degrades and the threshold drifts with the season. And the scores are not probabilities: every
calibration bin over-predicts by five to twenty-five points, so we call them risk scores. The clearest
weakness is early morning: the model catches only a quarter of those delays, because at six a.m.
nothing has accumulated yet."

## 7. If the professor asks…

**"Why is the test F1 higher than the day-grouped CV?"**
Because the test set is a random 20% of flights, so every one of its days also appears in training. The
day-grouped CV holds whole days out, which is harder. The 1.8-point difference is the same-day effect,
measured rather than assumed.

**"Then why report the random-split test at all?"**
Because it is the standard protocol and it is comparable to the literature; and because the pair of
numbers (0.40 vs 0.35) tells you something a single number cannot. What we do not do is quote 0.40
alone.

**"Why does F1 fall to 0.23 on November-December?"**
Two reasons, and the second is the interesting one. The period is quieter (17.95% delayed against
18.61%), so a threshold frozen at the year's level flags too few flights and catches only 21% of
delays. And the ranking itself degrades: ROC-AUC falls from 0.6975 to 0.5936, because a new period has
new day-level events the model has never seen. Re-tuning the cut on the period recovers 0.10 of F1,
which shows how much of the loss was threshold drift.

**"Is the model calibrated?"**
No, and we say so. Every calibration bin over-predicts, from -5 points in the lowest bin to -25 in the
middle. `scale_pos_weight=3` deliberately shifts the scores upward to catch more delays. That is why
the app labels the output a risk score and never a probability.

**"Why is recall so bad in the morning?"**
Because a 06:00 flight can only be late for a reason that has not happened yet - a mechanical issue, a
late crew, weather at the origin. Nothing in the schedule encodes those. The model is honest about it:
recall 0.254 in the morning band against 0.812 in the evening band, and the app shows a caption for
early-morning flights.

**"What would you change with another month?"**
Three things: add weather at origin and destination (the biggest missing signal), add lagged history
(the carrier's recent on-time rate on that route, the airport's throughput in the last hour), and
re-tune the threshold per season - the unseen-period experiment shows the cut should follow the
calendar.

**"Is 0.4025 the number we should put in the abstract?"**
The abstract should say "F1 0.35 on unseen operating days, 0.40 on unseen flights of the same year,
and 0.23-0.33 on a later period". If it must be one number, use the day-grouped 0.3459, because it is
the one that does not depend on the same day appearing twice.

**"Did you use the test set for anything else?"**
Only to report: the confusion matrix, the calibration table, the segment analysis and the threshold
trade-off curve are all computed from the same single scoring pass. Nothing was selected or tuned on
it.

## 8. What to show in the presentation

1. **`06_threshold_tradeoff.png`** - precision, recall and F1 against the cut, with 0.3929 marked.
2. **`06_confusion_matrices.png`** - the actual counts, then "39% of flights flagged to catch 62% of
   delays; the cut is a business dial".
3. **`06_estimate_comparison.png`** - the four bars. This is the honest-performance slide.
4. **`06_calibration_curve.png`** - the model line below the diagonal; one sentence: "not a
   probability".
5. **`06_error_by_hour_band.png`** - recall climbing from 0.25 to 0.81; the model's blind spot in one
   picture.
6. **The calibration table** - show the -0.05 to -0.25 gaps if someone asks for evidence.
