# Phase 06 - Evaluation, Error Analysis and Reliability

## 1. In one sentence (with an everyday analogy)
Phase 5 picked the team; Phase 6 plays the match, and then watches the recording to see exactly which
players lost the ball - once, on data nobody has looked at.

## 2. Why this phase exists
A validation score tells you how a model behaves on rows it was allowed to see. Phase 6 answers the
questions a user actually asks: how well does it do on flights it has never seen, what does each kind of
error cost, where is it worst, and can the number it outputs be read as a probability. The test set is
scored **once**, at a threshold fixed before the scoring.

## 3. Concepts you must understand first
- **Test set discipline**: 20,000 rows scored once, after every choice is frozen.
- **Threshold**: the cut that turns a score into a flag; 0.3929, taken from out-of-fold training scores.
- **Precision vs recall** here: a false positive is a wasted alert, a false negative is a missed late
  flight - so recall is worth more.
- **Calibration**: whether a score of 0.45 means a 45% chance. Here it does not.
- **Unseen-period test**: score a period the model never saw, with the same threshold, and report what
  happens.
- **Top-k rule**: flag the riskiest 18.61% of flights, which needs no threshold at all.

## 4. What we actually did, step by step
1. **Fixed the threshold on training data only**: swept every cut over the out-of-fold day-grouped
   scores, kept the best F1 point, **0.3929**.
2. **Scored the test set once** (`reports/06_test_metrics.json`):

   | Metric | Test (20,000) | OOF (80,000) |
   |---|---|---|
   | F1 | **0.4025** | 0.3847 |
   | Precision | 0.2968 | 0.2856 |
   | Recall | 0.6252 | 0.5891 |
   | ROC-AUC | 0.6975 | 0.6751 |
   | PR-AUC | 0.3554 | 0.3222 |
   | Brier | 0.1729 | 0.1763 |
   | Accuracy | 0.6546 | 0.6493 |

3. **Confusion matrix**: 10,765 true negatives, 5,513 false positives, 1,395 false negatives, 2,327
   true positives. It flags 39.2% of flights to catch 62.5% of the delays.
4. **Reported the top-k rule** for comparison: flag the riskiest 18.61% and get precision = recall =
   F1 = **0.3783**.
5. **Checked reliability**: ten score bins against the observed rate. A bin scored 0.45 is delayed
   21.9% of the time; the gap widens to -0.25 in the 0.6-0.7 bin. The scores are a ranking, not
   probabilities.
6. **Error analysis by segment** (`reports/06_error_by_segment.csv`): recall 0.3043 in the 00-05 hour
   band against 0.8116 in 18-21; by distance, recall 0.5277-0.6899 with no trend; by carrier, from
   0.1707 (AS) to 0.7881 (NK); by month, from 0.2576 (October) to 0.8135 (February).
7. **Scored an unseen period** - the last two months of the year, 16,281 flights: F1 **0.2297**,
   ROC-AUC 0.5936, PR-AUC 0.2344, precision 0.2529, recall 0.2104. Re-tuning the threshold on that
   period would give 0.3299 at 0.2201; that is reported as a measurement, not used as the result.
8. **Measured why the random split is optimistic**: 100% of test rows have their day in training, and
   between-day variance is 5.37% of the total; daily delay rates run from 0% to 56.67%.

## 5. Decisions made in this phase
- **#30** Threshold 0.3929 from day-grouped OOF scores, fixed before the test is touched.
- **#31** The output is called a **risk score**, never a probability (the calibration table is the
  evidence).
- **#42** No probability calibrator: it would hide the drift the unseen-period test exposes.
- **#43** Segment bands fixed before looking at the results.
- **#28** The four estimates are always reported together: 0.3459 (grouped CV), 0.4025 (random test),
  0.2297 (unseen period) and 0.3299 (threshold retuned on that period).

## 6. Traps and examiner questions
**"Why is your test F1 better than your CV F1?"** Because the test half of a random split shares days
with the training half, so it is an easier sample than a grouped fold. The grouped 0.3459 is the
pessimistic estimate and the unseen-period 0.2297 is the honest forecast.
**"Is 0.4025 good?"** At an 18.6% base rate, with schedule-only features, it is a usable triage signal:
it catches 62.5% of late flights in the top 39% of the risk ranking. It is not a good *probability* and
we never present it as one.
**"Why not lower the threshold to catch more delays?"** At 0.05 recall is 1.0 and precision 0.1863 - you
flag every flight. The threshold curve in the notebook is exactly that trade-off; 0.3929 was chosen for
F1 on training scores, and the top-k rule shows what "flag 18.61%" would give (0.3783).
**"Your calibration is off by 25 points - is the model broken?"** No; it is ranking correctly and
mis-scaling. Ranking metrics (ROC-AUC 0.6975, PR-AUC 0.3554) are unaffected by a monotone distortion,
which is why the app shows a score plus a band and never "71% chance".
**"Why did you not tune on the unseen period?"** Because then it would stop being unseen. The retuned
number (0.3299) is reported to show how much of the drop is threshold drift rather than ranking drift.

## 7. Files to study, in reading order
| File | What it is / what to look for | Safe to skim | Time |
|---|---|---|---|
| `reports/06_test_metrics.json` | Every number in this phase, machine-readable | - | 6 min |
| `reports/06_threshold_tradeoff.csv` | Precision/recall/F1 for every cut | - | 3 min |
| `reports/06_calibration.csv` | The ten bins and the gaps | - | 3 min |
| `reports/06_error_by_segment.csv` | 37 segment rows: hour, distance, month, airline | - | 6 min |
| `notebooks/06_evaluation.ipynb` | The confusion matrix, the curve, the segments | - | 12 min |
| `reports/figures/06_estimate_comparison.png` | The four estimates on one chart | - | 2 min |

## 8. Hands-on (verified, under 10 minutes)
```bash
python3 - <<'PY'
import json
m = json.load(open("reports/06_test_metrics.json"))
for k in ("oof", "test_at_oof_threshold", "time_split"):
    d = m[k]
    print(k, {x: d[x] for x in ("f1", "precision", "recall", "roc_auc")})
print("top-k F1:", m["test_at_topk_rule"]["f1"])
print("same-day overlap:", m["same_day_overlap"]["share_of_test_rows_whose_day_is_in_train"])
PY
```
Expected: F1 0.3847 / 0.4025 / 0.2297, top-k 0.3783, overlap 1.0. Read-only.

## 9. Self-test
1. Where did 0.3929 come from, and when was the test set scored?
2. Read the confusion matrix out loud: what does each cell mean?
3. Why is recall more important than precision here?
4. What does the calibration table show, and what do you do about it?
5. Give the four estimates and say which one you would promise a manager.
6. Which segment is worst, and why is that expected?

## Answers
1. From the best F1 point on out-of-fold day-grouped training scores, before the test was touched; the
   test was scored once.
2. 10,765 on-time flights correctly cleared, 5,513 false alarms, 1,395 missed delays, 2,327 delays
   caught.
3. A missed late flight means an unprepared gate; a false alarm costs a second look.
4. That the scores are systematically too high (a 0.45 score is delayed 21.9% of the time); the
   response is to call them risk scores and to show bands, not probabilities.
5. 0.3459 grouped CV, 0.4025 random test, 0.3783 top-k, 0.2297 unseen period; promise the unseen-period
   number, or a range 0.23-0.40.
6. The 00-05 hour band, recall 0.3043; expected, because the model's main signal is hour-of-day
   accumulation and that band is almost empty of flights (519 of 20,000).

## 10. Explain it in 2 minutes
"The threshold is 0.3929, chosen on training scores before the test was opened. On the 20,000 held-out
flights the model gets F1 0.4025: it flags 39% of flights and catches 62.5% of the delays, so two out of
three alerts are false alarms - which is the right trade when a missed late flight costs more than a
wasted look. Precision 0.2968, recall 0.6252, ROC-AUC 0.6975, PR-AUC 0.3554. The scores are not
probabilities: a flight scored 0.45 is delayed 22% of the time, so the app calls it a risk score. The
error analysis shows where the model is weak - the small hours, where recall falls to 0.30, and
September-October, where the base rate collapses. And the number that keeps us honest is the unseen
period: the same model, the same threshold, the last two months of the year, F1 0.2297. That is what a
real forecast looks like, and it is the number I would promise."
