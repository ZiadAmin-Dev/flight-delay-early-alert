# Phase 05 - Build and Train Models

## 1. In one sentence (with an everyday analogy)
Four estimators, the same data, the same folds - like having four different doctors read the same scan
and comparing their diagnoses, instead of trusting the first one.

## 2. Why this phase exists
Two questions must be answered with measurements: **which algorithm** deserves to be the model, and
**how honest** the validation number is. The second is the harder one, because a random split lets the
same day appear on both sides, and days differ enormously in this data.

## 3. Concepts you must understand first
- **Baseline first**: fit every model with library defaults before tuning, so the improvement from
  tuning can be separated from the choice of library.
- **StratifiedKFold**: five folds that preserve the 18.61% rate in each.
- **GroupKFold by day**: five folds that never put the same calendar day in training and validation.
- **PR-AUC**: precision-recall area, the right ranking metric when the positive class is 18.6%.
- **Randomised search**: sample configurations instead of exhausting a grid, with a fixed budget.
- **Complexity**: how big the fitted model is (nodes, leaves, trees), not how clever it sounds.

## 4. What we actually did, step by step
1. **Defaults, five stratified folds** (`reports/05_model_comparison.csv`, stage `baseline`):

   | Model | F1 | ROC-AUC | PR-AUC | fit time |
   |---|---|---|---|---|
   | Dummy (prior) | 0.1873 | 0.500 | 0.1861 | 0.3 s |
   | Logistic Regression | 0.2992 | 0.6382 | 0.2711 | 2.8 s |
   | Random Forest (100 trees) | 0.3392 | 0.6658 | 0.3055 | 16.6 s |
   | XGBoost (100 rounds) | 0.3610 | 0.6853 | 0.3432 | 5.7 s |

2. **Randomised search**, 200 measured fits, ranked by mean PR-AUC. Winners: Logistic Regression
   `C=0.038`; Random Forest 300 trees, depth 30, `min_samples_leaf=2`, balanced class weight; XGBoost
   600 rounds, depth 7, learning rate 0.05, `subsample=0.8`, `scale_pos_weight=3`, `reg_lambda=5`,
   `min_child_weight=10`.
3. **Tuned, five stratified folds** (`reports/05_model_comparison.csv`, stage `tuned`):
   Logistic **0.2980** / ROC 0.6394, Random Forest **0.3478** / ROC 0.6800, XGBoost **0.3704** /
   ROC 0.6943 / PR 0.3549.
4. **Day-grouped re-run** of the three finalists (`stage grouped`): Logistic 0.2935, Random Forest
   **0.3272**, XGBoost **0.3459** (ROC 0.6751, PR 0.3227). Every model drops; the trees drop most.
5. **Cost and complexity**: XGBoost 31.6 s per fit and 49,950 nodes / 25,275 leaves; Random Forest
   34.7 s per fit and 865,931 leaves; Logistic 1.8 s per fit and 286 coefficients.
6. **Selected XGBoost** and wrote the configuration to `reports/05_best_configs.json`.

## 5. Decisions made in this phase
- **#20** Run a `GroupKFold` by calendar day alongside `StratifiedKFold`; report both, quote the grouped
  one.
- **#24** Search budget of 20 Logistic Regression, 6 Random Forest and 10 XGBoost candidates (40 measured
  configurations, 200 fits), every fit a resumable job, ranked by PR-AUC rather than F1.
- **#29** The operating rule for comparing models is "flag the top 18.61% of flights", not "score above
  0.5" - at this prevalence a 0.5 cut flags almost nothing.
- **#41** (added later) Candidates ranked by mean PR-AUC, because F1 at any cut depends on the cut.
- The **selection itself** (XGBoost, best in both schemes, 49,950 nodes and a 2.25 MB artifact against
  the forest's 865,931 leaves) is recorded in report section 6.5 and `reports/05_best_configs.json` rather
  than as a separate numbered decision.

## 6. Traps and examiner questions
**"Tuning made Logistic Regression slightly worse - why?"** Because the search space included a
regularisation strength that fits the training folds a little less well; 0.2980 against 0.2992 is
within one standard deviation (0.008), so it is noise. The honest reading: tuning did nothing for the
linear model, and everything for the trees.
**"Why is the day-grouped score the one you quote?"** Because 100% of test days also appear in
training under a random split, and 5.37% of the delay variance is between days. The grouped number is
what you would get on a future day.
**"Why not just use the best model from the random split?"** It is the same model - the ranking does
not change between schemes (XGBoost > Random Forest > Logistic in both). Only the level changes.
**"Isn't 0.35 F1 low?"** At an 18.6% base rate with schedule-only features it is a real signal: ROC-AUC
0.67 and PR-AUC 0.33 against a 0.186 baseline. The label is mostly set by weather and by the aircraft's
earlier legs, neither of which is in the schedule.
**"What is `scale_pos_weight=3`?"** A weight that makes each positive example count three times, which
shifts the model towards recall. It was searched, not assumed: 3 beat 1 and 4.37 in validation.

## 7. Files to study, in reading order
| File | What it is / what to look for | Safe to skim | Time |
|---|---|---|---|
| `reports/05_model_comparison.csv` | All 11 rows: baselines, tuned, grouped, with complexity | - | 5 min |
| `reports/05_best_configs.json` | The three winning configurations | - | 2 min |
| `notebooks/05_modeling.ipynb` | Defaults, tuning, the grouped check, the selection | - | 12 min |
| `src/modeling.py` | Estimator factories, search spaces, complexity | - | 6 min |
| `scripts/run_jobs.py` | How 200 fits were produced without losing a session | - | 5 min |
| `reports/figures/05_cv_scheme_comparison.png` | Stratified against grouped, one picture | - | 2 min |

## 8. Hands-on (verified, under 10 minutes)
```bash
python3 - <<'PY'
import pandas as pd
c = pd.read_csv("reports/05_model_comparison.csv")
print(c.pivot_table(index="model", columns="cv_scheme", values="f1_mean").round(4).to_string())
print(c.groupby("stage").size())
PY
```
Expected: a 4 x 3 table with XGBoost highest in both schemes and the grouped column lower everywhere;
11 rows in total. Read-only.

## 9. Self-test
1. Why fit defaults before tuning?
2. What is the difference between StratifiedKFold and GroupKFold here?
3. Give XGBoost's F1 in both schemes and explain the gap.
4. Which model was selected, and on what grounds besides score?
5. Why rank candidates by PR-AUC instead of F1?
6. How many fits did the search cost, and how were they run?

## Answers
1. So the gain from tuning is separated from the gain from changing library; and so a weak tuned model
   cannot hide behind a strong default from another library.
2. Stratified folds mix days; GroupKFold keeps each calendar day entirely in one fold.
3. 0.3704 stratified, 0.3459 grouped; the gap is same-day overlap - the model had seen the day's
   conditions in training.
4. XGBoost: best in both schemes, and 49,950 nodes / 2.25 MB against the forest's 865,931 leaves.
5. PR-AUC does not depend on where the threshold is placed, so it ranks models on ranking quality.
6. 200 fits, each one a resumable job appended to `reports/_jobs_tuned.csv`.

## 10. Explain it in 2 minutes
"Four models on the same 80,000 training flights. Defaults first: dummy 0.1873, logistic 0.2992, forest
0.3392, XGBoost 0.3610 F1. Then 200 randomised fits ranked by PR-AUC: logistic 0.2980, forest 0.3478,
XGBoost 0.3704. Then the check that matters - the same models validated with folds grouped by calendar
day, so the model cannot recognise the day it is being tested on: 0.2935, 0.3272 and 0.3459. Every
model drops, the trees by 2-3 points, and the ordering does not change. XGBoost is locked: best in both
schemes, and a fifth of the forest's size. The number we quote from now on is 0.3459, because that is
the one that survives a future day."
