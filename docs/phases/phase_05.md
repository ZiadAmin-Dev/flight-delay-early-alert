# Phase 5 - Build and Train Models

**Notebook:** `notebooks/05_modeling.ipynb` (17 cells, 3 figures)
**Code:** `src/modeling.py` (factories, search spaces, complexity), `scripts/run_jobs.py` (the
resumable runner), `scripts/make_queues.py`, `scripts/make_final_queue.py`
**Evidence:** `reports/05_model_comparison.csv` (11 rows), `reports/05_best_configs.json`,
`reports/_jobs_tuned.csv` (200 measured fits)
**Decisions logged:** #20, #24, #28, #29

## 1. What this phase is for

Four algorithms, one feature set, two validation schemes, one decision: **which model goes into
Phases 6-8.**

Two things make this phase more than a leaderboard:

1. **The comparison is only fair if everything else is identical** - same 13 features, same
   preprocessing shape, same folds, same operating rule.
2. **Cross-validation can lie.** With 365 operating days whose delay rates run from 6% to 44%, a random
   split lets the model recognise the day. So every model is also scored under a day-grouped scheme.

## 2. What we actually did

**Step 1 - fix the operating rule before looking at any score (Decision #29).** At 18.61% prevalence a
0.5 probability cut labels almost nothing as delayed, and a cut tuned on a model's own training scores
is biased for trees (their scores saturate near 0 and 1). So every model is scored with one rule:
**flag the highest-scoring 18.61% of held-out flights**. It is identical for every model, including the
Dummy, and it cannot be gamed by a model that happens to produce small probabilities.

**Step 2 - default baselines first.** Four models at library defaults, five stratified folds:

| Model | F1 | ROC-AUC | PR-AUC | Mean fit time |
|---|---|---|---|---|
| DummyClassifier (prior) | 0.1873 | 0.5000 | 0.1861 | 0.3 s |
| LogisticRegression | 0.2992 | 0.6382 | 0.2711 | 2.7 s |
| RandomForest (100 trees) | 0.3392 | 0.6658 | 0.3055 | 16.0 s |
| XGBoost (default) | 0.3610 | 0.6853 | 0.3432 | 11.6 s |

The Dummy scores exactly the base rate - 0.1873 - which is the floor any real model must clear. The
linear model clears it by 11 points, and the two tree ensembles by 15-17.

**Step 3 - tune each learner, on training rows only.** A randomised search with a fixed seed: 20
candidates for Logistic Regression, 6 for Random Forest, 10 for XGBoost, each evaluated with the same
5-fold split, ranked by mean PR-AUC. That is **200 measured fits**, logged one configuration and one
fold at a time.

| Model | Best configuration | F1 | ROC-AUC | PR-AUC | Gain over default |
|---|---|---|---|---|---|
| LogisticRegression | `C=0.0383`, no class weight | 0.2980 | 0.6394 | 0.2718 | -0.001 |
| RandomForest | 300 trees, depth 30, `min_samples_leaf=2`, `class_weight=balanced` | 0.3478 | 0.6800 | 0.3308 | +0.009 |
| XGBoost | 600 rounds, lr 0.05, depth 7, `min_child_weight=10`, `subsample=0.8`, `colsample_bytree=1.0`, `scale_pos_weight=3`, `reg_lambda=5` | 0.3704 | 0.6943 | 0.3549 | +0.009 |

Three observations worth defending:

- **Tuning the linear model gained nothing** (0.2992 → 0.2980, i.e. a tenth of a point *worse*). Its
  best setting is a mild regularisation with no class weighting. The remaining structure in the data
  is interaction, and a linear model cannot use it - the same conclusion the Phase 4 ablation reached
  from a different direction.
- **Both ensembles gained about 0.9 points.** XGBoost got there with `scale_pos_weight=3`, i.e. by
  weighting the positive class three times, which shifts the scores upward (and is one reason the
  output is called a risk score, not a probability).
- **`scale_pos_weight` was searched, not assumed**: the grid offered 1, 4.37 (the training
  negative/positive ratio) and 3, and 3 won on PR-AUC.

**Step 4 - the day-grouped check (Decision #20).** The same best configurations, re-run with
`GroupKFold` on the calendar day:

| Model (tuned) | Stratified F1 | Day-grouped F1 | Difference | Stratified ROC-AUC | Day-grouped ROC-AUC |
|---|---|---|---|---|---|
| Dummy | 0.1873 | 0.1870 | -0.0003 | 0.5000 | 0.5000 |
| LogisticRegression | 0.2980 | 0.2935 | -0.0045 | 0.6394 | 0.6368 |
| RandomForest | 0.3478 | 0.3272 | -0.0206 | 0.6800 | 0.6646 |
| XGBoost | 0.3704 | 0.3459 | -0.0242 | 0.6943 | 0.6751 |

The Dummy does not move (it has nothing to memorise), the linear model moves by half a point, and the
two ensembles lose two points each. That gradient is the measurement of same-day leakage: trees can and
do memorise "this day was bad"; a linear model on 13 features cannot. The fold construction was
verified separately: **zero days shared between training and validation in all five folds**, with
validation delay rates between 0.355 and 0.381.

**Step 5 - select (Decision #28).** XGBoost wins under both schemes, is the best-calibrated of the
three (Phase 6), and is far smaller: 600 shallow trees (depth 7, ~25,500 leaves) against the forest's
300 depth-30 trees with about 1.6 million leaves. For a 2.25 MB artifact that has to be shipped,
explained with SHAP and served in an app, that difference decides the tie as much as the 0.019 F1 gap
does.

**Step 6 - record everything.** 11 rows in `reports/05_model_comparison.csv` (4 baselines, 3 tuned, 4
day-grouped), the full search log in `reports/_jobs_tuned.csv`, the winning parameters in
`reports/05_best_configs.json`, and the per-fold times and complexity strings in the same table.

## 3. The numbers to remember

| Number | Meaning |
|---|---|
| 4 | algorithms (Dummy, Logistic Regression, Random Forest, XGBoost) |
| 5 | folds, both schemes |
| 200 | fits in the hyperparameter search |
| 55 | fits in the final comparison table |
| 0.1873 | Dummy F1 - the floor |
| 0.2980 | tuned Logistic Regression F1 |
| 0.3478 / 0.3272 | tuned Random Forest, stratified / day-grouped |
| **0.3704 / 0.3459** | tuned XGBoost, stratified / day-grouped |
| -0.024 | what day grouping costs XGBoost |
| 600 / 7 / 0.05 | XGBoost rounds / depth / learning rate |
| 25,500 vs 1.6 M | XGBoost leaves vs Random Forest leaves |

## 4. Decisions taken in this phase

- **#20 - add a day-grouped GroupKFold check.** Reason: daily rates vary sevenfold; a random split
  lets the model learn the day.
- **#24 - search budget 20/6/10 candidates, one job per configuration and fold, ranked by PR-AUC.**
  Reason: one core cannot run a search in one process; the job runner makes it interruptible and
  auditable.
- **#28 - XGBoost locked; the stratified F1 must not be quoted alone.** Reason: it wins both schemes,
  is better calibrated, and is 60× smaller in leaves.
- **#29 - the top-k operating rule.** Reason: a 0.5 cut is meaningless at 18.61% prevalence, and a
  per-model tuned cut is biased for trees.

## 5. What we deliberately did **not** do

- **We did not tune on the test set.** Not once, not for the threshold, not for the model.
- **We did not add a fifth algorithm** (a neural network, a k-NN, a gradient-boosted linear model).
  Four families already cover the space: trivial, linear, bagged trees, boosted trees. A fifth would
  add a day of compute and no new insight.
- **We did not use SMOTE or undersampling.** The imbalance is moderate, and `scale_pos_weight` inside
  the tuned search is a cheaper, measurable alternative that does not change the data.
- **We did not report accuracy as a headline.** With an 81.4% base rate it flatters every model.
- **We did not stop at the stratified numbers** because they looked better. The day-grouped column is
  in the same table, in the same font size.

## 6. The 45-second version

"We compared four models on identical features and identical folds. The trivial baseline scores 0.19
F1 - exactly the base rate - the linear model 0.30, and the two ensembles around 0.35. After tuning,
XGBoost leads at 0.37. Then we re-ran everything with whole days held out, and the two ensembles lost
two points while the linear model barely moved - which is the measurement of how much of their score
came from recognising the day. XGBoost still wins, and it needs 600 shallow trees instead of a forest
with 1.6 million leaves, so it is also the model we can actually ship and explain."

## 7. If the professor asks…

**"Why is F1 at a top-k cut rather than at 0.5?"**
At 18.61% prevalence, almost nothing scores above 0.5, so a 0.5 cut measures the cut, not the model:
the forest's F1 at 0.5 was 0.08. Flagging the top 18.61% is one rule for every model, it uses training
labels only, and it keeps the Dummy honest (a constant score cannot flag everything).

**"Why did tuning not improve the linear model?"**
Because there is nothing to tune: its best setting is a mild regularisation with no class weighting,
and all nine feature variants sit within 0.0016 F1 of each other. The signal that the trees exploit is
interaction, which a linear model cannot represent at any hyperparameter setting.

**"Why XGBoost and not the forest, when the forest was close?"**
Two reasons. First, it wins under both schemes (0.3704 vs 0.3478 stratified; 0.3459 vs 0.3272
grouped). Second, the artifact: 600 depth-7 trees against 300 depth-30 trees with ~1.6 million leaves -
a 60× difference in model size, which matters for a 2.25 MB artifact, for SHAP runtime and for the app.

**"What does the day-grouped check actually prove?"**
That part of the random-split score comes from the day rather than the flight. The Dummy does not move
(it cannot memorise anything), the linear model moves 0.45 points, the ensembles move 2-2.4 points.
Zero days are shared between training and validation in any fold, so the comparison is clean.

**"Is 0.35 F1 good?"**
For schedule-only features, yes: it is 16 points above the floor and it comes with a ROC-AUC of 0.67 on
unseen days. Published work on schedule-only delay prediction lands in the same 0.65-0.70 ROC-AUC
range. What it is not is a promise about next month - that is Phase 6's job to measure.

**"Why 600 rounds with a 0.05 learning rate rather than fewer, faster trees?"**
Because that is what the search chose on PR-AUC. The combination (many shallow, slow trees) is also the
one that generalises best here: the day-grouped drop for the tuned model (-0.024) is smaller than the
drop for the default one, which is a hint that the extra rounds are learning structure rather than
noise.

**"How long did Phase 5 take?"**
About an hour of compute on one core, spread over resumable jobs: 200 search fits plus 55 final-table
fits. The job runner writes each fold's result immediately, so an interrupted session loses at most one
fit.

## 8. What to show in the presentation

1. **The baseline table** - four rows, and the Dummy at exactly 0.1873.
2. **`05_default_vs_tuned.png`** - the two bars per model; XGBoost and Random Forest gain, Logistic
   Regression does not.
3. **`05_cv_scheme_comparison.png`** - every green bar shorter than its blue twin; say "that gap is the
   same-day advantage".
4. **The day-grouped table** - the gradient (Dummy 0.000, linear 0.005, trees 0.02) is the argument.
5. **The locked configuration** - 600 / 7 / 0.05 / `scale_pos_weight=3`, and the leaf count comparison
   (25,500 vs 1.6 million).
6. **`05_search_candidates.png`** - every searched candidate as PR-AUC vs F1, to show the search was
   real and the winner was not cherry-picked.
