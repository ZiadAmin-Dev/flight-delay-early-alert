# Glossary - Every Term in Plain English, With One Example From Our Project

Read this once. Every term you will hear in the defense is here, with the number or the flight it refers
to in this project.

## Data and problem terms

**Row / observation.** One scheduled flight leg. *Example: WN flight 1234, ABQ -> DAL, 17 July 2015.*

**Target / label.** The thing being predicted. Ours is `is_delayed`, 1 when `ARRIVAL_DELAY >= 15`.

**Class imbalance.** One class is much rarer than the other. *18.61% delayed against 81.39% on time*, so a
model that always says "on time" is 81% accurate and worthless.

**Base rate / prevalence.** The share of positives before any model. *0.1861.*

**Positive class.** Here: the delayed flight - the thing we want to catch, not the majority.

**Leakage.** A feature that carries information about the answer. *The five delay-cause columns sum
exactly to `ARRIVAL_DELAY` on all 1,063,438 delayed flights.*

**Prediction moment.** The point in time at which the inputs must be knowable. *Schedule publication,
weeks before the flight* - which forbids `DEPARTURE_DELAY`, `TAIL_NUMBER` and everything downstream.

**Identifier.** A column that names a row rather than describing it. *`FLIGHT_NUMBER` (7,190 values),
`TAIL_NUMBER` (4,881 aircraft).*

**Categorical / numeric feature.** A label versus a quantity. *`AIRLINE` is categorical; `DISTANCE` is
numeric.*

**Cardinality.** How many distinct values a categorical column has. *14 airlines, 322 airports.*

**Missing at random vs structural.** Whether a gap is an accident or a fact. *`ARRIVAL_DELAY` missing
105,071 times is structural: those flights never arrived.*

**Outlier.** A value far from the rest. *A flight that arrived 1,971 minutes late (32.8 hours) - kept,
because the label only asks whether the delay reached 15 minutes.*

**Imputation.** Filling a missing value. *We impute nothing: the six missing `SCHEDULED_TIME` rows were
cancelled flights, already removed.*

**Duplicate.** An identical row. *Zero in 5.8 M rows.*

## Validation terms

**Train / test split.** The rows a model learns from and the rows it is scored on. *80,000 / 20,000.*

**Stratified split.** A split that preserves the class rate in both halves. *Both halves sit at 18.61%.*

**Cross-validation (CV).** Fit on k-1 folds, score on the held-out fold, rotate. *Five folds, so every
training row is scored once.*

**Fold.** One of the k parts.

**GroupKFold (by day).** Folds built so that a whole calendar day stays on one side. *Needed because 100%
of test days also appear in training under a random split.*

**Out-of-fold (OOF) scores.** Each training row's score when it was in the held-out fold. *80,000 OOF
scores, used to choose the threshold - never the test set.*

**Overfitting.** Learning the training rows instead of the pattern. *The gap between 0.3704 (random
folds) and 0.3459 (day-grouped folds) is a measurement of it.*

**Hyperparameter.** A setting chosen before fitting. *`max_depth=7`, `learning_rate=0.05`,
`scale_pos_weight=3`.*

**Randomised search.** Sampling configurations instead of exhausting a grid. *200 measured fits.*

**Baseline.** The simplest thing that could work. *Dummy classifier, F1 0.1873.*

**Ablation.** Removing or adding one element at a time and measuring. *Nine feature sets x two learners =
90 fits.*

## Metrics

**Accuracy.** Share correct. *65.46% on the test - and 81.39% for a model that always says "on time", so
accuracy is not our metric.*

**Precision.** Of the flights we flagged, the share that were late. *0.2968: about three in ten alerts are
right.*

**Recall (sensitivity).** Of the late flights, the share we flagged. *0.6252: we catch five in eight.*

**F1.** The harmonic mean of precision and recall. *0.4025 on the test.*

**Confusion matrix.** The four counts. *10,765 true negatives, 5,513 false positives, 1,395 false
negatives, 2,327 true positives.*

**False positive / false negative.** A false alarm / a missed case. *Here a false negative is a gate that
was not warned.*

**ROC-AUC.** Probability that a random late flight scores above a random on-time one. *0.6975.*

**PR-AUC.** Area under the precision-recall curve; the right ranking metric under imbalance. *0.3554
against a 0.1861 baseline.*

**Brier score.** Mean squared error of the scores; a calibration measure. *0.1729.*

**Threshold.** The cut that turns a score into a flag. *0.3929, chosen on OOF scores.*

**Calibration.** Whether a score equals a probability. *Ours does not: a 0.45 score is delayed 21.9% of
the time.*

**Top-k rule.** Flag the riskiest k% instead of using a cut. *Flag 18.61% -> precision = recall = F1 =
0.3783.*

## Model terms

**Estimator / model.** The fitted object that makes predictions.

**Pipeline.** Preprocessing plus model, fitted together so the same steps apply at serving time.

**ColumnTransformer.** Applies different preprocessing to different column groups.

**One-hot encoding.** One 0/1 column per category level. *13 features become 289 columns.*

**`min_frequency`.** Levels rarer than a share are merged into one bucket. *0.001 = 0.1%, so 322 airports
do not become 322 near-empty columns.*

**`handle_unknown="ignore"`.** An unseen category at prediction time becomes all zeros instead of an
error. *Why the app does not crash on an airport it has never seen.*

**StandardScaler.** Rescales a numeric column to mean 0, standard deviation 1. *Used for Logistic
Regression, skipped for trees.*

**Logistic Regression.** A linear model on the log-odds. *F1 0.2980 tuned.*

**Random Forest.** Many decision trees on bootstrapped samples, averaged. *F1 0.3478 tuned, 865,931
leaves.*

**XGBoost / gradient boosting.** Trees added one at a time, each fitting the previous errors. *F1 0.3704
tuned, 600 rounds, depth 7.*

**`scale_pos_weight`.** How much a positive example counts relative to a negative one. *3, searched
against 1 and 4.37.*

**Regularisation.** A penalty on complexity. *`reg_lambda=5`, `min_child_weight=10`.*

**Complexity.** The size of the fitted model. *49,950 nodes / 25,275 leaves for XGBoost.*

**Artifact.** The saved fitted object. *`models/flight_delay_pipeline.joblib`, 2.25 MB.*

## Explainability terms

**SHAP value.** A feature's contribution to one prediction, in log-odds. *`dep_minute` contributes +0.2 for
an evening flight.*

**Base value.** The model's average output before any feature is considered. *-0.3504.*

**Additivity.** Base value + sum of SHAP values = the model's output. *Verified to 3.31e-06.*

**TreeSHAP / `pred_contribs`.** XGBoost's exact algorithm for tree SHAP values, returned directly.

**Global vs local explanation.** Mean absolute SHAP over many rows versus one row's signed values.

**Mean absolute SHAP.** The ranking statistic. *`day_of_year` 0.31148, `dep_minute` 0.29196.*

**Dependence plot.** One feature's SHAP value against its own value.

**Stability.** Whether the ranking survives a change of slice. *Spearman 0.978 between global and
early-morning.*

## Project and operations terms

**Notebook.** The executed analysis document. *Seven of them, figures embedded.*

**Job / queue.** One fit = one job; a queue is a list of jobs run in a resumable loop. *354 fits in
total.*

**Artifact verification.** Reloading the saved model and reproducing the test confusion matrix.
*[10765, 5513, 1395, 2327].*

**AppTest.** Streamlit's headless test harness. *8 checks.*

**Risk score.** What we call the model output, because it is a ranking and not a probability.

**Risk band.** The score bucketed for display (low / medium / high).

**Unseen-period test.** Scoring a period the model never saw, with the same threshold. *Nov-Dec 2015,
16,281 flights, F1 0.2297.*

---

## How to read our code - 12 idioms you will see everywhere

1. **`ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()`** - the notebook finds
   the project root whether it is run from `notebooks/` or from the root.
2. **`sys.path.insert(0, str(ROOT))`** - makes `import src...` work from inside a notebook.
3. **`json.loads((ROOT / "data" / "processed" / "full_data_scan.json").read_text())`** - read the
   full-file evidence once, instead of re-reading 592 MB.
4. **`pd.read_csv(..., dtype=RAW_DTYPES, nrows=1_000_000)`** - the explicit dtype map keeps chunk types
   stable; `nrows` keeps the notebook fast.
5. **`chunksize=500_000` with a loop over aggregates** - how 5.8 M rows are processed in 1 GB of RAM.
6. **`build_preprocessor(*FEATURE_SETS[name])`** - the feature set is a tuple of (numeric, categorical)
   column lists, unpacked into the transformer.
7. **`assert_no_forbidden(features)`** - the leakage guard; it raises rather than warns.
8. **`report` dicts and `.to_frame()`** - every notebook ends a section with a table instead of a print,
   so the output is readable in the saved notebook.
9. **`fig, ax = plt.subplots(figsize=(7.4, 3.6))`** then `fig.savefig(FIG / "...png", dpi=150,
   bbox_inches="tight")` - one figure, saved, and also shown inline.
10. **`reports/_jobs_*.csv`** - the job runner's append-only log; every fit is a row, so a session can
    stop and resume.
11. **`json.dumps(..., indent=1)`** on a metrics dict - the machine-readable summary that the docs quote.
12. **`print(f"{value:,}")`** - thousands separators, because a six-digit count read without them is a
    reading error waiting to happen.
