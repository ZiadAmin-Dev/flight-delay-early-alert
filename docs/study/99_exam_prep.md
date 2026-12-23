# Exam Prep - 20 questions with short answers

1. **What is the label?** `is_delayed` = arrival 15+ minutes late. 18.61% of cleaned flights.
2. **What is the prediction moment?** Schedule publication, before the day of operation.
3. **Name three forbidden columns and why.** `DEPARTURE_DELAY` (observed on the day), `ARRIVAL_DELAY`
   (the label's source), the five delay causes (they sum exactly to the delay).
4. **How many rows survive cleaning?** 5,714,007 of 5,819,079 (cancelled 89,884, diverted 15,187, one
   invalid arrival time).
5. **What did the EDA find?** Delay accumulates through the day (9.0% at 06:00 to 24.5% at 17:00);
   seasonality 12.4-23.5%; daily rates 6.4-43.7%; carrier spread 11.3-29.7%; distance matters little.
6. **Why 13 features?** Nine variants were measured; `V3_minutes_swap` won (Random Forest F1 0.3429).
   The two raw clock columns were redundant with the minute versions.
7. **Which features are engineered?** `dep_minute`, `arrival_minute`, `dep_hour`, `is_weekend_flight`,
   `day_of_year` (plus `is_peak_hour`, rejected).
8. **Why is `is_peak_hour` rejected?** V2 scored below V1 for both learners; `dep_hour` already lets
   the model cut the day itself.
9. **Which models were compared?** Dummy, Logistic Regression, Random Forest, XGBoost - same features,
   same folds.
10. **Which won, and by how much?** XGBoost: F1 0.3704 (stratified) / 0.3459 (day-grouped) against
    0.3478 / 0.3272 for the forest and 0.2980 for the linear model.
11. **What is the day-grouped check?** 5-fold CV where every flight of a calendar day stays in one
    fold, so the model is scored on unseen operating days. It costs 1-2 F1 points.
12. **Why does a 0.5 cut fail?** At 18.6% prevalence almost nothing scores above 0.5, so recall and F1
    collapse (0.08 for the forest). We flag the top 18.61% instead, and fix the reporting threshold
    from out-of-fold scores (0.3929).
13. **How was the threshold chosen?** Maximising F1 on day-grouped out-of-fold scores from the 80,000
    training rows, before the test set was scored.
14. **What are the four reported numbers?** Day-grouped CV 0.3459, random-split test 0.4025, unseen
    period 0.2297, unseen period with a re-tuned cut 0.3299.
15. **Are the scores calibrated?** No: every calibration bin over-predicts by 5-25 points, Brier
    0.1729. That is why the app says "risk score".
16. **Where does the model fail?** Early morning (recall 0.25 for 06:00-09:59) and on a later period
    (ROC-AUC 0.5936 against 0.6975). Both are consequences of schedule-only features.
17. **What does SHAP say?** `day_of_year` 0.311, `dep_minute` 0.292, `AIRLINE` 0.161, then the
    airports; stable across segments (Spearman 0.978). Association, not causation.
18. **Why not `shap.TreeExplainer`?** It cannot parse this xgboost version's saved booster config;
    `pred_contribs=True` gives the same TreeSHAP values, verified by margin reconstruction (3.3e-06).
19. **What is in the artifact?** The fitted pipeline (preprocessing + XGBoost, 2.25 MB) and a metadata
    JSON with features, categories, defaults, threshold and metrics. It reproduces the Phase 6
    confusion matrix exactly.
20. **What are the limitations?** One year, one country, no weather/rotation/crew/demand data, weak
    early-morning segment, modelling on a 100,000-flight sample, and a score that is a ranking rather
    than a probability.

## Three traps to avoid
- **Do not quote 0.40 alone.** It is the optimistic estimate; the honest range is 0.23-0.33.
- **Do not call the output a probability.** Calibration was checked and it is shifted.
- **Do not say accuracy.** 0.65 accuracy with an 0.81 base rate sounds worse than it is, and the
  metric that matters is F1 on the delayed class.

## If you get a question you cannot answer
Say what you measured and what you did not: "we did not test that; the closest evidence we have is X,
which suggests Y." That is always better than inventing a number.

---

## 5. The drill: answer these out loud, in under 30 seconds each

1. What is the label, and why that threshold?
2. What is the prediction moment, and what does it forbid?
3. Why can you not use the five delay-cause columns?
4. Why is accuracy useless here?
5. What does the Dummy model score, and why report it?
6. Why three algorithms and not one?
7. What did tuning change, and what did it not change?
8. What is the difference between your two validation schemes?
9. Which number do you quote as the headline, and why?
10. Where does the threshold come from?
11. Read the confusion matrix.
12. Why is recall more important than precision for this user?
13. Are your scores probabilities? How do you know?
14. Which segment is worst, and why is that expected?
15. What happens on an unseen period?
16. What does SHAP add that the score does not?
17. How do you know the SHAP values are right?
18. What is your top feature, and what is the caveat?
19. What does the app do when the user types an unknown airport?
20. What would you do with another year of data?

## 6. The five sentences that carry the whole defense

1. "We predict, from the published schedule alone, whether a flight will arrive 15 or more minutes late."
2. "The file contains the answer three ways - the delay itself, the arrival timings, and the five cause
   columns that sum to it - so all of those are forbidden, and the guard is code."
3. "Days are not interchangeable: between-day variance is 5.37%, so we validate with folds grouped by
   calendar day and quote 0.3459, not 0.3704."
4. "On the held-out test we get F1 0.4025 at a threshold fixed before scoring; on a two-month period the
   model never saw, 0.2297. Both are in the report, always together."
5. "The output is a risk score, not a probability - a 0.45 score is delayed 22% of the time - and the app
   shows the three factors behind it."

## 7. Numbers you may be asked to defend, with their source

| Number | Source file |
|---|---|
| 18.61% | `data/processed/full_data_scan.json` |
| 105,072 removed | same |
| 0.1873 / 0.2980 / 0.3478 / 0.3704 | `reports/05_model_comparison.csv` |
| 0.3459 day-grouped | same |
| 0.3929 threshold | `reports/06_test_metrics.json: oof.threshold` |
| 0.4025 / 0.2968 / 0.6252 / 0.6975 | same, `test_at_oof_threshold` |
| [10765, 5513, 1395, 2327] | same |
| 0.2297 / 0.3299 unseen period | same, `time_split` |
| 0.31148 / 0.29196 / 0.16128 | `reports/07_shap_summary.json` |
| 3.31e-06 reconstruction | same |
| 0.978 stability | notebook 07 output |
| 8/8 tests | `python3 tests/test_app.py` |

## 8. If you forget everything else

Say this: *"Schedule-only, 18.6% base rate, day-grouped F1 0.35, held-out 0.40, unseen period 0.23, risk
score not probability, explained with SHAP and served in an app that has eight passing tests."*
