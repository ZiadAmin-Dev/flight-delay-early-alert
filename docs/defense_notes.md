# Defense Notes - likely questions and honest answers

**Q1. What exactly does the model predict?**
`is_delayed = 1` when a flight arrives 15 or more minutes after its scheduled arrival time. That is
the standard industry definition, not a number we invented (Decision #6). Cancelled and diverted
flights are excluded because they never arrive.

**Q2. Why is your F1 only about 0.35-0.40?**
Because the features are the published schedule and nothing else. Real delay prediction gains most
of its power from weather, aircraft rotations, crew state and air-traffic flow, which we do not
have. Published work on schedule-only features lands in the same 0.65-0.70 ROC-AUC range. We beat
the Dummy (0.187) and the tuned linear model (0.298) clearly, and we say plainly that 0.40 is not a
next-month promise.

**Q3. Which number should we quote?**
Four, together (Decision #28): day-grouped CV 0.3459, random-split test 0.4025, unseen Nov-Dec
period 0.2297 at the frozen threshold, and 0.3299 with a threshold re-tuned on that period. The
honest planning range for a future period is 0.23-0.33.

**Q4. Why is the random-split test higher than the grouped CV?**
Every test flight shares its calendar day with training flights (share = 100%). Weather systems,
congestion and crew rotations are shared within a day, so the model partly recognises the day
rather than the flight. Grouping by day removes that advantage and costs about 2.4 F1 points.

**Q5. Why not a time-based split as the primary split?**
We do both: the primary split is stratified so that every model sees the same class balance, and the
time-based period test is reported as the pessimistic estimate. Making the time split primary would
leave only November-December for testing and would confound the comparison with a much smaller,
quieter period.

**Q6. Why 15 minutes?**
It is the BTS/industry definition of a late arrival. It also produces a workable 18.6% positive
rate. A 5-minute rule would label half the flights late; a 30-minute rule would hide real delays.

**Q7. Why is the threshold 0.3929 and not 0.5?**
A 0.5 cut flags almost nothing at 18.6% prevalence, so F1 collapses (0.08 for the forest). We chose
the threshold by maximising F1 on day-grouped out-of-fold scores from the 80,000 training rows
before the test set was ever scored (Decision #30). 0.3929 gives 62.5% recall at 29.7% precision.

**Q8. What is the top-k rule and why use it?**
For model comparison we flag the highest-scoring share of held-out flights equal to the training
delay rate (18.61%). It is one rule for every model, it cannot be gamed by score scale, and it keeps
the Dummy honest. PR-AUC gives the same ranking without any cut.

**Q9. Why XGBoost and not Random Forest?**
XGBoost wins under both schemes (0.3704 vs 0.3478 stratified; 0.3459 vs 0.3272 grouped), is better
calibrated, and needs 600 shallow trees instead of 300 depth-30 trees with 1.6 million leaves, which
matters for a 2 MB artifact and for SHAP.

**Q10. Why did the Logistic Regression tuning not help?**
Its best candidate was a mild regularisation with no class weighting; the linear model had already
extracted the additive signal, and the remaining structure is interaction (hour × season × route)
that a linear model cannot express. All nine feature variants sit within 0.0015 F1 for LR.

**Q11. Why is `day_of_year` the most important feature?**
It carries the seasonal shape and, because 2015 is a single year, it also lets the model encode
specific periods (a storm week, a holiday peak). That is useful but it is also why the unseen-period
test degrades: a new year has new day-level events.

**Q12. What did you do about leakage?**
Three layers: the forbidden list in `src/config.py`, `assert_no_forbidden` executed in the notebook,
and a data dictionary that states the prediction moment. We also proved the five delay-cause columns
sum exactly to the arrival delay, which is why they are diagnostic only.

**Q13. Are the scores probabilities?**
No. Calibration shows every bin over-predicts by 5-25 points because `scale_pos_weight=3` shifts the
margin. The app calls the output a risk score and says so on screen (Decision #31).

**Q14. Why is recall so bad in the early morning?**
06:00-09:59 flights are late only 10.9% of the time, and when they are, the reason (a mechanical
issue, a late crew, weather) leaves no trace in the schedule. Recall there is 0.25 against 0.81 for
18:00-21:59. It is a structural limit of schedule-only features, not a tuning problem.

**Q15. How did you handle the 592 MB file with one CPU core?**
Three engineering decisions: the full pass runs once in `scripts/build_dataset.py` in 500,000-row
chunks; every model fit is a resumable job in `scripts/run_jobs.py`; and modelling uses a stratified
100,000-flight sample (Decision #38). Cleaning and EDA use all 5.7 million rows, so the descriptive
numbers are exact.

**Q16. Why a sample instead of the full file?**
One XGBoost fit on 4.57 million training rows takes about ten minutes here, so the 255 measured fits
in the project would take days. The sample preserves the delay rate (18.61%) and every airline and
airport. The job runner scales to the full file unchanged on a bigger machine.

**Q17. What would you do with one more month of work?**
Add rolling history (the carrier's on-time rate over the last 7 days on that route, the airport's
departure throughput in the last hour) and weather at origin and destination. Both are legitimate at
schedule time if lagged properly, and both should lift ROC-AUC well above 0.70.

**Q18. Where does SHAP come from if you did not use `shap.TreeExplainer`?**
From XGBoost's own `pred_contribs=True`, which computes the same TreeSHAP values. `TreeExplainer` in
this environment cannot parse the booster's saved config (Decision #32). We verify the values by
checking that base + sum(SHAP) reproduces the margin (error 3.31e-06).

**Q19. What is in the app that is not in the notebook?**
Validation (required fields, unknown categories, same origin and destination, arrival inconsistent
with departure plus block time), the late-evening and early-morning warnings, and the year
extrapolation warning. The scoring path is the same code as training.

**Q20. What are the ethical risks?**
No passenger data is used. Airline and airport correlate with route economics, so a risk score could
be used to deprioritise some routes; that is a business decision, not a model output. The app says
explicitly that staff make the final call, and the report's limitations section repeats it.
