# Reading the Figures

All figures are in `reports/figures/`, saved by the notebooks.

## `01_target_balance.png`
Two bars: 4,650,569 on time (81.4%) and 1,063,438 delayed (18.6%). This is the base rate every model
must beat; it is also why accuracy is a trap and why a 0.5 cut fails.

## `01_delay_distribution.png`
Arrival delay in 5-minute bins, with a red line at 15 minutes. Most flights arrive a few minutes
early; the mass to the right of the line is the positive class. The long right tail (up to 1,971
minutes) is kept, because the label is a threshold.

## `03_departure_hour_vs_delay.png`
Delay rate by scheduled departure hour. It climbs from 9.0% at 06:00 to 24.5% at 17:00 and stays
high until 21:00. **This is the single most important figure in the project**: delay accumulates
through the operating day, which is why the time-of-day features exist.

## `03_month_and_weekday_vs_delay.png`
Left: 12.4% in October to 23.5% in June. Right: Thursday highest (20.0%), Saturday lowest (16.0%).
Seasonality is real but smaller than the hour effect.

## `03_airline_vs_delay.png`
Delay rate per carrier: HA 11.3% up to NK 29.7%. Airline is a strong categorical feature, but it is
also a proxy for route mix, so the explanation must not call it a cause.

## `03_origin_volume_vs_delay.png`
The 20 busiest origin airports: x is flights per year, y is delay rate. Big hubs are not
automatically the worst; congestion and weather matter more than size.

## `03_daily_delay_rate.png`
One point per day of 2015, from 6.4% (13 October) to 43.7% (30 December). The jaggedness is the reason
we validate by day: a random split would let the model learn a bad day twice.

## `03_delay_cause_breakdown.png`
Share of delay minutes by cause: late aircraft 40.8%, airline 33.0%, air system 23.4%, weather 5.1%.
It explains what the label *means*: an operational cascade, not a weather forecast.

## `03_airport_frequency.png`
Histogram of log10(departures) per airport: a heavy tail. Hundreds of small airports have a few
hundred flights, which is why one-hot encoding merges levels below 0.1%.

## `03_correlation_heatmap.png`
Correlations on the 100,000-flight sample. `is_delayed` correlates most with the hour columns and the
delay itself (which is excluded from the model). Distance and block time correlate with each other,
as they must.

## `04_feature_variants_cv.png`
Horizontal bars, one pair per feature set: Random Forest (blue) and Logistic Regression (red). Read it
as: the forest gains from the engineered minutes and the calendar, the linear model does not move.
`V3_minutes_swap` is the tallest blue bar.

## `05_default_vs_tuned.png`
Default vs tuned F1 for the three real learners. XGBoost and Random Forest gain about 0.9 points;
Logistic Regression gains nothing.

## `05_cv_scheme_comparison.png`
The same four models under StratifiedKFold (blue) and GroupKFold-by-day (green). Every green bar is
shorter: that is the size of the same-day advantage.

## `06_threshold_tradeoff.png`
Precision, recall and F1 against the score cut, with the frozen threshold (0.3929) marked. As the cut
rises, precision rises and recall falls; the F1 curve peaks well below 0.5.

## `06_confusion_matrices.png`
Left: the test confusion matrix at the frozen threshold (TN 10,765, FP 5,513, FN 1,395, TP 2,327).
Right: the top-k operating rule used to compare models (F1 0.3783).

## `06_calibration_curve.png`
Predicted score against observed delay rate. The model line sits below the diagonal everywhere, i.e.
it over-predicts. That is the evidence for calling the output a risk score.

## `06_error_by_hour_band.png`
Recall and false-alarm rate by departure hour band, with the actual delay rate as a dashed line.
Recall climbs from 0.25 to 0.81 across the day: the model is blind to reasons that have not happened
yet.

## `06_estimate_comparison.png`
The four F1 estimates side by side: day-grouped CV, random-split test, unseen period at the frozen
cut, unseen period with a re-tuned cut. This is the figure to show when someone quotes a single
number.

## `07_global_bar.png` and `07_global_beeswarm.png`
Global importance (mean |SHAP|) and the distribution of effects per factor. `day_of_year` and
`dep_minute` dominate; the beeswarm shows the direction (late hours push the score up).

## `07_local_1.png`, `07_local_2.png`, `07_local_3.png`
Waterfall plots for three flights: a high-risk correct flag (0.9155), a missed early-morning delay
(0.3922, just under the cut), and a low-risk flight (0.0381). Red bars push the score up, blue bars
pull it down.

## Additional figures added in the second pass
- `02_cleaning_removed.png` - rows removed by each cleaning rule (cancelled, diverted, invalid).
- `03_delay_histogram_zoom.png` / `03_delay_histogram_log.png` - the delay distribution near the
  15-minute rule and on a log scale, to show the length of the tail.
- `03_departure_hour_boxplot.png` - delay distribution per departure hour (100k sample); the median
  climbs and the spread widens through the day.
- `03_hour_weekday_heatmap.png` - delay rate for every hour x weekday cell; late afternoon and
  evening cells are darkest on every weekday.
- `03_monthly_volume.png` - flights per month, to separate volume from delay rate.
- `03_airline_volume_vs_rate.png` - carrier size against delay rate: size is not the same as lateness.
- `03_origin_top20.png` - the 20 busiest origin airports with their delay rate and volume.
- `03_distance_vs_delay.png` - distance distribution and delay rate per distance band.
- `03_blocktime_vs_distance.png` - the two route features against each other (they are strongly
  related, which is why they are not both needed for the same purpose).
- `05_search_candidates.png` - every searched hyperparameter candidate plotted as PR-AUC against F1.
- `06_estimate_comparison.png` - the four F1 estimates side by side (the figure to show when someone
  quotes one number).
- `07_dependence_dep_minute.png` - SHAP value against the departure minute: the score rises as the day
  progresses.

---

## 7. Figure by figure: what to say when it is on screen

| Figure | One sentence to say | The number to quote |
|---|---|---|
| `01_target_balance.png` | "One in five flights is late, so accuracy is not our metric." | 18.61% vs 81.39% |
| `01_delay_distribution.png` | "Most flights are early; the tail is what operations feels." | 6,089 flights over 6 h late |
| `02_cleaning_removed.png` | "We removed only flights that never arrived." | 105,072 of 5,819,079 (1.81%) |
| `03_delay_histogram_zoom.png` | "The 15-minute line sits just above the bulk of the distribution." | - |
| `03_delay_histogram_log.png` | "On a log scale the middle range is close to straight: a heavy tail." | - |
| `03_departure_hour_vs_delay.png` | "Risk climbs all day as delays accumulate through the rotation." | 9.0% at 06:00 vs 24.5% at 17:00 |
| `03_departure_hour_boxplot.png` | "The spread grows with the hour, not just the mean." | - |
| `03_hour_weekday_heatmap.png` | "Every weekday shows the same climb; weekends start calmer." | - |
| `03_month_and_weekday_vs_delay.png` | "Season moves the rate more than weekday does." | Sep 13.0% vs Jun 23.5% |
| `03_monthly_volume.png` | "Volume does not explain the seasonal rate." | - |
| `03_daily_delay_rate.png` | "Days are not interchangeable - this is why we group folds by day." | 0% to 56.67% daily, 5.37% between-day variance |
| `03_airline_vs_delay.png` | "Carriers differ by roughly two to one." | HA 11.3% to NK 29.7% |
| `03_airline_volume_vs_rate.png` | "The busiest carrier is not the worst one." | WN 1.24 M flights, 19.0% |
| `03_origin_volume_vs_delay.png` | "Airport size and airport risk are only loosely related." | - |
| `03_origin_top20.png` | "The busiest origins, with rate beside count." | - |
| `03_distance_vs_delay.png` | "Distance barely moves the rate - it is not a predictor." | 18.36% under 400 mi vs 17.94% above 2,000 |
| `03_blocktime_vs_distance.png` | "Block time and distance are near-collinear, as expected." | - |
| `03_delay_cause_breakdown.png` | "The causes sum to the label; late aircraft and carrier dominate." | 24.96 M and 20.17 M minutes |
| `03_correlation_heatmap.png` | "No pair is above 0.9, so nothing must be dropped for collinearity." | - |
| `04_feature_variants_cv.png` | "Nine feature sets measured; the forest separates them, the linear model cannot." | 0.3429 vs 0.2874 |
| `05_default_vs_tuned.png` | "Tuning helped the trees and did nothing for the linear model." | LR 0.2992 -> 0.2980 |
| `05_cv_scheme_comparison.png` | "Every model drops when folds are grouped by day." | 0.3704 -> 0.3459 |
| `05_search_candidates.png` | "The search landed in a cluster; the model class mattered more than the settings." | 40 configurations, 200 fits |
| `06_confusion_matrices.png` | "Two out of three alerts are false alarms, by design." | [10765, 5513, 1395, 2327] |
| `06_threshold_tradeoff.png` | "This is the trade-off we chose from, and where 0.3929 sits on it." | precision 0.2968 / recall 0.6252 |
| `06_calibration_curve.png` | "Scores are too high to be probabilities, so we call them risk scores." | gap -0.05 to -0.26 |
| `06_estimate_comparison.png` | "Four estimates, one model - quote all four." | 0.3459 / 0.4025 / 0.2297 / 0.3299 |
| `06_error_by_hour_band.png` | "Recall tracks the base rate: strong in the evening, weak before dawn." | 0.3043 vs 0.8116 |
| `07_global_bar.png` | "Two features carry most of the model: day of year and departure minute." | 0.31148 / 0.29196 |
| `07_global_beeswarm.png` | "Direction as well as size - later in the day pushes risk up." | - |
| `07_dependence_dep_minute.png` | "The relationship is monotone through the day, which matches the EDA." | - |
| `07_local_1.png` | "One flight's itemised bill: what raised the score and what lowered it." | - |
| `07_local_3.png` | "A flight the model got wrong - included on purpose." | score below 0.3929, arrived late |

## 8. Three ways to get a figure question wrong

1. **Reading a count as a rate.** "Atlanta is the most delayed airport" - it is the busiest. Say the rate.
2. **Quoting the mean delay.** The mean is a few minutes because most flights are early; the operation
   cares about the share above 15 minutes.
3. **Presenting the calibration curve as a failure.** It is a deliberate choice: ranking is what the
   decision needs, and the score is labelled accordingly.
