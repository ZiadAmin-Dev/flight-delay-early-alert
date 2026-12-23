# Phase 03 - Exploratory Data Analysis

## 1. In one sentence (with an everyday analogy)
EDA is the part where we look at the data the way a doctor looks at a chart before ordering tests: we
are looking for patterns strong enough to change what we do next.

## 2. Why this phase exists
A model can be fitted without EDA, and it will be a worse model. EDA here had three jobs: find the
patterns that deserve a feature (the hour of day, the season, the day-level shocks), find the patterns
that look strong but are traps (distance, airport size), and check the assumptions the later phases
depend on (class balance per segment, correlation between the numeric features).

## 3. Concepts you must understand first
- **Rate vs count.** Big airports have more delays simply because they have more flights. Every
  comparison of volume must be paired with a rate, otherwise the chart measures traffic.
- **Confounding.** The hour effect and the season effect overlap: summer evenings are both busy and
  stormy.
- **Accumulation.** A delay that starts in the morning cascades; the hour effect is mostly this.
- **Reading a distribution.** Arrival delay is heavily right-skewed; the log view shows the shape, the
  zoom view shows the bulk near zero.
- **Full file vs sample.** Rates are computed on all 5,714,007 rows by chunked aggregation; plots that
  need individual points use a fixed 100,000-flight sample, and each such figure says so.

## 4. What we actually did, step by step
1. **Univariate**: delay distribution (raw, log, zoomed), target balance, monthly volume, airport
   frequency, block time vs distance.
2. **Bivariate**: departure hour vs delay rate (the strongest single pattern), month and weekday vs
   delay, airline vs delay with volume beside it, origin airport volume vs rate, distance vs delay.
3. **Multivariate**: hour x weekday heatmap, correlation matrix of the numeric features, delay-cause
   breakdown for the delayed flights only.
4. **Day-level**: the daily delay rate across all 365 days, which is where the shocks show up - the
   worst day is far above the mean, and the between-day variance is **5.37%** of the total
   (`reports/06_test_metrics.json`, `same_day_overlap`), which is what later motivates day-grouped
   validation.
5. Quantified the six findings and tied each to a decision.

**The six findings (each one changed a decision):**
- **Hour accumulation.** The delay rate climbs from **8.86%** in the 00-05 band to **26.16%** in the
  18-21 band (`reports/06_error_by_segment.csv`, test sample). -> `dep_minute`, `is_peak_hour`
  (Decision #22).
- **Season.** September and October are the calmest months in the test sample (12.76% and 11.92%),
  February the most delayed (22.41%) with a 56.6% false-alarm rate. -> `day_of_year` kept (Decision
  #26) and the unseen-period test in Phase 06.
- **Day-level shocks.** Daily rates range from 0% to 56.67% across the 365 days; between-day variance
  is 5.37%. -> day-grouped validation (Decision #20).
- **Carrier spread.** Delay rate runs from **13.33% (DL)** to **30.10% (NK)** in the test sample, while
  WN carries the most flights (4,362 of 20,000). -> `AIRLINE` as a feature, with volume always shown
  next to rate (Decision #26).
- **Distance is weak.** Delay rate is 18.36% under 400 miles and 17.94% above 2,000 - almost flat. ->
  distance kept for `SCHEDULED_TIME`'s sake, not because it predicts (Decision #25).
- **The delay causes are concentrated.** On delayed flights the five cause columns add up to the delay
  exactly, and late-aircraft plus carrier delay dominate - which is why the app speaks in terms of
  "the day" and "the departure time", not in terms of causes it cannot see (Decision #17, #33).

## 5. Decisions made in this phase
- **#19** All EDA rates from the full cleaned file; plots from a fixed sample, labelled.
- **#22** `dep_minute` and `is_peak_hour` are worth engineering - the hour effect is the largest.
- **#26** Feature set goes to `V3_minutes_swap`; `day_of_year` stays because dropping it costs 2.2 F1
  points in the ablation.
- **#27** Drop `is_peak_hour` after the ablation (it adds nothing over `dep_minute`).
- **#20/#28** Day-grouped validation, because days differ sevenfold in delay rate.

## 6. Traps and examiner questions
**"Isn't the hour effect just 'later in the day is worse' - trivial?"** It is real and it is the largest
single effect: the model's second most important feature is `dep_minute`. It is not trivial for
operations, because it says the risk of a flight is largely set by where it sits in the day's rotation.
**"You kept `day_of_year` - isn't that overfitting to 2015?"** Partly, yes. It carries seasonality and
2015's own events; that is exactly why Phase 06 measures an unseen period, and why the report always
quotes the weaker period number.
**"Distance barely matters - why keep it?"** It carries the block time, and it is a legitimate schedule
fact; the ablation shows the set without it is worse.
**"Why show airline rates if you are not going to blame airlines?"** Because the feature is used and the
user must see that a 30% carrier and a 13% carrier are not the same risk, while the volume column stops
the reader from reading "busiest" as "worst".
**"Why is the delay-cause chart in an EDA of a model that cannot use those columns?"** It is context for
the user-facing wording, and it is where we prove the columns are a decomposition of the label.

## 7. Files to study, in reading order
| File | What it is / what to look for | Safe to skim | Time |
|---|---|---|---|
| `notebooks/03_eda.ipynb` | The 17 figures in order, each with its interpretation cell | Plot code | 15 min |
| `docs/study/03_reading_figures.md` | How to read each figure, and which six to present | - | 8 min |
| `reports/figures/03_departure_hour_vs_delay.png` | The hour effect - the key chart | - | 2 min |
| `reports/figures/03_daily_delay_rate.png` | The 365-day line and the shocks | - | 2 min |
| `reports/figures/03_airline_volume_vs_rate.png` | Volume beside rate | - | 2 min |
| `reports/figures/03_correlation_heatmap.png` | Why the numeric features are not redundant | - | 2 min |

## 8. Hands-on (verified, under 10 minutes)
```bash
python3 - <<'PY'
import pandas as pd
bands = {"00-05":range(0,6),"06-09":range(6,10),"10-13":range(10,14),
         "14-17":range(14,18),"18-21":range(18,22),"22-23":range(22,24)}
d = pd.read_csv("data/processed/flights_model_sample.csv",
                usecols=["SCHEDULED_DEPARTURE","is_delayed"])
d["hour"] = (d.SCHEDULED_DEPARTURE // 100).clip(0, 23)
for name, hrs in bands.items():
    s = d[d.hour.isin(hrs)]
    print(name, len(s), round(s.is_delayed.mean(), 4))
print("overall", round(d.is_delayed.mean(), 4))
PY
```
Expected: the rate rises monotonically to the 18-21 band and overall prints about 0.186. Read-only.

## 9. Self-test
1. Which single feature has the largest effect, and what does it mean operationally?
2. Why is a delay-rate chart by airport misleading without volume?
3. What does "between-day variance is 5.37%" imply for validation?
4. Which two months are calmest, and what does that do to a model trained on the whole year?
5. Why is distance a weak feature?
6. Which finding forced a change in the validation scheme?

## Answers
1. The departure hour (`dep_minute`): the later in the day, the higher the chance of a delay, because
   delays accumulate through the aircraft's rotation.
2. Because big airports dominate counts; rate separates "busy" from "risky".
3. Days are not interchangeable, so random folds leak the day's conditions; validation must group by day.
4. September (12.76%) and October (11.92%); a model trained on the whole year carries the busier
   months' behaviour, which is why the unseen-period estimate (Nov-Dec, F1 0.2297) is the honest one.
5. The delay rate is nearly flat across distance bands (18.36% under 400 miles vs 17.94% above 2,000).
6. The daily delay rate swinging from 0% to 56.67% -> GroupKFold by day (Decision #20).

## 10. Explain it in 2 minutes
"EDA answered one question: what actually drives delay? Four things, in order. The time of day, because
delays accumulate through the aircraft's rotation - the rate goes from about 9% before dawn to 26% in
the evening. The day itself, because 2015 had days that were calm and days that fell apart, and days
account for 5.4% of the variance, which is why we validate by day. The season, which is why day-of-year
stays in the feature set even though it costs us on an unseen period. And the carrier and the airports,
which carry real but smaller information. Distance looked important and is not: the rate is flat across
distance bands. Every one of those findings changed a decision, which is the test of whether EDA earned
its place."
