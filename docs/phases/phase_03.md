# Phase 3 - Exploratory Data Analysis

**Notebook:** `notebooks/03_eda.ipynb` (37 cells, **17 figures embedded**)
**Figures:** `reports/figures/03_*.png`
**Decisions logged:** #19 (findings), and the phase feeds #20, #22, #23, #26, #28

## 1. What this phase is for

EDA has one job in this project: **turn "we think delay depends on X" into a measured statement with
a number attached**, so that Phase 4 can decide which features to build and Phase 5 can decide how to
validate honestly.

It is not a gallery of plots. Every figure in the notebook exists because it answers a question that
changes a later decision:

| Question | Figure | Decision it changed |
|---|---|---|
| When are flights late? | `03_departure_hour_vs_delay.png`, `03_departure_hour_boxplot.png`, `03_hour_weekday_heatmap.png` | the time-of-day features (#22) |
| Does the season matter? | `03_month_and_weekday_vs_delay.png`, `03_monthly_volume.png` | `MONTH` and `day_of_year` stay (#26) |
| Are days interchangeable? | `03_daily_delay_rate.png` | day-grouped CV (#20) and the unseen-period test (#28) |
| Do carriers and airports differ? | `03_airline_vs_delay.png`, `03_origin_top20.png`, `03_origin_volume_vs_delay.png` | categorical features (#26) |
| Does the route length matter? | `03_distance_vs_delay.png`, `03_blocktime_vs_distance.png` | `DISTANCE`, `SCHEDULED_TIME` kept as support |
| What does the label mean? | `03_delay_cause_breakdown.png` | the app's wording, and the "no weather data" limitation |

## 2. What we actually did

**Step 1 - decide the data source for each plot.** Rates by hour, month, weekday, airline, airport and
day come from **all 5,714,007 cleaned rows**: `scripts/build_dataset.py` streams the cleaned file in
chunks and stores exact aggregates in `data/processed/full_data_scan.json`. Plots that need individual
rows (boxplots, scatters, the correlation matrix, the cause mix by month) use the 100,000-flight
stratified sample, and every such cell says so in its title.

**Step 2 - univariate.** The delay distribution is sharply peaked a few minutes early: 61.3% of
flights arrive early or exactly on time, the mean delay is 4.41 minutes and the standard deviation is
39.27, driven by a long right tail that runs to 1,971 minutes. On a log scale the tail is almost
straight, which is the signature of a heavy-tailed process: most flights are slightly early, a few are
catastrophically late.

**Step 3 - the clock.** Delay **accumulates through the operating day**:

| Departure hour | Flights | Delayed | Rate |
|---|---|---|---|
| 05:00 | 115,647 | 8,403 | 7.3% |
| 06:00 | 398,508 | 35,995 | **9.0%** |
| 07:00 | 387,719 | 43,478 | 11.2% |
| 12:00 | 349,867 | 61,499 | 17.6% |
| 15:00 | 361,296 | 77,632 | 21.5% |
| 17:00 | 382,551 | 93,608 | **24.5%** |
| 19:00 | 324,418 | 85,148 | 26.2% |
| 21:00 | 183,405 | 44,626 | 24.3% |

A 17:00 departure is **2.7 times** more likely to be late than a 06:00 departure. The mechanism is
rotation: an aircraft flies several legs a day, so a late inbound aircraft delays every later
departure. The boxplot shows the same thing from the other direction - the median delay stays near
zero but the spread widens through the day - and the hour × weekday heatmap shows the pattern holds on
every weekday, so it is not a weekend artefact.

**Step 4 - the calendar.** Month matters less than the hour but still matters: 12.44% in October
against 23.48% in June, an 11-point spread. Weekday is weaker: 20.0% on Thursday against 16.0% on
Saturday. Volume does not explain the month effect: the busiest months are not the latest ones.

**Step 5 - the days.** The daily delay rate runs from **6.4% (13 October) to 43.7% (30 December)** -
a factor of seven - and the series is jagged, not smooth. Some days are simply bad for everybody:
weather systems, air-traffic-flow programs and airport congestion hit whole regions at once. This is
the finding that shapes the whole validation design: a random train/test split puts the same day on
both sides, so the model can recognise a bad day instead of predicting a bad flight.

**Step 6 - carriers and airports.** Delay rates run from **11.3% (HA) to 29.7% (NK)** across the 14
carriers, and from **8.5% (ITO) to 24.7% (HPN)** across airports with at least 5,000 departures. Size
does not explain it: the biggest carriers are not the latest ones, and the busiest airports are not the
worst ones. Carrier and airport are real, usable signals - and also proxies for route mix, hub
congestion and regional weather, which the model never sees.

**Step 7 - the route.** Distance and planned block time are strongly related to each other (as they
must be) but move the delay rate by only about two points across five distance bands. They stay in the
feature set because they describe the route and interact with the airports, not because they predict
delay on their own.

**Step 8 - what the label means.** The five delay-cause columns are recorded only for delayed flights
and sum exactly to the arrival delay, so they can never be features - but they explain the target:
late aircraft 40.8% of delay minutes, airline-internal 33.0%, air system (NAS) 23.4%, weather 5.1%,
security 0.1%. **73.8% of delay minutes come from the operation's own cascade, not from weather.** The
month-by-month mix shows weather's share rising in winter, but never above about a fifth.

**Step 9 - correlations and rare categories.** The correlation matrix on the sample shows the target
correlating most with the clock columns and, unsurprisingly, with the delay itself (excluded from the
model). Airport volume is heavy-tailed: a handful of hubs carry most flights, and hundreds of airports
carry under a thousand departures a year - which is why Phase 4 merges levels below 0.1% of training
rows inside the encoder instead of one-hot encoding 628 airports.

## 3. The numbers to remember

| Number | Meaning |
|---|---|
| 9.0% → 24.5% | delay rate from 06:00 to 17:00 departures |
| 26.2% | highest hour-band rate (19:00) |
| 12.44% → 23.48% | October → June |
| 20.0% / 16.0% | Thursday / Saturday |
| 6.4% → 43.7% | best day (13 Oct) → worst day (30 Dec) |
| 11.3% → 29.7% | HA → NK |
| 8.5% → 24.7% | ITO → HPN (airports with 5,000+ departures) |
| 40.8% / 33.0% / 23.4% / 5.1% | late aircraft / airline / air system / weather share of delay minutes |
| 17 | figures in the EDA notebook |

## 4. Decisions taken in this phase

- **#19 - six findings drive the design.** Each finding is attached to the decision it changed, so the
  EDA is traceable rather than decorative.
- **#20 (born here) - day-grouped validation.** Because daily rates vary sevenfold.
- **#22 (born here) - five engineered time features.** Because the hour effect is the strongest signal.
- **#23 (born here) - test a hand-made rush-hour flag, then reject it.** Because the hour effect might
  be a step function; the ablation in Phase 4 says it is not.
- **#26 (born here) - keep `MONTH` and `day_of_year`.** Because the month spread is 11 points.
- **#28 (born here) - report an unseen-period estimate.** Because days are not interchangeable.

## 5. What we deliberately did **not** do

- **We did not plot 5.7 million points.** Scatters and boxplots use the 100,000-flight sample; every
  rate is a full-file number. Mixing the two without labelling would be sloppy, so each cell says which
  it uses.
- **We did not treat the delay causes as features**, however predictive they look: they sum to the
  label.
- **We did not conclude causality from the carrier effect.** Airline is a proxy for route mix and
  regional weather; the notebook says so in the same cell that shows the chart.
- **We did not build a geographic map.** `airports.csv` has coordinates and a map would look good, but
  it would not change a single decision; the volume-vs-rate scatter answers the same question in one
  panel.
- **We did not chase every possible interaction.** The ablation in Phase 4 is the place where feature
  choices are settled with numbers; the EDA only has to establish which ones are worth testing.

## 6. The 45-second version

"Two things dominate the data. First, the clock: a six a.m. flight is late 9% of the time, a five p.m.
flight 24.5% - delay accumulates as aircraft rotate through the day, and a 19:00 departure is the
worst hour of all at 26%. Second, the day itself: some days are 6% late, others 44%, because weather
and congestion hit whole airports at once. That second finding is why we validate by day and also test
a period the model never saw. On top of that, carriers differ from 11% to 30%, airports from 8% to 25%,
and the delay-cause breakdown shows that three quarters of all delay minutes come from late aircraft
and airline-internal causes - the operation's own cascade - with weather at only 5%."

## 7. If the professor asks…

**"Why does delay accumulate during the day?"**
Aircraft and crews fly several legs a day. A late inbound aircraft delays its next departure, which
delays the one after that; by the evening the whole system is carrying the morning's disruption. The
data shows the median delay barely moving while the spread widens, which is exactly what a cascading
process looks like.

**"Is the hour effect not just 'busy hours are late'?"**
Partly, but the volume curve in `03_departure_hour_vs_delay.png` does not track the rate curve: the
busiest hours are mid-morning, while the latest hours are late afternoon and evening. The rate rises
monotonically while volume falls after 08:00, so the driver is accumulation, not congestion alone.

**"Why is Saturday the quietest day?"**
Less business travel and a different schedule shape. The effect is small (4 points) and it is captured
by `DAY_OF_WEEK` and `is_weekend_flight`; it is not worth a separate investigation.

**"Why not use the weather?"**
It is not in the file. Adding a weather join (origin and destination airport, day) is the single
biggest improvement available and it is listed as future work in the report.

**"Airline X has the highest delay rate. Does that mean it is a bad airline?"**
No. It means its network, its hubs and its schedule in 2015 produced more late arrivals. The
explanation section says "association, not causation", and the app repeats it.

**"Is the 43.7% day a data error?"**
30 December 2015 was a real disruption day across several airports: the delay-cause columns for that
date are dominated by late aircraft and air-system causes, and the volume is normal. It is a genuine
bad day, and it is exactly why a random split flatters a model.

**"What would you look at next if you had another week of EDA?"**
The same-day, same-airport propagation: whether a flight's delay is better predicted by the delays of
the flights that arrived at its origin airport in the previous two hours. That is a rolling feature,
which is a modelling decision rather than an EDA one, and it is in the future-work list.

## 8. What to show in the presentation

1. **`03_departure_hour_vs_delay.png`** - the money chart. Say the two numbers: 9.0% at 06:00, 24.5%
   at 17:00.
2. **`03_hour_weekday_heatmap.png`** - the same pattern on every weekday, so it is not a weekend
   artefact.
3. **`03_daily_delay_rate.png`** - the jagged daily series, then the sentence "this is why we validate
   by day".
4. **`03_airline_vs_delay.png`** - carrier spread, immediately followed by "association, not cause".
5. **`03_delay_cause_breakdown.png`** - 73.8% late aircraft + airline, 5% weather: the label is an
   operational cascade, not a weather forecast.
6. **`03_airport_frequency.png`** - the heavy tail, and the one-line fix: merge levels below 0.1% of
   training rows inside the encoder.
