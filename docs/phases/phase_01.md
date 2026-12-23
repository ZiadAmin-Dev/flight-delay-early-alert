# Phase 1 - Problem Definition & Data Understanding

**Notebook:** `notebooks/01_problem_and_data_understanding.ipynb` (27 cells, 2 figures)
**Evidence files:** `data/processed/full_data_scan.json`, `reports/figures/01_*.png`
**Decisions logged:** #6, #7, #16, #17, #18

## 1. What this phase is for

Before a single line of cleaning or modelling, we need four things straight:

1. **What one row means.** If you cannot say what a row is, you cannot say what a prediction is.
2. **What the label is and where it comes from.** A label that has to be invented is a decision that
   must be defended; a label that already exists in the data still needs a definition.
3. **What is knowable at the prediction moment.** This is the leakage question, and in this dataset it
   is the whole ball game: three separate columns contain the answer.
4. **What the data-quality risks are.** Missingness, invalid values, duplicates, extreme values - all
   of them get listed here and handled in Phase 2.

The phase produces no model and no cleaning. Its output is understanding plus the forbidden-column
list that the rest of the project enforces in code.

## 2. What we actually did

**Step 1 - read the file and describe it.** `flights.csv` has 5,819,079 rows and 31 columns. One row
is one scheduled flight: a carrier, a flight number, an aircraft tail, an origin and destination
airport, a calendar date, a scheduled departure and arrival clock time, a planned block time, a
distance, and then everything that was observed on the day (actual times, delays, taxi times,
cancellation, diversion, and a breakdown of the delay by cause).

We read it in 500,000-row chunks with compact dtypes (`src/cleaning.py: RAW_DTYPES`) because the file
is 592 MB and the build environment has 1 GB of memory. Every count in this phase is a full-file
count, not a sample.

**Step 2 - map the missingness.** The missing pattern turned out to be the most informative single
table in the phase:

| Column | Missing rows | Why |
|---|---|---|
| `ARRIVAL_DELAY` | 105,071 | the flight never arrived |
| `ELAPSED_TIME`, `AIR_TIME` | 105,071 | same |
| `WHEELS_ON`, `TAXI_IN`, `ARRIVAL_TIME` | 92,513 | same, minus the 12,558 that diverted mid-flight |
| `DEPARTURE_TIME`, `DEPARTURE_DELAY` | 86,153 | never pushed back |
| `TAXI_OUT`, `WHEELS_OFF` | 89,047 | never left the gate |
| `CANCELLATION_REASON` | 5,729,195 | only filled for cancelled flights |
| the five delay-cause columns | 4,755,640 | only filled when a flight was delayed |
| `TAIL_NUMBER` | 14,721 | aircraft not yet assigned at schedule publication |
| `SCHEDULED_TIME` | 6 | six cancelled flights with no planned block time |

The key identity: **cancelled (89,884) + diverted (15,187) = 105,071 = the missing arrival delays.**
That is not a coincidence, it is the structure of the file, and it tells us exactly which rows cannot
answer our question.

**Step 3 - define the label.** A flight is delayed when it arrives 15 or more minutes after schedule.
That is the definition the US Bureau of Transportation Statistics uses and the one most carriers
report, so it needs no invention (Decision #6). With that rule, 1,063,438 of the 5,714,008 arriving
flights are delayed: **18.61%**. 61.3% of flights arrive early or exactly on time, and the delay
distribution has a long right tail (mean 4.41 minutes, standard deviation 39.27, maximum 1,971 minutes
= 32.8 hours).

**Step 4 - inventory the columns.** 14 carriers, 628 origin airports, 629 destination airports,
7,190 distinct flight numbers, 4,838 distinct tail numbers, 365 days. `YEAR` is constant (2015).
`SCHEDULED_DEPARTURE` and `SCHEDULED_ARRIVAL` are `HHMM` integers in local time, so `1735` means
17:35 and `SCHEDULED_ARRIVAL` is local at the **destination** - which is why it is not simply
departure plus block time (only 51.4% of rows match within a minute; the rest differ by the time-zone
offset).

**Step 5 - hunt for leakage.** Three findings, each with evidence:

1. `ARRIVAL_DELAY` is the label's source, and `ARRIVAL_TIME` is the observed outcome. Both are
   forbidden.
2. The five delay-cause columns are filled only for delayed flights and **sum exactly to
   `ARRIVAL_DELAY` on all 1,063,438 of them**. Verified on the whole file, not on a sample. Using them
   would be using the answer.
3. `TAIL_NUMBER` (aircraft) is missing for 14,721 flights because the aircraft is assigned close to the
   day of operation, not when the schedule is published - so even the aircraft identity is a
   post-schedule fact.

**Step 6 - check duplicates.** Zero exact duplicate rows and zero repeated flight identities
(airline + flight number + date + origin + destination). Every row is a distinct scheduled operation,
so the duplicate-handling question that dominates booking datasets does not arise here. That changes
the validation design: instead of grouping identical rows, Phase 5 groups **calendar days** (Decision
#16, #20).

**Step 7 - write the forbidden list into code.** `src/config.py: FORBIDDEN_COLUMNS` holds every
observed-on-the-day column, the outcome columns, the five delay causes and the two identifiers.
`src/features.py: assert_no_forbidden` raises if any of them ever reaches a feature list, and the
notebook demonstrates the guard rejecting `ARRIVAL_DELAY` as a feature.

## 3. The numbers to remember

| Number | Meaning |
|---|---|
| 5,819,079 | scheduled flights in 2015 |
| 31 | columns |
| 89,884 / 15,187 | cancelled / diverted flights |
| 105,071 | rows without an arrival delay (= cancelled + diverted) |
| 5,714,007 | flights that arrived, after cleaning |
| 1,063,438 | delayed flights (18.61%) |
| 61.3% | flights arriving early or on time |
| 4.41 / 39.27 | mean / standard deviation of arrival delay, minutes |
| -87 / 1,971 | earliest arrival / latest arrival, minutes |
| 14 / 628 / 629 | carriers / origin airports / destination airports |
| 0 | duplicate rows |
| 5 | delay-cause columns that sum to the label |

## 4. Decisions taken in this phase

- **#6 - target definition.** `is_delayed = ARRIVAL_DELAY >= 15`. Reason: the industry definition;
  alternatives (5, 10, 30 minutes; regression on the delay in minutes) were rejected because they
  either over-label the data or answer a different question.
- **#7 - prediction moment and the forbidden list.** Schedule publication; anything observed on the
  day or derived from the outcome is forbidden. Reason: an early warning is only useful before the
  day of operation, and anything later leaks.
- **#16 - no duplicate protocol.** Measured: 0 duplicates. Reason: every row is a distinct flight;
  the equivalent risk here is same-day leakage, handled in Phase 5.
- **#17 - delay causes are diagnostic only.** Reason: they sum exactly to the label.
- **#18 - identifiers are forbidden.** `TAIL_NUMBER` (assigned late) and `FLIGHT_NUMBER` (7,190 values,
  no transferable meaning).

## 5. What we deliberately did **not** do

- **We did not treat cancelled flights as "not delayed".** They never arrived; calling them on time
  would be a lie and would teach the model that a cancellation looks like a normal flight.
- **We did not build a second model for cancellations.** It is a legitimate project, but it is a
  different one, and mixing the two would blur the label.
- **We did not drop extreme delays.** A flight that arrives 20 hours late is still a flight that
  arrived late; the label is a 15-minute threshold, so the magnitude does not change the answer.
- **We did not use the aircraft tail, the flight number, or the delay causes as features**, even
  though the tail and the causes would look impressive in a feature-importance chart.
- **We did not sample the data in this phase.** Every count here is a full-file count; the modelling
  sample only appears in Phase 4 (Decision #38).

## 6. The 45-second version

"The dataset is one year of every US domestic flight - 5.8 million rows, 31 columns. One row is one
scheduled flight: who flies it, from where to where, on what date, at what scheduled times, how long
it is planned to take, and how far it is. The label is whether it arrived fifteen or more minutes
late, which is 18.6% of the flights that actually arrived. The dangerous part is that the file also
contains the answer three times over: the arrival delay, the actual arrival time, and a breakdown of
the delay into causes that sums exactly to it. All of that is forbidden. We also found that exactly
105,071 flights have no arrival delay, and that number is precisely the cancelled plus diverted
flights - so those rows are not missing data, they are a different outcome."

## 7. If the professor asks…

**"Why 15 minutes?"**
It is the BTS and industry definition of a late arrival, so we did not invent a threshold; it also
gives a workable 18.6% positive rate. A 5-minute rule would label half the flights late, a 30-minute
rule would hide real delays, and predicting the delay in minutes is a regression problem that answers
a different question.

**"Why exclude cancelled flights?"**
They never arrived, so there is no arrival delay to predict; treating them as on time would be false
and would teach the model the wrong pattern. Predicting cancellations is a separate project.

**"How do you know the missing arrival delays are the cancelled and diverted flights?"**
The counts match exactly: 89,884 + 15,187 = 105,071, and that is the number of missing arrival delays
in the file. The missingness is structural, not random.

**"Why is `TAIL_NUMBER` forbidden? It is just the aircraft."**
Because the aircraft is assigned close to the day of operation: 14,721 flights have no tail number at
all at schedule time. Even the identity of the aircraft is a fact that does not exist when the
prediction has to be made.

**"Is the flight number not useful? A specific flight might always be late."**
It has 7,190 distinct values in one year, most of them appearing a few hundred times, and it encodes
a route and a time slot that the model already sees directly. As an identifier it invites
memorisation; as a concept it adds nothing the schedule columns do not.

**"Why is 18.61% a problem?"**
Because a model that always says "on time" is 81.4% accurate and completely useless. That is why
accuracy is not our metric and why F1 on the delayed class, precision, recall, PR-AUC and ROC-AUC are
all reported.

**"What is the difference between this and a weather forecast?"**
The model has no weather data at all. It learns the schedule's own structure - the time of day, the
day, the carrier, the airports - and the delay-cause mix shows why that works: 73.8% of delay minutes
come from late aircraft and airline-internal causes, i.e. from the operating day's own cascade.

**"Could you have used 2016-2019 as well?"**
Yes, and it would help. This project uses the 2015 file only, which is a documented limitation: one
year, one country, no weather.

**"How many rows would you have if you had kept everything?"**
5,819,079. Cleaning removes 105,072 of them (89,884 cancelled, 15,187 diverted, 1 with an impossible
arrival clock value), leaving 5,714,007.

**"Is there any personal data in this file?"**
No. It is flight-level operational data: carrier, route, schedule, and observed times. No passenger,
crew or booking information.

## 8. What to show in the presentation

1. **The shape slide:** 5,819,079 x 31, one row per flight, one year.
2. **The missingness table:** point at `ARRIVAL_DELAY` = 105,071 and say the sentence "that is exactly
   cancelled plus diverted".
3. **The target-balance figure** (`01_target_balance.png`): 81.4% vs 18.6%, and say why accuracy is a
   trap.
4. **The delay distribution** (`01_delay_distribution.png`): the long right tail, and the 15-minute
   rule drawn as a line.
5. **The forbidden list:** show `src/config.py` and the `assert_no_forbidden` demo. This is the slide
   that proves you understand leakage.
6. **One sentence on duplicates:** "zero, because every row is a distinct flight - which is why our
   validation groups days, not rows."
