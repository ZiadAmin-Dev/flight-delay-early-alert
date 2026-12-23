# Phase 2 - Data Cleaning

**Notebook:** `notebooks/02_data_cleaning.ipynb` (14 cells, 1 figure)
**Code:** `src/cleaning.py` (the rules), `scripts/build_dataset.py` (the full-file pass)
**Decisions logged:** #9, #10, #11, #12, #13, #14, #15

## 1. What this phase is for

Cleaning answers one question: **which rows are not flights we can learn from, and which values are
simply wrong?**

Two principles shape everything here:

1. **Rules must be fixed and evidence-based.** No statistic is learned from the data during cleaning,
   because a statistic computed on the full file is a small piece of leakage waiting to happen.
   "Drop the 89,884 cancelled flights" is a rule; "drop rows beyond the 99th percentile of delay" is a
   statistic.
2. **Rules must live in exactly one place.** The notebook shows the evidence and re-derives the rules
   on a slice; the full-file pass runs in `scripts/build_dataset.py`; both call the same functions in
   `src/cleaning.py`, so they cannot drift apart.

## 2. What we actually did

**The four rules, applied to every one of the 5.8 million rows:**

| # | Rule | Rows removed | Rows left |
|---|---|---|---|
| 0 | raw file | - | 5,819,079 |
| 1 | drop cancelled flights (`CANCELLED == 1`) | 89,884 | 5,729,195 |
| 2 | drop diverted flights (`DIVERTED == 1`) | 15,187 | 5,714,008 |
| 3 | drop flights with no `SCHEDULED_TIME` | 0 | 5,714,008 |
| 4 | drop `SCHEDULED_ARRIVAL == 2400` (invalid clock) | 1 | 5,714,007 |

**Rule 1 - cancelled flights (89,884, 1.55%).** They never arrived, so `ARRIVAL_DELAY` does not exist.
Phase 1 proved the identity: cancelled + diverted = the missing arrival delays. Treating them as "on
time" would be false; treating them as "delayed" would be a different kind of false. They are removed
and the limitation is stated in the report.

**Rule 2 - diverted flights (15,187, 0.26%).** Same reasoning: the flight did not arrive at its
scheduled destination, so there is no scheduled-arrival outcome to score.

**Rule 3 - missing block time (0 rows).** Six flights in the whole file have no `SCHEDULED_TIME`. All
six were cancelled, so rule 1 already removed them. The notebook proves it: after rules 1-2, the count
of missing block times is zero. Keeping the rule in the code is still right - it is a guard against a
future file where the overlap differs.

**Rule 4 - invalid clock value (1 row).** One flight has `SCHEDULED_ARRIVAL = 2400`. That is not a
valid `HH:MM` value: midnight is `0000`, and a 24-hour clock never shows 24:00 in this encoding. It is
a data-entry error, removed as a fixed invalid-value rule. (Two rows in the raw file have an arrival
hour above 23; the other one was cancelled and had already gone.)

**What we kept, on purpose:**

- **Extreme delays.** 868 flights arrived more than 12 hours late and 32 more than 24 hours late, with
  a maximum of 1,971 minutes (32.8 hours). They are plausible (a long ground stop, a diversion
  recovery) and they cannot distort the label, because the label is a 15-minute threshold: an 8-hour
  delay and a 32-hour delay are both simply "delayed". Capping them would change nothing about the
  target and would throw away real information about how bad a day can get.
- **All 31 raw columns.** The cleaned file keeps every original column plus the derived target, so the
  EDA can still use the diagnostic columns and nothing is silently lost. What protects the model is
  the forbidden list in `src/config.py`, not deletion (Decision #15).
- **No imputation.** Imputation is a learned transform and belongs inside the pipeline, fitted on
  training rows only (Decision #14). Doing it here would fit it on the test rows too.

**How the pass runs.** `scripts/build_dataset.py` reads the raw file in 500,000-row chunks, applies
`clean_chunk`, writes `data/processed/flights_clean.csv` incrementally, and accumulates the full-file
evidence (missing counts, rates by hour/day/month/airline/origin, delay histogram, cause minutes,
extreme counts, duplicate check). It also draws the stratified 100,000-flight modelling sample and the
80/20 split, and writes `data/processed/full_data_scan.json`. The whole pass takes about two minutes.

**What the notebook does.** It reads the recorded evidence, shows the before/after table, re-applies
the four rules to the first million raw rows to prove they behave as stated, verifies the written file
by counting its rows in chunks (5,714,007 - it matches the recorded counts), and checks the class
balance of the sample and the split.

## 3. The numbers to remember

| Number | Meaning |
|---|---|
| 5,819,079 | raw rows |
| 105,072 | rows removed in total (89,884 + 15,187 + 0 + 1) |
| 5,714,007 | cleaned rows |
| 1,063,438 | delayed flights in the cleaned data (18.61%) |
| 4,650,569 | on-time flights (81.39%) |
| 868 / 32 | flights more than 12 h / 24 h late, kept |
| 14,721 | flights with no tail number, kept as missing |
| 0 | duplicate rows before and after |

## 4. Decisions taken in this phase

- **#9 - drop cancelled flights.** Reason: no arrival delay exists; a different outcome.
- **#10 - drop diverted flights.** Reason: same.
- **#11 - no separate rule for the six missing block times.** Reason: measured zero after rules 1-2;
  the rule stays in code as a guard.
- **#12 - drop the one `2400` arrival.** Reason: not a valid `HH:MM` value.
- **#13 - keep extreme delays.** Reason: the label is a threshold, so magnitude is irrelevant, and
  the values are plausible.
- **#14 - no imputation in cleaning.** Reason: imputation is learned and must be fitted on training
  rows only.
- **#15 - keep all 31 raw columns in the cleaned file.** Reason: nothing is lost, the EDA keeps its
  diagnostics, and the model is protected by the forbidden list instead.

## 5. What we deliberately did **not** do

- **We did not drop "impossible" delays above some percentile.** The tail is the interesting part of
  the data, and a percentile is a statistic learned from the full file.
- **We did not fill missing tail numbers with a placeholder aircraft.** The column is forbidden
  anyway, and inventing an aircraft would be inventing a fact.
- **We did not remove the airport rows with very few flights.** Phase 4 handles them with
  `min_frequency=0.001` inside the encoder, where the threshold is learned from training rows only.
- **We did not balance the classes by deleting on-time flights.** Resampling is a modelling choice
  (Phase 5), not a cleaning step.
- **We did not rename or overwrite anything in `data/raw/`.** The raw file is read-only in practice.

## 6. The 45-second version

"Cleaning removes the rows that cannot answer the question. The 89,884 cancelled and 15,187 diverted
flights never arrived, so they have no arrival delay - and their total, 105,071, is exactly the number
of missing arrival delays, which proves the missingness is structural rather than random. One more row
has an impossible arrival time of 24:00. That leaves 5.71 million flights, 18.6% of them late. We kept
the very long delays on purpose, because our label is a fifteen-minute threshold: an eight-hour delay
and a two-hour delay are the same answer to that question. And we did not impute anything here,
because imputation has to be fitted on training rows only, so it lives inside the model pipeline."

## 7. If the professor asks…

**"Why not keep cancelled flights and predict them too?"**
Because it is a different label. A cancellation has no arrival time at all; a model that mixes the two
would have to predict "late or cancelled", which is a different question with a different cost
structure. It is a legitimate extension and it is listed in the limitations.

**"Your cleaned file still contains `ARRIVAL_DELAY` and the delay causes. Is that not dangerous?"**
Not as long as the model never sees them, and it cannot: `src/config.py` lists them as forbidden and
`assert_no_forbidden` raises if one appears in a feature list. Keeping them lets the EDA explain what
the label means (Phase 3 uses the causes as a diagnostic) without any risk to the model.

**"Why keep 32 flights that arrived more than 24 hours late? Those must be errors."**
They could be long ground stops or recovery after a diversion, and there is no way to prove otherwise
from this file. More importantly, the label is a 15-minute threshold, so their exact value never
enters the model - they are simply positives. Removing them would only shrink the positive class by
0.003%.

**"Why is there no duplicate handling?"**
Because we measured zero duplicates on the full file, both as exact row matches and as repeated
flight identities (airline + flight number + date + origin + destination). In a booking dataset the
same guest profile recurs; here every row is a distinct operation. The equivalent risk is that the same
calendar day appears in training and test, and that is handled by the day-grouped validation in Phase
5 and the unseen-period test in Phase 6.

**"Why not impute `SCHEDULED_TIME` for those six flights?"**
They were cancelled, so they are already excluded. If a future file had a non-cancelled flight without
a block time, the pipeline's median imputer would handle it, fitted on training rows only.

**"How long does cleaning take, and can I reproduce it?"**
About two minutes for the whole 592 MB file on one core: `python scripts/build_dataset.py`. It writes
the cleaned file, the modelling sample, the split and the evidence JSON, all from the raw file, and the
notebook verifies the row count and class balance it produced.

## 8. What to show in the presentation

1. **The before/after table** (5,819,079 → 5,714,007) with the four rules and their counts.
2. **`02_cleaning_removed.png`**: a bar chart of what each rule removed - it makes the dominance of
   the cancellation rule obvious.
3. **The identity slide:** "cancelled + diverted = 105,071 = the missing arrival delays". This is the
   single most convincing data-quality sentence in the project.
4. **The extreme-delay decision:** show 868 / 32 and explain why the threshold label makes them
   harmless.
5. **One line on where the code lives:** rules in `src/cleaning.py`, full pass in
   `scripts/build_dataset.py`, evidence and verification in the notebook.
