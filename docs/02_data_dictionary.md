# Data Dictionary - 2015 Flight Delays and Cancellations

Source: Kaggle `usdot/flight-delays`, the public US Bureau of Transportation Statistics on-time
performance file for 2015 (see `data/README.md`). Statuses reflect the current team decisions
(`docs/03_decisions_log.md`).

## Column reference (all 31 columns)

| Column | Description | Type | Known at schedule time? | Status | Notes |
|---|---|---|---|---|---|
| `YEAR` | Flight year (2015 for every row). | integer | Yes | dropped (constant) | Constant after cleaning; not a feature. |
| `MONTH` | Month of the scheduled departure (1-12). | integer | Yes | FEATURE | Seasonality; kept in the final set. |
| `DAY` | Day of month (1-31). | integer | Yes | FEATURE | Kept: dropping it costs 2.1 pp of Random Forest F1 (V6 vs V3). |
| `DAY_OF_WEEK` | 1 = Monday ... 7 = Sunday. | integer | Yes | FEATURE | Verified against `date.isoweekday()` in Phase 8. |
| `AIRLINE` | Two-letter carrier code (14 carriers). | categorical | Yes | FEATURE | Strong signal: 11.3% (HA) to 29.7% (NK) delay rate. |
| `FLIGHT_NUMBER` | Carrier flight designator (7,000+ values). | identifier | Yes | FORBIDDEN | High-cardinality identifier with no transferable meaning (Decision #18). |
| `TAIL_NUMBER` | Aircraft registration. | identifier | No (assigned near the day) | FORBIDDEN | 14,721 missing; the aircraft is assigned after the schedule is published. |
| `ORIGIN_AIRPORT` | IATA code of the departure airport (628 values). | categorical | Yes | FEATURE | One-hot with `min_frequency=0.001`; 8.5% (ITO) to 24.7% (HPN) delay rate. |
| `DESTINATION_AIRPORT` | IATA code of the arrival airport (629 values). | categorical | Yes | FEATURE | Same treatment as origin. |
| `SCHEDULED_DEPARTURE` | Scheduled departure clock time, `HHMM`, local at origin. | integer | Yes | FEATURE (V0-V2) | Replaced by `dep_minute` in the final set: the same information without the collinear duplicate. |
| `SCHEDULED_ARRIVAL` | Scheduled arrival clock time, `HHMM`, local at destination. | integer | Yes | FEATURE (V0-V2) | Replaced by `arrival_minute`. |
| `SCHEDULED_TIME` | Planned block time in minutes. | integer | Yes | FEATURE | Median 141 minutes; range 18-718. |
| `DISTANCE` | Great-circle distance in miles. | integer | Yes | FEATURE | Range 31-4,983 miles. |
| `DEPARTURE_TIME` | Actual departure clock time. | integer | No (after departure) | FORBIDDEN | Missing for 86,153 flights. |
| `DEPARTURE_DELAY` | Departure delay in minutes. | float | No | FORBIDDEN | The outcome's own driver; would leak. |
| `TAXI_OUT` | Minutes from gate to runway. | float | No | FORBIDDEN | Observed on the day. |
| `WHEELS_OFF` | Take-off clock time. | float | No | FORBIDDEN | Observed on the day. |
| `ELAPSED_TIME` | Actual gate-to-gate time. | float | No | FORBIDDEN | Observed on the day. |
| `AIR_TIME` | Minutes in the air. | float | No | FORBIDDEN | Observed on the day. |
| `WHEELS_ON` | Landing clock time. | float | No | FORBIDDEN | Observed on the day. |
| `TAXI_IN` | Minutes from runway to gate. | float | No | FORBIDDEN | Observed on the day. |
| `ARRIVAL_TIME` | Actual arrival clock time. | float | No | FORBIDDEN | Observed on the day. |
| `ARRIVAL_DELAY` | Arrival delay in minutes (negative = early). | float | No (outcome) | FORBIDDEN | Source of the target (Decision #6). |
| `DIVERTED` | 1 if the flight was diverted. | binary | No (outcome) | FORBIDDEN | 15,187 flights; removed in Phase 2. |
| `CANCELLED` | 1 if the flight was cancelled. | binary | No (outcome) | FORBIDDEN | 89,884 flights; removed in Phase 2. |
| `CANCELLATION_REASON` | A/B/C/D code for cancellations. | categorical | No (outcome) | FORBIDDEN | Filled only for cancelled flights. |
| `AIR_SYSTEM_DELAY` | Minutes attributed to air-system (NAS) causes. | float | No (outcome) | FORBIDDEN (diagnostic only) | The five causes sum exactly to `ARRIVAL_DELAY` on all 1,063,438 delayed flights (Decision #17). |
| `SECURITY_DELAY` | Minutes attributed to security. | float | No | FORBIDDEN (diagnostic only) | Same. |
| `AIRLINE_DELAY` | Minutes attributed to the carrier. | float | No | FORBIDDEN (diagnostic only) | Same. |
| `LATE_AIRCRAFT_DELAY` | Minutes attributed to a late inbound aircraft. | float | No | FORBIDDEN (diagnostic only) | Same. |
| `WEATHER_DELAY` | Minutes attributed to weather. | float | No | FORBIDDEN (diagnostic only) | Same. |
| `is_delayed` | Derived target: `ARRIVAL_DELAY >= 15`. | binary | No (outcome) | TARGET | 18.61% of cleaned rows. |

## Engineered features (Phase 4)

| Feature | Definition | Status |
|---|---|---|
| `dep_minute` | minutes since midnight of the scheduled departure | FEATURE |
| `arrival_minute` | minutes since midnight of the scheduled arrival (local at destination) | FEATURE |
| `dep_hour` | hour of the scheduled departure (0-23) | FEATURE |
| `is_weekend_flight` | 1 if `DAY_OF_WEEK` in {6, 7} | FEATURE |
| `day_of_year` | 1-365 position of the date | FEATURE |
| `is_peak_hour` | 1 for 06:00-09:59 and 16:00-19:59 | rejected by the ablation (Decision #23) |

## Known data-quality issues (Phase 1 evidence, Phase 2 handling)

- **Missing arrival delay:** 105,071 rows = 89,884 cancelled + 15,187 diverted. Removed (Decisions #9, #10).
- **Missing block time:** 6 rows, all cancelled, so already removed by the outcome filter (Decision #11).
- **Invalid clock value:** one row with `SCHEDULED_ARRIVAL = 2400` removed (Decision #12).
- **Tail number missing:** 14,721 rows (0.25%); the column is forbidden anyway.
- **Delay causes:** present only for delayed flights; they sum to `ARRIVAL_DELAY` exactly (leakage).
- **Extreme delays:** 868 flights more than 12 hours late, 32 more than 24 hours; kept (Decision #13).
- **Duplicates:** 0 exact duplicate rows and 0 repeated flight identities (Decision #16).
- **Class balance:** 18.61% delayed / 81.39% on time (5,714,007 cleaned flights).
- **Time span:** 365 days of 2015; daily delay rates from 6.4% (13 October) to 43.7% (30 December).

## Notes
- "Known at schedule time" means available when the schedule is published, before the day of
  operation. Anything observed on the day, or derived from the outcome, is forbidden (Decision #7).
- The five delay-cause columns are used only as a labelled diagnostic in Phase 3 EDA.

---

## How each column is used, in one table

| Column | Phase 1 status | Phase 4 use | In the model? |
|---|---|---|---|
| `YEAR` | constant (2015) | dropped as constant | no |
| `MONTH` | usable | numeric, plus part of `day_of_year` | yes (numeric) |
| `DAY` | usable | numeric (kept: dropping it in `V4` scored worse) | yes (numeric) |
| `DAY_OF_WEEK` | usable | numeric + `is_weekend_flight` | yes |
| `AIRLINE` | usable | categorical, 14 levels | yes |
| `FLIGHT_NUMBER` | identifier | forbidden | no |
| `TAIL_NUMBER` | identifier | forbidden | no |
| `ORIGIN_AIRPORT` | usable | categorical, 322 levels, frequency floor | yes |
| `DESTINATION_AIRPORT` | usable | categorical, 322 levels, frequency floor | yes |
| `SCHEDULED_DEPARTURE` | usable | replaced by `dep_minute` / `dep_hour` | no (replaced) |
| `SCHEDULED_ARRIVAL` | usable | replaced by `arrival_minute` | no (replaced) |
| `SCHEDULED_TIME` | usable | numeric | yes |
| `DISTANCE` | usable | numeric | yes |
| `DEPARTURE_TIME` ... `TAXI_IN` | post-departure | forbidden | no |
| `ARRIVAL_TIME`, `ARRIVAL_DELAY` | outcome | forbidden (label source) | no |
| `CANCELLED`, `DIVERTED` | removal criteria | not features | no |
| `CANCELLATION_REASON` | outcome | forbidden | no |
| five `*_DELAY` cause columns | decomposition of the label | forbidden | no |

## Units and encodings worth remembering

- **`SCHEDULED_DEPARTURE` / `SCHEDULED_ARRIVAL`**: `HHMM` integers, local time. `1930` = 7:30 pm. Hour =
  `// 100`, minute = `% 100`, minutes after midnight = `hour * 60 + minute`.
- **`SCHEDULED_TIME`**: minutes. Range 18-718 in the cleaned file.
- **`DISTANCE`**: great-circle miles. Range 31-4,983.
- **`ARRIVAL_DELAY`**: minutes, negative means early. Range -87 to 1,971 in the cleaned file.
- **`is_delayed`**: 1 when `ARRIVAL_DELAY >= 15`.
- **`day_of_year`**: 1-365, derived from `MONTH`/`DAY`.
- **`is_weekend_flight`**: 1 when `DAY_OF_WEEK` is 6 or 7.

## A caution about the arrival time

`SCHEDULED_ARRIVAL` is local time **at the destination**, so it is not departure + block time. Across the
cleaned file only about half the rows agree within a minute; the rest differ by the time-zone offset. This
is why `arrival_minute` is a genuine feature and why the app warns when arrival, departure and block time
disagree by more than three hours - that warning is usually a user typing the wrong time zone, not a data
error.
