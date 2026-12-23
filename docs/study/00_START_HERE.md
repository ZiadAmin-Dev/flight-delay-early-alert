# START HERE - the project in plain English

You have to present a machine-learning project. This folder teaches it from zero, in the order you
would explain it to a friend.

## The one-sentence version
"We take the published schedule of a US domestic flight and predict whether it will arrive 15 or more
minutes late; the model is a boosted-tree classifier on 13 schedule features, it is right about
two-thirds of the time when it flags a flight, and we show staff which facts pushed the score up."

## The five-minute version
1. **Data.** One year (2015) of every US domestic flight: 5,819,079 rows, 31 columns, from the Bureau
   of Transportation Statistics (published on Kaggle).
2. **Label.** `is_delayed = 1` if the flight arrived 15+ minutes late. 18.61% of the 5,714,007
   arriving flights did.
3. **What we may use.** Only what is on the published schedule: date, weekday, airline, origin,
   destination, scheduled departure and arrival times, planned block time, distance. Everything
   observed on the day (actual times, delays, taxi times, cancellation) and everything derived from
   the outcome (the five delay causes) is forbidden.
4. **Features.** 13 in total: the 7 raw schedule columns (minus the two raw clock columns) plus four
   derived time features (`dep_minute`, `arrival_minute`, `dep_hour`, `is_weekend_flight`,
   `day_of_year`) and three categorical columns (airline, origin, destination).
5. **Models.** Dummy, Logistic Regression, Random Forest, XGBoost. XGBoost won: F1 0.3704 under a
   random split, 0.3459 when whole days are held out.
6. **Honesty.** The test set was scored once, at a threshold fixed beforehand (0.3929). Four numbers
   are reported together, from 0.2297 (a period the model never saw) to 0.4025 (unseen flights of the
   same year).
7. **Explanation.** SHAP says the calendar day and the departure minute dominate, then the airline and
   the airports - which matches what operations staff know: delay accumulates during the day.
8. **App.** A Streamlit form that takes the schedule, validates it, warns about the model's weak
   spots, and shows a risk score plus the top factors. Never a probability, never an automatic
   decision.

## How to read this folder
| File | What it gives you |
|---|---|
| `01_project_overview.md` | the architecture and every number you might be asked for |
| `01b_data_files.md` | what is in each file and folder |
| `02_glossary.md` | every term, in one line each |
| `03_reading_figures.md` | how to read each figure in `reports/figures/` |
| `phase_01..08_*.md` | one page per phase: what we did, the numbers, the questions |
| `99_exam_prep.md` | 20 questions with short answers, plus three traps to avoid |

## Three sentences to memorise
1. "The label is 15 minutes late by arrival, the industry definition."
2. "Only the published schedule is allowed as input; everything observed on the day is leakage."
3. "Realistic performance is 0.23-0.33 F1 on a later period, not the 0.40 the random split shows."
