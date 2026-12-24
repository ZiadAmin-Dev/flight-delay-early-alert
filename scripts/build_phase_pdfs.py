"""Build cumulative per-phase presentation PDFs from the project documentation.

Run from the project root:
    python scripts/build_phase_pdfs.py --phase 0

Outputs (in presentations/):
    phase_00_introduction.pdf          introduction only
    phase_01.pdf ... phase_08.pdf      introduction + every phase up to N (cumulative)

Each PDF builds on the previous one; all content comes from docs/phases/ and the
already-verified slide definitions in scripts/build_presentation.py.
"""
from __future__ import annotations

import argparse
import html
import subprocess
import tempfile
from pathlib import Path

import build_presentation as bp
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "presentations"

INTRO = [
    dict(phase="0", title="Introduction — Flight Delay Early Alert",
         takeaway="A cumulative presentation series: Phase 0 → Phase 8",
         body='<div class="cover-main"><div class="cover-metrics">'
              '<div><span class="big">5.8M</span><span class="lbl">2015 scheduled flights</span></div>'
              '<div><span class="big">18.61%</span><span class="lbl">arrive 15+ minutes late</span></div>'
              '<div><span class="big">13</span><span class="lbl">schedule-only features</span></div>'
              '<div><span class="big">8</span><span class="lbl">phases, one project</span></div>'
              '</div><p class="cover-note">Predict from the <strong>published schedule alone</strong>, '
              'explain with SHAP, and serve as a Streamlit decision-support prototype.<br>'
              'US BTS / Kaggle <em>2015 Flight Delays and Cancellations</em> · '
              'University Machine Learning Project</p>'
              '<p class="cover-meta">Outputs are <strong>risk scores, not probabilities</strong> · '
              'Each phase PDF builds on the previous one</p></div>', cover=True),
    dict(phase="0", title="The question and why it matters",
         takeaway="An early warning at schedule time is an operational decision, not a post-mortem",
         body='<div class="two"><div>'
              + bp.ul([
                  "<strong>Question:</strong> given only the published schedule of a US domestic flight, will it arrive <strong>15 or more minutes late</strong>?",
                  "<strong>Label:</strong> <code>is_delayed = ARRIVAL_DELAY &gt;= 15</code> — the BTS / industry definition, so no threshold is invented (Decision #6).",
                  "<strong>Prediction moment:</strong> when the schedule is published, before the day of operation.",
                  "<strong>Users:</strong> airline operations staff deciding whether to hold a connection, position a spare aircraft, warn ground staff or inform passengers.",
              ]) + '</div><div>'
              + bp.ul([
                  "<strong>Why early:</strong> delay cascades — a late aircraft flies its next rotation late, crews hit duty limits, connections break.",
                  "<strong>A warning at push-back is a report, not a forecast.</strong>",
                  "<strong>What it is not:</strong> not a probability, not a rebooking engine, and not a claim about 2026 — it knows 2015 only.",
                  "<strong>Decision support:</strong> the app never rebooks, cancels or penalises a flight automatically; staff make the final call.",
              ]) + '</div></div>'),
    dict(phase="0", title="The dataset at a glance",
         takeaway="One year of every US domestic flight — full-file counts, not a sample",
         body=bp.table(["Property", "Value", "Property", "Value"], [
             ["Raw rows × columns", "5,819,079 × 31", "Cancelled / diverted", "89,884 / 15,187"],
             ["Rows after cleaning", "5,714,007", "Delayed (label = 1)", "1,063,438 (18.61%)"],
             ["On time / early", "4,650,569 (81.39%)", "Mean / sd of delay", "4.41 / 39.27 min"],
             ["Carriers", "14", "Origin / destination airports", "628 / 629"],
             ["Days covered", "365", "Duplicate rows", "0"],
             ["Modelling sample", "100,000 (80k / 20k)", "Features / encoded cols", "13 / 289"],
         ], ["25%", "25%", "28%", "22%"])
              + '<div class="callout">Source: <code>data/raw/flights.csv</code> (592 MB), '
              'BTS Airline On-Time Performance, public domain, republished on Kaggle. '
              'Full-file scan in <code>data/processed/full_data_scan.json</code>.</div>'),
    dict(phase="0", title="The golden rules (and why each exists)",
         takeaway="These are the rules that keep the model honest — enforced in code, not just prose",
         body='<div class="two"><div>'
              + bp.table(["#", "Rule", "Why"], [
                  ["1", "Published schedule only", "20 forbidden columns in src/config.py"],
                  ["2", "Delay causes are diagnostic only", "the five causes sum exactly to the label"],
                  ["3", "Transforms inside Pipeline", "fit imputer / encoder / scaler on train rows only"],
                  ["4", "Test set scored once", "tuning uses CV on the 80,000 training rows"],
                  ["5", "One top-k operating rule", "a 0.5 cut is meaningless at 18.61% prevalence"],
                  ["6", "Threshold from training only", "0.3929 fixed on day-grouped OOF scores"],
                  ["7", "Call it a risk score", "calibration over-predicts by 5–25 points"],
                  ["8", "No invented numbers", "every figure traces to a run in this repository"],
              ], ["6%", "44%", "50%"]) + '</div><div>'
              + bp.ul([
                  "<strong>Leakage guard:</strong> <code>assert_no_forbidden</code> blocks every observed-on-day column, outcome column, delay cause, <code>TAIL_NUMBER</code> and <code>FLIGHT_NUMBER</code>.",
                  "<strong>Reproducibility:</strong> <code>RANDOM_STATE = 42</code> everywhere; every heavy fit ran through the resumable <code>scripts/run_jobs.py</code>.",
                  "<strong>354 measured fits</strong> across ablation (90), search (200), final comparison (55) and Phase 6 (9).",
                  "<strong>Constraint that shaped the build:</strong> one CPU core and ~1 GB RAM → chunked reads, a 100,000-flight modelling sample, and executed notebooks displaying recorded evidence.",
              ]) + '</div></div>'),
    dict(phase="0", title="Roadmap: how the eight phases build on each other",
         takeaway="Each phase PDF in this folder adds the next layer on top of this introduction",
         body=bp.table(["Phase", "Question it answers", "Main evidence"], [
             ["1. Problem & data understanding", "What is in the file, what is the label, what must never be used?", "shape, missingness identity, 18.61% delayed, forbidden list"],
             ["2. Data cleaning", "Which rows are not usable flights?", "5,714,007 kept, 105,072 removed with reasons"],
             ["3. EDA", "What actually drives delay?", "17 figures, 6 findings (hour accumulation first)"],
             ["4. Preprocessing", "Which features deserve a place?", "9-variant ablation (90 fits), final 13 features"],
             ["5. Modelling", "Which algorithm, and how honest is CV?", "11-row comparison, day-grouped check, XGBoost locked"],
             ["6. Evaluation", "How well does it do, and where does it fail?", "4 estimates, threshold curve, calibration, segments"],
             ["7. Explainability", "Why did this flight get this score?", "global ranking, 3 local cases, stability check"],
             ["8. Application", "Can staff actually use it?", "2.25 MB artifact, 8/8 AppTest checks, launch guide"],
         ], ["27%", "37%", "36%"])),
    dict(phase="0", title="Numbers to know cold",
         takeaway="Never quote 0.40 alone — the four estimates always sit together",
         body=bp.table(["Quantity", "Value", "Quantity", "Value"], [
             ["Dummy baseline F1", "0.1873", "Tuned Logistic Regression F1", "0.2980"],
             ["Tuned Random Forest F1", "0.3478", "Tuned XGBoost F1 (stratified)", "0.3704"],
             ["<strong>XGBoost F1 (day-grouped)</strong>", "<strong>0.3459</strong>", "Frozen threshold", "0.3929"],
             ["<strong>Test F1 (precision / recall)</strong>", "<strong>0.4025 (0.2968 / 0.6252)</strong>", "Test ROC-AUC / Brier", "0.6975 / 0.1729"],
             ["<strong>Unseen Nov-Dec F1 (frozen cut)</strong>", "<strong>0.2297</strong>", "Unseen Nov-Dec, retuned cut", "0.3299"],
             ["Top mean |SHAP| (day_of_year / dep_minute)", "0.311 / 0.292", "Artifact size / app checks", "2.25 MB / 8/8"],
         ], ["32%", "20%", "30%", "18%"])
              + '<div class="callout">45-second version: from the schedule alone, a tuned XGBoost '
              'scores 0.37 F1 on a random split, 0.35 when whole days are held out, and 0.23 on a '
              'period it never saw. The output ranks flights to watch; it is not a probability.</div>'),
    dict(phase="0", title="Where everything lives and how to run it",
         takeaway="Clean checkout → build data → run the app; the artifact needs no dataset",
         body='<div class="two"><div>'
              + bp.table(["Path", "Contents"], [
                  ["data/raw/", "flights.csv (592 MB), airlines.csv, airports.csv — never modified"],
                  ["data/processed/", "cleaned file, sample, split, full-data scan (git-ignored)"],
                  ["notebooks/01-07", "one executed notebook per phase, 35 embedded figures"],
                  ["notebooks/00_complete_project.ipynb", "all phases in one file + app launcher"],
                  ["src/ + scripts/", "reusable modules and resumable full-file jobs"],
                  ["models/", "flight_delay_pipeline.joblib + metadata.json"],
                  ["reports/ + presentations/", "35 figures, evidence CSV/JSON, PDF decks"],
                  ["app/ + tests/", "streamlit_app.py, test_app.py (8 checks)"],
                  ["docs/", "brief, requirements, dictionary, decisions, progress, report"],
              ], ["38%", "62%"]) + '</div><div>'
              + bp.ul([
                  "<strong>Run the app:</strong> <code>python -m streamlit run app/streamlit_app.py</code> → <code>http://localhost:8501</code>",
                  "<strong>Rebuild derived data:</strong> <code>python scripts/build_dataset.py</code>",
                  "<strong>Rebuild this PDF series:</strong> <code>python scripts/build_phase_pdfs.py --phase N</code>",
                  "<strong>Source of truth:</strong> <code>docs/04_progress.md</code>, <code>docs/03_decisions_log.md</code>, <code>docs/05_final_report.md</code>",
                  "<strong>Public repo:</strong> https://github.com/ZiadAmin-Dev/flight-delay-early-alert",
                  "<strong>Next PDF:</strong> <code>phase_01.pdf</code> — problem definition & data understanding (adds 2 figures).",
              ]) + '</div></div>'),
]


# Phase-specific slides drawn directly from docs/phases/phase_0N.md, appended after
# the corresponding slides from scripts/build_presentation.py in the cumulative deck.
PHASE_EXTRA: dict[int, list[dict]] = {
    1: [
        dict(phase="1", title="Phase 1 decisions — #6, #7, #16, #17, #18",
             takeaway="The label, the prediction moment and the forbidden list are fixed here, before any modelling",
             body=bp.table(["Decision", "What we chose", "Why / alternatives rejected"], [
                 ["#6 Target definition", "is_delayed = ARRIVAL_DELAY >= 15", "BTS / industry definition; 5, 10, 30 min or regression answer a different question"],
                 ["#7 Prediction moment", "schedule publication; 20 forbidden columns", "anything observed on the day leaks the answer"],
                 ["#16 No duplicate protocol", "0 exact duplicate rows measured", "every row is a distinct flight; the real risk is same-day overlap (Phase 5)"],
                 ["#17 Delay causes", "diagnostic only, never features", "the five causes sum exactly to ARRIVAL_DELAY on all 1,063,438 delayed flights"],
                 ["#18 Identifiers", "TAIL_NUMBER, FLIGHT_NUMBER forbidden", "tail assigned late; 7,190 flight numbers carry no transferable meaning"],
             ], ["22%", "32%", "46%"])),
        dict(phase="1", title="What we deliberately did not do",
             takeaway="Every count in this phase is a full-file count — no sampling, no quick shortcuts",
             body='<div class="two"><div>'
                  + bp.ul([
                      "<strong>No cancelled flights labelled “not delayed”:</strong> they never arrived; calling them on time would teach the model that a cancellation looks like a normal flight.",
                      "<strong>No cancellation model:</strong> a different target that would blur this label.",
                      "<strong>No extreme-delay trimming:</strong> a 20-hour-late flight is still late under a 15-minute threshold.",
                  ]) + '</div><div>'
                  + bp.ul([
                      "<strong>No tail number, flight number or delay causes</strong> as features, even though they would inflate a feature-importance chart.",
                      "<strong>No sampling in Phase 1:</strong> 5,819,079 × 31 read in 500,000-row chunks with compact dtypes (1 GB RAM constraint).",
                      "<strong>45-second version:</strong> 5.8M rows, 18.6% late, the answer written three times over, and 105,071 = cancelled + diverted = missing arrival delays.",
                  ]) + '</div></div>'),
    ],
    2: [
        dict(phase="2", title="Phase 2 decisions — #9 to #15",
             takeaway="Four explicit rules remove 105,072 rows; nothing is imputed or overwritten",
             body=bp.table(["Decision", "What we chose", "Why"], [
                 ["#9 / #10", "Drop cancelled (89,884) and diverted (15,187)", "they never arrived, so no arrival delay exists"],
                 ["#11", "Keep the missing-block-time guard", "measured 0 remaining after rules 1–2; stays as a safeguard"],
                 ["#12", "Drop the one SCHEDULED_ARRIVAL = 2400 row", "not a valid HH:MM clock value"],
                 ["#13", "Keep extreme delays (868 > 12 h, 32 > 24 h)", "label is a 15-minute threshold; magnitude does not change the answer"],
                 ["#14", "No imputation in cleaning", "imputation is learned and must fit on training rows only (Pipeline)"],
                 ["#15", "Keep all 31 raw columns in the cleaned file", "nothing lost for EDA; model protected by the forbidden list"],
             ], ["17%", "42%", "41%"])),
        dict(phase="2", title="What we deliberately did not do in cleaning",
             takeaway="Every removed row has a documented reason; the raw folder is never touched",
             body='<div class="two"><div>'
                  + bp.ul([
                      "<strong>No percentile capping:</strong> the long tail is the interesting part of the data, and a percentile is a full-file statistic.",
                      "<strong>No placeholder aircraft:</strong> <code>TAIL_NUMBER</code> is forbidden anyway; inventing a tail would invent a fact.",
                      "<strong>No dropping rare airports:</strong> Phase 4 handles them with <code>min_frequency=0.001</code> inside the encoder.",
                  ]) + '</div><div>'
                  + bp.ul([
                      "<strong>No class balancing by deletion:</strong> resampling is a modelling choice (Phase 5), not a cleaning step.",
                      "<strong>No modifying <code>data/raw/</code>:</strong> raw files are read-only in practice.",
                      "<strong>Identity check:</strong> 89,884 + 15,187 = 105,071 = exactly the missing arrival delays; 0 duplicates before and after.",
                  ]) + '</div></div>'),
    ],
    3: [
        dict(phase="3", title="Phase 3 decisions — born from the EDA",
             takeaway="Every EDA finding is attached to the design decision it changed",
             body=bp.table(["Decision", "Triggered by", "Design consequence"], [
                 ["#19 Six findings → decisions", "streamed full-file rates", "EDA is traceable, not decorative"],
                 ["#20 Day-grouped validation", "daily rate varies 6.4% → 43.7%", "GroupKFold by day in Phase 5"],
                 ["#22 Five engineered features", "9.0% at 06:00 → 24.5% at 17:00", "minutes/hours, weekend, day_of_year"],
                 ["#23 Rush-hour flag tested & rejected", "hour effect might be a step", "ablation in Phase 4 says it is not"],
                 ["#26 Keep MONTH and day_of_year", "12.44% Oct → 23.48% Jun", "seasonality kept with its caveat"],
                 ["#28 Unseen-period estimate", "days are not interchangeable", "train Jan-Oct, score Nov-Dec"],
             ], ["30%", "33%", "37%"])),
        dict(phase="3", title="What we deliberately did not do in EDA",
             takeaway="Rates are exact full-file numbers; row-level plots are labelled samples",
             body='<div class="two"><div>'
                  + bp.ul([
                      "<strong>No 5.7-million-point scatter:</strong> boxplots, scatters and correlation use the 100,000-flight sample; every rate uses all 5,714,007 rows, and every cell says which.",
                      "<strong>No delay-cause features:</strong> they sum to the label however predictive they look.",
                      "<strong>No causal claim from the airline effect:</strong> carrier is a proxy for route mix and regional weather.",
                  ]) + '</div><div>'
                  + bp.ul([
                      "<strong>No geographic map:</strong> it would look good but change no decision; the volume-vs-rate scatter answers the same question in one panel.",
                      "<strong>No interaction hunting:</strong> Phase 4 settles feature choices with measured ablation.",
                      "<strong>17 figures, 6 findings</strong> — all rates computed by chunked aggregation over the cleaned file.",
                  ]) + '</div></div>'),
    ],
    4: [
        dict(phase="4", title="Phase 4 decisions — #21, #22, #23, #25, #26, #27",
             takeaway="90 measured fits chose the features; the ablation decided, not our intuition",
             body=bp.table(["Decision", "What we chose", "Why"], [
                 ["#21 Ablation design", "9 variants × 2 learners × 5 folds, training rows only", "feature choices measured, not argued"],
                 ["#22 Engineered features", "5 deterministic time features", "EDA's hour and season findings"],
                 ["#23 Reject is_peak_hour", "no extra rush-hour flag", "measured below V1 for both learners"],
                 ["#25 Encoder settings", "min_frequency=0.001; scale only for linear model", "289 columns, unseen categories handled, linear solver converges"],
                 ["#26 Lock V3_minutes_swap", "13 features, drop raw HHMM clock columns", "best forest, tied-best linear, removes exact collinearity (r = 1.0000)"],
                 ["#27 No capping / resampling", "leave both out of preprocessing", "measured as noise; imbalance is a Phase 5 choice"],
             ], ["23%", "38%", "39%"])),
        dict(phase="4", title="What we deliberately did not do in preprocessing",
             takeaway="No test rows, no identifier shortcuts, no unlagged history",
             body='<div class="two"><div>'
                  + bp.ul([
                      "<strong>No rolling history features</strong> (7-day carrier route rate, hourly airport throughput): legitimate only if properly lagged, listed as future work.",
                      "<strong>No target encoding of airports:</strong> 100,000 rows / 628 airports would need inner CV to avoid leakage; one-hot + min_frequency handles the tail.",
                      "<strong>No FLIGHT_NUMBER or TAIL_NUMBER</strong> even though both would raise CV score: identifiers, and tail is assigned after schedule publication.",
                  ]) + '</div><div>'
                  + bp.ul([
                      "<strong>No tuning in this phase:</strong> default learners are measuring instruments for feature sets; hyperparameters belong to Phase 5.",
                      "<strong>No test rows in the ablation:</strong> the test set is scored once, in Phase 6.",
                      "<strong>Key number:</strong> cor(SCHEDULED_DEPARTURE, dep_minute) = 1.0000 — the single change worth +1.3 F1 points.",
                  ]) + '</div></div>'),
    ],
    5: [
        dict(phase="5", title="Phase 5 decisions — #20, #24, #28, #29",
             takeaway="XGBoost wins both validation schemes; the optimistic number is never quoted alone",
             body=bp.table(["Decision", "What we chose", "Why"], [
                 ["#20 Day-grouped GroupKFold", "5 folds with zero shared days", "daily rates vary sevenfold; random splits let the model learn the day"],
                 ["#24 Search budget", "20 LR / 6 RF / 10 XGB candidates × 5 folds = 200 fits", "ranked by mean PR-AUC; one job per configuration/fold, resumable"],
                 ["#28 Lock XGBoost", "600 rounds, depth 7, lr 0.05, scale_pos_weight=3", "wins both schemes, best calibrated, ~25,500 leaves vs 1.6 M for forest"],
                 ["#29 Top-k operating rule", "flag highest-scoring 18.61% of held-out rows", "0.5 cut is meaningless at this prevalence; per-model tuned cuts bias trees"],
             ], ["25%", "38%", "37%"])
              + '<div class="callout">Decision #28 reporting rule: stratified F1 0.3704 is never '
              'quoted alone — day-grouped 0.3459 and the two unseen-period numbers sit beside it.</div>'),
        dict(phase="5", title="What we deliberately did not do in modelling",
             takeaway="Four algorithm families, no test-set tuning, no headline accuracy",
             body='<div class="two"><div>'
                  + bp.ul([
                      "<strong>No tuning on the test set:</strong> not once, not for the threshold, not for the model.",
                      "<strong>No fifth algorithm</strong> (neural net, k-NN, boosted linear): trivial, linear, bagged and boosted trees already cover the space.",
                      "<strong>No SMOTE or undersampling:</strong> <code>scale_pos_weight</code> inside the search is cheaper and measurable.",
                  ]) + '</div><div>'
                  + bp.ul([
                      "<strong>No accuracy headline:</strong> an 81.4% base rate flatters every model.",
                      "<strong>No stopping at the stratified numbers</strong> because they looked better; the day-grouped column is in the same table and font size.",
                      "<strong>354 measured fits</strong> total across the project, all through <code>scripts/run_jobs.py</code>.",
                  ]) + '</div></div>'),
    ],
    6: [
        dict(phase="6", title="Phase 6 decisions — #28, #29, #30, #31",
             takeaway="The threshold was fixed from training data before a single test row was scored",
             body=bp.table(["Decision", "What we chose", "Why"], [
                 ["#28 Four numbers together", "day-grouped 0.3459 · test 0.4025 · unseen 0.2297 · unseen retuned 0.3299", "each answers a different question; quoting one alone misleads"],
                 ["#29 Top-k comparison rule", "same 18.61% flag rate for every model", "only rule identical for every model at this prevalence"],
                 ["#30 Frozen threshold 0.3929", "maximises F1 on day-grouped OOF scores (80,000 train rows)", "training-only, written down before test scoring, far from useless 0.5"],
                 ["#31 Risk score wording", "never call the output a probability", "calibration over-predicts observed rate by 5–25 points in every bin"],
             ], ["22%", "40%", "38%"])),
        dict(phase="6", title="What we deliberately did not do in evaluation",
             takeaway="One test pass, no convenient omissions, no probability calibrator",
             body='<div class="two"><div>'
                  + bp.ul([
                      "<strong>No threshold tuned on the test set:</strong> that would have lifted the headline from 0.4025 to ~0.43 dishonestly.",
                      "<strong>No probability calibrator:</strong> it would improve Brier but need refitting every period, hiding the drift the unseen-period test exposes.",
                      "<strong>No re-scoring the test set</strong> after any change: one pass, one number.",
                  ]) + '</div><div>'
                  + bp.ul([
                      "<strong>No hiding hard segments:</strong> early morning (recall 0.25) and Nov-Dec (F1 0.2297) stay in the report — they are the most useful part.",
                      "<strong>No accuracy headline</strong> (0.6546) because the base rate is 0.8139.",
                      "<strong>Fixed bands before looking:</strong> 6 hour, 5 distance, 14 airline, 12 month bands (#43).",
                  ]) + '</div></div>'),
    ],
    7: [
        dict(phase="7", title="Phase 7 decisions — #32, #33, #34",
             takeaway="TreeSHAP via pred_contribs, three staff-facing groups, association not causation",
             body=bp.table(["Decision", "What we chose", "Why"], [
                 ["#32 pred_contribs=True", "XGBoost TreeSHAP instead of shap.TreeExplainer", "TreeExplainer cannot parse xgboost 3.x base_score string; reconstruction error 3.31e-06 proves exactness"],
                 ["#33 Three staff-facing groups", "calendar/season, departure time, arrival time", "staff think 'when does it leave', not dep_minute vs dep_hour; grouped sum stays exact"],
                 ["#34 Association + stability", "Spearman 0.978 on 400 early-morning rows", "day_of_year first is seasonality plus 2015-specific weeks; ranking is robust across segments"],
             ], ["24%", "33%", "43%"])),
        dict(phase="7", title="What we deliberately did not do in explainability",
             takeaway="No causal story, no percentage points, no cherry-picked examples",
             body='<div class="two"><div>'
                  + bp.ul([
                      "<strong>No causal claims:</strong> 'airline NK raises the risk score' means it was late more often in 2015, not that NK causes delay.",
                      "<strong>No hiding correlated-feature credit:</strong> <code>dep_minute</code> and <code>dep_hour</code> split their contribution; the notebook says so.",
                      "<strong>No percentages:</strong> SHAP values are log-odds; converting them to 'percentage points' would be a fabrication.",
                  ]) + '</div><div>'
                  + bp.ul([
                      "<strong>No cherry-picked examples:</strong> three deterministic cases selected by rule, one of them a failure.",
                      "<strong>No explaining all 20,000 rows:</strong> 800 for the global ranking plus three local cases (Spearman 0.978 stability check) answer the question in under a minute.",
                      "<strong>Wording rule:</strong> 'raises / lowers the risk score' everywhere.",
                  ]) + '</div></div>'),
    ],
    8: [
        dict(phase="8", title="Phase 8 decisions — #35, #36, #37",
             takeaway="A deployable artifact with no dataset at runtime, honest warnings on screen",
             body=bp.table(["Decision", "What we chose", "Why"], [
                 ["#35 Calendar derivation", "date.isoweekday() (1 = Monday)", "matches dataset convention verified in Phase 1; an off-by-one would shift every prediction"],
                 ["#36 Five warnings / captions", "late evening, early morning, >3 h time mismatch, year outside 2015, unknown category", "each maps to measured evidence from Phases 3, 6 and 8; staff see blind spots"],
                 ["#37 Artifact + tests + sensitivity", "2.25 MB joblib, 8/8 AppTest checks, month sensitivity 0.0226 mean", "self-contained app needing no dataset, plus a measured answer on seasonality"],
                 ["#47 No dataset at runtime", "artifact + metadata only", "avoids 592 MB load and feature-code drift between training and serving"],
             ], ["25%", "37%", "38%"])),
        dict(phase="8", title="What we deliberately did not do in the application",
             takeaway="Live deployment is documented, not executed; the prototype stays decision support",
             body='<div class="two"><div>'
                  + bp.ul([
                      "<strong>No Streamlit Community Cloud deployment:</strong> steps are in <code>docs/deployment.md</code>; a public endpoint on 2015 data invites misuse (#37).",
                      "<strong>No dataset reading in the app:</strong> slower, needs 592 MB at runtime, and lets feature code drift (#47).",
                      "<strong>No bare probability:</strong> the score is labelled a risk score, with the reason on screen.",
                  ]) + '</div><div>'
                  + bp.ul([
                      "<strong>No hiding weak segments:</strong> early-morning caption and year warning are visible, not buried in a footnote.",
                      "<strong>No batch-scoring page or database:</strong> one single-flight form answers the use case; more would be scope creep.",
                      "<strong>Reload check:</strong> <code>[10765, 5513, 1395, 2327]</code> matches the Phase 6 confusion matrix exactly.",
                  ]) + '</div></div>'),
    ],
}


def render(slide_list: list[dict]) -> str:
    parts = []
    for idx, s in enumerate(slide_list, 1):
        accent = bp.ACCENTS[s["phase"]]
        badge = bp.PHASE_NAMES[s["phase"]]
        figs = s.get("figs") or []
        if figs and not s.get("body"):
            cols = s.get("cols", 2)
            rows = (len(figs) + cols - 1) // cols
            body = (f'<div class="figs cols-{cols}" '
                    f'style="grid-template-rows:repeat({rows},minmax(0,1fr))">'
                    + "".join(bp.img_tag(n) for n in figs) + '</div>')
        else:
            body = s.get("body", "")
        parts.append(
            f'<section class="slide{" cover" if s.get("cover") else ""}" '
            f'style="--accent:{accent}">'
            f'<div class="head"><span class="badge">{badge}</span>'
            f'<h1 class="title">{html.escape(s["title"])}</h1>'
            f'<p class="takeaway">{html.escape(s["takeaway"])}</p></div>'
            f'<div class="body">{body}</div>'
            f'<div class="foot"><span>Flight Delay Early Alert · Introduction &amp; Phases 0–8 · '
            f'risk scores, not probabilities</span><span>{idx} / {len(slide_list)}</span></div>'
            f'</section>'
        )
    return ('<!doctype html><html lang="en"><head><meta charset="utf-8">'
            '<title>Flight Delay Early Alert - Phase Presentation</title>'
            f'<style>{bp.CSS}</style></head><body>{"".join(parts)}</body></html>')


def build(phase: int) -> Path:
    assert 0 <= phase <= 8, "phase must be 0..8"
    chosen = list(INTRO)
    for p in range(1, phase + 1):
        chosen += [s for s in bp.slides if s["phase"] == str(p)]
        chosen += PHASE_EXTRA.get(p, [])
    if phase == 8:
        chosen += [s for s in bp.slides if s["phase"] == "END"]
    name = "phase_00_introduction.pdf" if phase == 0 else f"phase_{phase:02d}.pdf"
    out = OUT_DIR / name
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    html_text = render(chosen)
    with tempfile.TemporaryDirectory(prefix="phase_pdf_") as tmp:
        f = Path(tmp) / "deck.html"
        f.write_text(html_text, encoding="utf-8")
        cmd = [str(bp.EDGE), "--headless=new", "--disable-gpu", "--no-first-run",
               "--no-pdf-header-footer", f"--user-data-dir={Path(tmp) / 'profile'}",
               f"--print-to-pdf={out}", f.as_uri()]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if not out.is_file():
            raise RuntimeError(f"Edge failed ({result.returncode}): {result.stderr[-1000:]}")
    pages = len(PdfReader(str(out)).pages)
    assert pages == len(chosen), f"page count {pages} != slide count {len(chosen)}"
    print(f"Created {out.relative_to(ROOT)}: {pages} slides, {out.stat().st_size / 1e6:.2f} MB")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", type=int, default=0, choices=range(0, 9),
                        help="0 = introduction only; N = introduction + phases 1..N")
    args = parser.parse_args()
    build(args.phase)


if __name__ == "__main__":
    main()
