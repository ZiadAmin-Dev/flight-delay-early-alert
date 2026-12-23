"""Build the Phase 0-8 presentation PDF from the project's verified evidence.

Run from the project root:
    python scripts/build_presentation.py

Reads the 35 figures in reports/figures/ and the recorded numbers in docs/phases/,
renders a 16:9 HTML slide deck, then prints it to PDF with Microsoft Edge headless.
Output: reports/Flight_Delay_Early_Alert_Presentation.pdf
"""
from __future__ import annotations

import base64
import html
import shutil
import subprocess
import tempfile
from pathlib import Path

from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "reports" / "figures"
OUT_PDF = ROOT / "reports" / "Flight_Delay_Early_Alert_Presentation.pdf"
EDGE = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")

ACCENTS = {
    "0": "#1b365d",
    "1": "#1b365d",
    "2": "#2b6cb0",
    "3": "#0f766e",
    "4": "#7c3aed",
    "5": "#b45309",
    "6": "#be123c",
    "7": "#4338ca",
    "8": "#047857",
    "END": "#1b365d",
}
PHASE_NAMES = {
    "0": "PHASE 0 · OVERVIEW",
    "1": "PHASE 1 · PROBLEM & DATA",
    "2": "PHASE 2 · CLEANING",
    "3": "PHASE 3 · EDA",
    "4": "PHASE 4 · PREPROCESSING & FEATURES",
    "5": "PHASE 5 · MODELLING",
    "6": "PHASE 6 · EVALUATION",
    "7": "PHASE 7 · EXPLAINABILITY",
    "8": "PHASE 8 · APPLICATION",
    "END": "SUMMARY & CLOSING",
}

slides: list[dict] = []
used_figures: list[str] = []


def slide(phase: str, title: str, takeaway: str, body: str = "",
          figs: list[str] | None = None, cols: int = 2, cover: bool = False) -> None:
    figs = figs or []
    for name in figs:
        assert (FIG_DIR / name).is_file(), f"missing figure: {name}"
    slides.append(dict(phase=phase, title=title, takeaway=takeaway,
                       body=body, figs=figs, cols=cols, cover=cover))


def ul(items: list[str]) -> str:
    return "<ul>" + "".join(f"<li>{x}</li>" for x in items) + "</ul>"


def table(headers: list[str], rows: list[list[str]], widths: list[str] | None = None) -> str:
    cols = ""
    if widths:
        cols = "<colgroup>" + "".join(f'<col style="width:{w}">' for w in widths) + "</colgroup>"
    head = "".join(f"<th>{h}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<table class="data">{cols}<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'


def img_tag(name: str) -> str:
    assert (FIG_DIR / name).is_file(), f"missing figure: {name}"
    used_figures.append(name)
    data = base64.b64encode((FIG_DIR / name).read_bytes()).decode("ascii")
    caption = name.replace("_", " ").replace(".png", "")
    return (f'<figure><div class="imgbox"><img src="data:image/png;base64,{data}" '
            f'alt="{html.escape(caption)}"></div>'
            f'<figcaption>{html.escape(caption)}</figcaption></figure>')


# ----------------------------- SLIDES -----------------------------------------

slide("0", "Flight Delay Early Alert",
      "Predicting 15+ minute arrival delays from the published schedule only",
      '<div class="cover-main">'
      '<div class="cover-metrics">'
      '<div><span class="big">0.3459</span><span class="lbl">Day-grouped CV F1</span></div>'
      '<div><span class="big">0.4025</span><span class="lbl">Random-split test F1</span></div>'
      '<div><span class="big">0.2297</span><span class="lbl">Unseen-period F1 (Nov-Dec)</span></div>'
      '</div>'
      '<p class="cover-note">Explainable AI (SHAP) · Streamlit decision-support app<br>'
      'US BTS 2015 Flight Delays and Cancellations · 5,819,079 scheduled flights</p>'
      '<p class="cover-meta">University Machine Learning Project · Phase 0 → Phase 8 · '
      'Outputs are <strong>risk scores, not probabilities</strong></p>'
      '</div>', cover=True)

slide("0", "Roadmap: Phase 0 to Phase 8",
      "One phase at a time; every decision logged and every number traceable to an output",
      table(["Phase", "Question answered", "Deliverable", "Evidence"], [
          ["0", "What are we building and why?", "Brief, requirements, forbidden columns", "docs/00, 01, 02"],
          ["1", "What is a row and where is the answer?", "Label, leakage map, full-file scan", "notebook 01 · 2 figs"],
          ["2", "Which rows cannot answer the question?", "4 cleaning rules, sample, split", "notebook 02 · 1 fig"],
          ["3", "What drives delays in the data?", "Streamed rates, six findings", "notebook 03 · 17 figs"],
          ["4", "Which schedule features should we use?", "13 features, 90-fit ablation", "notebook 04 · 1 fig"],
          ["5", "Which model wins honestly?", "200 search + 55 comparison fits", "notebook 05 · 3 figs"],
          ["6", "How well does it hold up?", "Frozen cut, one test scoring, 4 estimates", "notebook 06 · 5 figs"],
          ["7", "Why did it say that?", "TreeSHAP, local cases, stability", "notebook 07 · 6 figs"],
          ["8", "How do staff use it?", "Artifact, Streamlit app, 8/8 checks", "app/ · tests/test_app.py"],
      ], ["8%", "33%", "35%", "24%"]))

slide("0", "Ground rules and the leakage map",
      "Only facts known when the schedule is published may enter the model",
      '<div class="two">'
      '<div>' + ul([
          "<strong>Question:</strong> given only the published schedule, will a US domestic flight arrive 15+ minutes late?",
          "<strong>Label:</strong> <code>is_delayed = ARRIVAL_DELAY &gt;= 15</code> (BTS industry definition, Decision #6).",
          "<strong>Why it matters:</strong> an early warning lets staff hold connections or move a spare aircraft before the day of operation.",
          "<strong>Leakage guard:</strong> 20 forbidden columns enforced by <code>assert_no_forbidden</code> in <code>src/config.py</code>.",
      ]) + '</div><div>' + table(["Forbidden group", "Columns"], [
          ["Observed on the day", "DEPARTURE_TIME, DEPARTURE_DELAY, TAXI_OUT, WHEELS_OFF, ELAPSED_TIME, AIR_TIME, WHEELS_ON, TAXI_IN, ARRIVAL_TIME, ARRIVAL_DELAY"],
          ["Outcome", "CANCELLED, DIVERTED, CANCELLATION_REASON"],
          ["Five delay causes", "Sum exactly to ARRIVAL_DELAY on all 1,063,438 delayed flights"],
          ["Identifiers", "TAIL_NUMBER, FLIGHT_NUMBER"],
      ], ["34%", "66%"]) + '</div></div>'
      '<div class="callout">All learned transforms (imputer, encoder, scaler) fit on training rows inside a scikit-learn Pipeline · '
      '<code>RANDOM_STATE = 42</code> · test set scored once at the end of Phase 6.</div>')

slide("1", "One year of every US domestic flight",
      "5,819,079 × 31 — one row is one scheduled flight; 18.61% of arrivals are 15+ minutes late",
      figs=["01_target_balance.png", "01_delay_distribution.png"])

slide("1", "The missingness identity and the answer written three times",
      "Cancelled + diverted = 105,071 = the missing arrival delays: structural, not random",
      '<div class="two">'
      '<div>' + table(["Column", "Missing rows", "Why"], [
          ["ARRIVAL_DELAY", "105,071", "the flight never arrived"],
          ["CANCELLED / DIVERTED", "89,884 / 15,187", "sum = 105,071 exactly"],
          ["TAIL_NUMBER", "14,721", "aircraft unassigned at publication"],
          ["SCHEDULED_TIME", "6", "six cancelled flights"],
      ], ["36%", "24%", "40%"]) + '</div>'
      '<div>' + ul([
          "<strong>The target:</strong> 1,063,438 delayed (18.61%) of arriving flights; mean delay 4.41 min, sd 39.27 min, range −87 to 1,971 min (−87 to 32.8 h late).",
          "<strong>The answer appears three times:</strong> <code>ARRIVAL_DELAY</code>, <code>ARRIVAL_TIME</code>, and five delay-cause columns that sum exactly to <code>ARRIVAL_DELAY</code>.",
          "<strong>0 duplicate rows</strong> — every row is a distinct flight, so the validation risk is same-day overlap, not duplicates.",
          "<strong>Accuracy is a trap:</strong> predicting “on time” always scores 81.39%.",
          "<strong>14 carriers · 628 origin / 629 destination airports · 365 days.</strong>",
      ]) + '</div></div>')

slide("2", "Four cleaning rules — 5,819,079 → 5,714,007",
      "Remove the rows that cannot answer the question; keep extreme delays because the label is a threshold",
      '<div class="split">'
      '<div class="txt">' + table(["Rule", "Rows removed"], [
          ["Drop cancelled (no arrival delay)", "89,884"],
          ["Drop diverted", "15,187"],
          ["Drop missing block time", "0"],
          ["Drop SCHEDULED_ARRIVAL = 2400", "1"],
          ["<strong>Total removed</strong>", "<strong>105,072</strong>"],
          ["<strong>Rows kept</strong>", "<strong>5,714,007</strong>"],
      ], ["76%", "24%"]) + ul([
          "<strong>1,063,438 delayed (18.61%)</strong> / 4,650,569 on time (81.39%).",
          "Kept 868 flights &gt; 12 h late and 32 &gt; 24 h late: a 2 h and an 8 h delay are the same answer to a 15-min threshold.",
          "No imputation here: it must be fitted on training rows only, so it lives inside the model pipeline.",
      ]) + '</div>'
      '<div class="figcol">' + img_tag("02_cleaning_removed.png") + '</div></div>')

slide("3", "The clock is the strongest signal",
      "Delay accumulates through the day as aircraft rotate: 9.0% at 06:00 → 24.5% at 17:00",
      figs=["03_departure_hour_vs_delay.png", "03_departure_hour_boxplot.png",
            "03_hour_weekday_heatmap.png"], cols=3)

slide("3", "Calendar and day-level volatility",
      "Some days are 6% late, others 44% — this finding drove day-grouped validation",
      figs=["03_delay_histogram_zoom.png", "03_delay_histogram_log.png",
            "03_month_and_weekday_vs_delay.png", "03_monthly_volume.png",
            "03_daily_delay_rate.png"], cols=3)

slide("3", "Carriers differ — association, not cause",
      "Delay rate ranges 11.3% (HA) to 29.7% (NK) across 14 carriers; exact rates use all 5.7M rows",
      figs=["03_airline_vs_delay.png", "03_airline_volume_vs_rate.png",
            "03_origin_top20.png"], cols=3)

slide("3", "Airports, frequency tail and distance",
      "8.5% (ITO) → 24.7% (HPN) for airports with 5,000+ departures; rare levels merged inside the encoder",
      figs=["03_origin_volume_vs_delay.png", "03_airport_frequency.png",
            "03_distance_vs_delay.png", "03_blocktime_vs_distance.png"], cols=2)

slide("3", "Why delays happen: an operational cascade",
      "Late aircraft + airline-internal causes = 73.8% of delay minutes; weather only 5.1%",
      '<div class="split">'
      '<div class="txt">' + table(["Delay cause", "Share of minutes"], [
          ["Late aircraft", "40.8%"],
          ["Airline", "33.0%"],
          ["Air system", "23.4%"],
          ["Weather", "5.1%"],
          ["Security", "small residual"],
      ], ["62%", "38%"]) + ul([
          "Rates by hour, weekday, month, airline, origin and day computed on <strong>all 5,714,007 cleaned rows</strong> via chunked aggregation.",
          "Plots needing individual rows (boxplots, scatters, correlation) use the 100,000-flight sample and say so in their titles.",
          "<strong>12.44% October → 23.48% June</strong>; Thursday 20.0%, Saturday 16.0%; best day 6.4% (13 Oct), worst 43.7% (30 Dec).",
      ]) + '</div>'
      '<div class="figcol two-stack">' + img_tag("03_delay_cause_breakdown.png")
      + img_tag("03_correlation_heatmap.png") + '</div></div>')

slide("3", "Six EDA findings → six decisions",
      "Every chart changed a modelling choice; nothing was decorated for its own sake",
      table(["Finding (full-file number)", "Decision it changed"], [
          ["Delay rate climbs 9.0% → 24.5% through the day", "Engineer minutes-since-midnight and time-of-day features (#22)"],
          ["Daily rate swings 6.4% → 43.7%", "Add day-grouped CV and an unseen-period test (#20, #28)"],
          ["Carrier spread 11.3% → 29.7%, airport 8.5% → 24.7%", "Keep AIRLINE and airports as one-hot categories; treat as association"],
          ["Heavy-tailed airport frequency", "Merge categories below 0.1% of training rows inside OneHotEncoder (#25)"],
          ["Block time tracks distance near-linearly", "Keep both; they describe schedule padding, not the same variable"],
          ["73.8% of delay minutes are operational cascade", "Do not promise weather or aircraft-rotation features that are not in the file"],
      ], ["50%", "50%"]))

slide("4", "Nine feature sets, 90 measured fits",
      "The ablation chose the features — median imputation, rare-category merging and five engineered time features",
      '<div class="split">'
      '<div class="txt">' + ul([
          "<strong>Split:</strong> stratified 100,000-flight sample (18.61% delayed), 80,000 train / 20,000 test, seed 42.",
          "<strong>Pipeline:</strong> median imputation for numerics; <code>OneHotEncoder(min_frequency=0.001)</code> for categories; scaler only in the linear branch.",
          "<strong>Five engineered features:</strong> <code>dep_minute</code>, <code>dep_hour</code>, <code>arrival_minute</code>, <code>is_weekend_flight</code>, <code>day_of_year</code>.",
          "<strong>Key number:</strong> <code>corr(SCHEDULED_DEPARTURE, dep_minute) = 1.0000</code> — dropping the raw HHMM clock columns was worth +1.3 F1 points.",
          "<strong>9 variants × 2 learners × 5 folds = 90 fits</strong> on training rows only.",
      ]) + '</div>'
      '<div class="figcol">' + img_tag("04_feature_variants_cv.png") + '</div></div>')

slide("4", "Locked feature set: V3_minutes_swap",
      "13 features, 289 encoded columns — chosen by measurement, not by hand",
      '<div class="two"><div>'
      + table(["Feature group", "Columns"], [
          ["Calendar", "MONTH, DAY, DAY_OF_WEEK, day_of_year, is_weekend_flight"],
          ["Scheduled times", "SCHEDULED_DEPARTURE, SCHEDULED_ARRIVAL, dep_minute, dep_hour, arrival_minute"],
          ["Route / carrier", "AIRLINE, ORIGIN_AIRPORT, DESTINATION_AIRPORT"],
          ["Schedule geometry", "DISTANCE, SCHEDULED_TIME"],
      ], ["28%", "72%"])
      + '</div><div>' + ul([
          "<strong>Winner:</strong> <code>V3_minutes_swap</code> — swap raw HHMM clock columns for minutes-since-midnight.",
          "<strong>Engineered features</strong> added +0.65 F1 over raw columns; <code>is_peak_hour</code> lost (RF 0.3241 vs 0.3303 without it).",
          "<strong><code>DAY</code> alone</strong> lost (RF 0.3168 vs 0.3429); <strong>dropping <code>day_of_year</code></strong> cost 1–3 F1 points.",
          "Best ablation F1 (RF) 0.3429; worst 0.2874.",
          "<code>assert_no_forbidden</code> verifies zero forbidden columns before every fit.",
      ]) + '</div></div>')

slide("5", "200 search fits, ranked by PR-AUC",
      "Tuning is real and reproducible; candidates ranked by threshold-free PR-AUC, then compared by top-k F1",
      figs=["05_search_candidates.png", "05_default_vs_tuned.png"])

slide("5", "Two validation schemes — the same-day advantage",
      "Holding out whole days costs the tree ensembles ~2 F1 points; XGBoost still wins",
      '<div class="split">'
      '<div class="txt">' + table(["Model", "Stratified F1", "Day-grouped F1"], [
          ["DummyClassifier", "0.1873", "0.1870"],
          ["LogisticRegression (tuned)", "0.2980", "0.2935"],
          ["RandomForest (tuned)", "0.3478", "0.3272"],
          ["<strong>XGBoost (tuned)</strong>", "<strong>0.3704</strong>", "<strong>0.3459</strong>"],
      ], ["46%", "27%", "27%"]) + ul([
          "<strong>55 fits</strong> in the final comparison table (4 baselines, 3 tuned, 4 day-grouped).",
          "Zero days shared between train and validation in all five day-grouped folds.",
          "Tuning gains: XGBoost +0.9, Random Forest +0.9, Logistic Regression −0.1 F1 points.",
      ]) + '</div>'
      '<div class="figcol">' + img_tag("05_cv_scheme_comparison.png") + '</div></div>')

slide("5", "Locked configuration: tuned XGBoost",
      "Best on both schemes, best calibrated of the three, and small enough to ship and explain",
      '<div class="two"><div>'
      + table(["Parameter", "Value"], [
          ["Rounds / depth / learning rate", "600 / 7 / 0.05"],
          ["scale_pos_weight", "3"],
          ["reg_lambda / min_child_weight", "5 / 10"],
          ["subsample / colsample_bytree", "0.8 / 1.0"],
          ["Tree complexity", "~25,500 leaves"],
          ["Random Forest comparator", "~1.6 million leaves"],
      ], ["56%", "44%"])
      + '</div><div>' + ul([
          "<strong>Decision #28:</strong> XGBoost wins both stratified (0.3704) and day-grouped CV (0.3459).",
          "<strong>Reporting rule:</strong> 0.3704 is <em>never</em> quoted alone — the day-grouped 0.3459 and the two unseen-period numbers always sit beside it.",
          "A 0.5 probability cut is meaningless at 18.61% prevalence: model comparison used a fixed top-k operating rule (18.61% of held-out flights).",
          "All 354 fits in the project ran through the resumable <code>scripts/run_jobs.py</code> queue.",
      ]) + '</div></div>')

slide("6", "Threshold frozen before the test set was scored",
      "0.3929 maximises F1 on day-grouped out-of-fold scores of the 80,000 training rows",
      figs=["06_threshold_tradeoff.png", "06_confusion_matrices.png"])

slide("6", "Four honest estimates — do not quote 0.40 alone",
      "100% of test rows share their calendar day with training; Nov-Dec is a genuinely unseen period",
      '<div class="split">'
      '<div class="txt">' + table(["Estimate", "F1", "What it answers"], [
          ["Day-grouped CV (80k)", "0.3459", "new days, same year"],
          ["Out-of-fold (80k)", "0.3847", "same distribution as train"],
          ["Random-split test (20k)", "0.4025", "new flights, same days"],
          ["Unseen Nov-Dec (16,281)", "0.2297", "new period, frozen cut"],
          ["Unseen Nov-Dec, cut retuned", "0.3299", "threshold drift measured at 0.2201"],
      ], ["40%", "14%", "46%"]) + ul([
          "Test precision <strong>0.2968</strong>, recall <strong>0.6252</strong>; ROC-AUC <strong>0.6975</strong>, PR-AUC <strong>0.3554</strong>, Brier <strong>0.1729</strong>.",
          "Confusion matrix <code>[10765, 5513, 1395, 2327]</code>; 39.2% of flights flagged to catch 62.5% of delays.",
          "Between-day share of delay variance: <strong>0.054</strong>.",
      ]) + '</div>'
      '<div class="figcol">' + img_tag("06_estimate_comparison.png") + '</div></div>')

slide("6", "Risk score, never a probability",
      "Every calibration bin over-predicts the observed rate by 5–25 points",
      '<div class="split">'
      '<div class="txt">' + ul([
          "<code>scale_pos_weight=3</code> deliberately shifts the margin: the score ranks flights well but is not a calibrated probability.",
          "Brier score <strong>0.1729</strong>; no calibrator fitted (Decision #42) because refitting one for each period would hide the drift the unseen-period test exposes.",
          "The app labels the output a <strong>risk score</strong> and uses the fixed cut 0.3929 as an operational dial.",
          "Fewer alerts? Raise the cut. More recall? Lower it. The full curve is in <code>reports/06_threshold_tradeoff.csv</code>.",
      ]) + '</div>'
      '<div class="figcol">' + img_tag("06_calibration_curve.png") + '</div></div>')

slide("6", "Where the model fails: early morning",
      "Bands were fixed before looking at the errors, so the weakness is a finding, not cherry-picking",
      '<div class="split">'
      '<div class="txt">' + ul([
          "<strong>Fixed bands:</strong> six departure-hour bands, five distance bands, all 14 airlines, all 12 months (Decision #43).",
          "<strong>Recall climbs from 0.25</strong> in the early-morning band <strong>to 0.81</strong> in the evening band.",
          "At 06:00 nothing has accumulated yet — the model has no lagged aircraft or weather history, only the schedule.",
          "This is the same reason SHAP shows the early hour <em>pulling the score down</em> on missed morning flights (Phase 7).",
      ]) + '</div>'
      '<div class="figcol">' + img_tag("06_error_by_hour_band.png") + '</div></div>')

slide("7", "Global SHAP matches the EDA",
      "800 fixed-seed test rows, TreeSHAP via pred_contribs, reconstruction error 3.31e-06",
      figs=["07_global_bar.png", "07_global_beeswarm.png"])

slide("7", "The clock effect, now measured on the model",
      "SHAP value rises with departure minute; local case 1 is a high-risk flight the model got right",
      '<div class="split">'
      '<div class="txt">' + ul([
          "<strong>Top mean |SHAP|:</strong> <code>day_of_year</code> 0.311, <code>dep_minute</code> 0.292, <code>AIRLINE</code> 0.161, destination 0.133, origin 0.123.",
          "SHAP base value: <strong>−0.3504</strong> (raw margin, log-odds); 289 encoded columns aggregated back to the 13 original features.",
          "<strong>Local case 1 — 0.9155, correct:</strong> 17:40 departure from Denver in early January; date, airport and hour push the risk up.",
          "Staff-facing groups: calendar / season, departure time of day, arrival time of day.",
      ]) + '</div>'
      '<div class="figcol two-stack">' + img_tag("07_dependence_dep_minute.png")
      + img_tag("07_local_1.png") + '</div></div>')

slide("7", "Local cases: one miss, one low-risk flight",
      "Explanations show why the model is wrong, not just that it is wrong",
      '<div class="split">'
      '<div class="txt">' + ul([
          "<strong>Local case 2 — 0.3922, missed:</strong> early-morning departure where ORD and the airline raise the score, but the early hour pulls it back down.",
          "<strong>Local case 3 — 0.0381:</strong> low-risk schedule with all major factors pulling down.",
          "<strong>Stability check:</strong> global ranking vs 400 early-morning rows → Spearman <strong>0.978</strong>.",
          "Three deterministic cases so the explanation can be reproduced exactly.",
      ]) + '</div>'
      '<div class="figcol two-stack">' + img_tag("07_local_2.png")
      + img_tag("07_local_3.png") + '</div></div>')

slide("7", "How we word explanations",
      "Association, not causation — and a stated caveat on the top-ranked feature",
      '<div class="two"><div>' + ul([
          "<strong>Exactness:</strong> <code>pred_contribs=True</code> gives the same TreeSHAP values; margin reconstruction error <strong>3.31e-06</strong> over 800 rows.",
          "<strong>Why not <code>shap.TreeExplainer</code>:</strong> it cannot parse xgboost 3.x's saved <code>base_score</code> string in this environment (Decision #32).",
          "<strong>Grouping:</strong> 289 encoded columns → 13 features → 3 staff-facing concepts, keeping the reconstructed margin exact.",
      ]) + '</div><div>' + ul([
          "<strong>Wording rule (Decision #33):</strong> “raises / lowers the risk score”, never “causes the delay”.",
          "<strong><code>day_of_year</code> caveat (#45):</strong> it carries real seasonality <em>and</em> 2015-specific weeks — part of its importance does not generalise, which is why the unseen-period F1 drops.",
          "<strong>Technical expander:</strong> all 13 per-feature SHAP values remain available for anyone who wants the detail.",
      ]) + '</div></div>')

slide("8", "The Streamlit decision-support app",
      "Enter the published schedule only — no dataset at runtime, no passenger data",
      '<div class="two"><div>' + ul([
          "<strong>Input form:</strong> date, airline, origin/destination, scheduled departure and arrival, block time, distance.",
          "<strong>Derived features:</strong> <code>src/features.py:add_engineered_features</code> — the same code used in training, so training and serving cannot drift.",
          "<strong>Artifact:</strong> <code>models/flight_delay_pipeline.joblib</code> (2.25 MB) + <code>models/metadata.json</code> (features, categories, defaults, threshold, metrics).",
          "<strong>Output:</strong> risk score, flag at 0.3929, grouped SHAP factors in plain language, plus a technical expander.",
          "<strong>Defaults</strong> come from metadata (typical flight: WN, SFO → LAX, 06:00 → 08:20, 15 Jun 2015).",
      ]) + '</div><div>' + table(["Guard / warning", "Trigger"], [
          ["Friendly error", "required custom category blank; same origin and destination"],
          ["Late-evening warning", "departure 22:00–04:59 (delay accumulation)"],
          ["Early-morning caveat", "weakest recall band (0.25)"],
          ["Time mismatch warning", "arrival vs departure + block time &gt; 3 h (time zones)"],
          ["Extrapolation warning", "flight year outside 2015"],
          ["Unknown category warning", "airline or airport not seen in training"],
      ], ["35%", "65%"]) + '</div></div>')

slide("8", "Verified deliverable; deployment deliberately not executed",
      "The reloaded artifact reproduces the exact Phase 6 confusion matrix; 8/8 automated checks pass",
      '<div class="two"><div>' + ul([
          "<strong>Reload check:</strong> <code>[10765, 5513, 1395, 2327]</code> matches Phase 6 exactly.",
          "<strong>8/8 AppTest checks</strong> in <code>tests/test_app.py</code>: valid input, missing field, unknown category, same airport, late-evening warning, SHAP section, grouped factor wording, out-of-range year.",
          "<strong>Month sensitivity:</strong> changing only the month moves the score by 0.0226 on average, 0.0443 maximum — seasonality is a measured, disclosed effect.",
          "<strong>Live launch:</strong> <code>python -m streamlit run app/streamlit_app.py</code> → <code>http://localhost:8501</code>.",
      ]) + '</div><div>' + table(["Decision", "Rule"], [
          ["#37", "No public prediction endpoint on 2015 data; steps documented in docs/deployment.md"],
          ["#46", "App defaults read from models/metadata.json, not hard-coded"],
          ["#47", "App never reads the dataset — artifact + metadata only"],
          ["#31", "Output called a risk score everywhere"],
          ["#53", "Code, docs, notebooks, figures and artifact published as a public GitHub repo"],
      ], ["14%", "86%"]) + '</div></div>')

slide("END", "Honest results — the four numbers that go together",
      "Quoting 0.40 alone overstates next-month performance; quoting 0.23 alone hides threshold drift",
      table(["Estimate", "F1", "ROC-AUC", "PR-AUC", "Context"], [
          ["Dummy baseline", "0.1873", "0.5000", "0.1861", "the floor (18.61% prevalence)"],
          ["Tuned Logistic Regression", "0.2980", "0.6394", "0.2718", "stratified 5-fold CV"],
          ["Tuned Random Forest", "0.3478", "0.6800", "0.3308", "stratified; 0.3272 day-grouped"],
          ["Tuned XGBoost (stratified)", "0.3704", "0.6943", "0.3549", "5-fold CV, 80,000 train rows"],
          ["<strong>XGBoost (day-grouped)</strong>", "<strong>0.3459</strong>", "<strong>0.6751</strong>", "<strong>0.3227</strong>", "<strong>no shared days</strong>"],
          ["<strong>Test set (frozen 0.3929)</strong>", "<strong>0.4025</strong>", "<strong>0.6975</strong>", "<strong>0.3554</strong>", "<strong>precision 0.2968, recall 0.6252</strong>"],
          ["<strong>Unseen Nov-Dec</strong>", "<strong>0.2297</strong>", "<strong>0.5936</strong>", "<strong>—</strong>", "<strong>0.3299 with retuned cut 0.2201</strong>"],
      ], ["30%", "12%", "13%", "13%", "32%"]))

slide("END", "Limitations and deliberate non-actions",
      "Stated openly so the project survives a “how do you know?” question",
      '<div class="two"><div>' + ul([
          "<strong>One year only (2015):</strong> no multi-year validation; seasonal and day-specific effects cannot be separated completely.",
          "<strong>Missing signals:</strong> no weather, no rolling aircraft-rotation history — the main reason performance ceilings near 0.70 ROC-AUC.",
          "<strong>100,000-flight modelling sample:</strong> one CPU core and 1 GB RAM made 354 fits on the full 5.7 M rows infeasible; all descriptive rates still use every cleaned row.",
          "<strong>No probability calibration:</strong> deliberate (Decision #42) so drift stays visible; output is a risk score.",
      ]) + '</div><div>' + ul([
          "<strong>No live deployment:</strong> a public endpoint on 2015 data invites misuse (Decision #37); local launch is supported.",
          "<strong>Cancellation is a different target</strong> and would need its own label and threshold.",
          "<strong>Future work:</strong> retrain monthly and re-tune the cut quarterly; add properly lagged weather and rolling airport/history features.",
          "<strong>Reproducibility:</strong> 7 executed notebooks, 35 figures, 354 measured fits, 33 documentation files, 8/8 app checks.",
      ]) + '</div></div>')

slide("END", "Decision support, not automation",
      "Staff see the risk score, the reasons and the blind spots — then make the call",
      '<div class="cover-main">'
      '<div class="cover-metrics">'
      '<div><span class="big">7</span><span class="lbl">Executed notebooks</span></div>'
      '<div><span class="big">35</span><span class="lbl">Figures in this deck</span></div>'
      '<div><span class="big">354</span><span class="lbl">Measured fits</span></div>'
      '<div><span class="big">8/8</span><span class="lbl">App checks passed</span></div>'
      '</div>'
      '<p class="cover-note"><strong>Run it:</strong> <code>python -m streamlit run app/streamlit_app.py</code> → http://localhost:8501<br>'
      '<strong>Repository:</strong> https://github.com/ZiadAmin-Dev/flight-delay-early-alert<br>'
      '<strong>Source of truth:</strong> docs/04_progress.md · docs/03_decisions_log.md · docs/05_final_report.md</p>'
      '<p class="cover-meta">Questions?</p></div>', cover=True)


# ----------------------------- RENDER -----------------------------------------

CSS = """
@page { size: 13.333in 7.5in; margin: 0; }
* { box-sizing: border-box; }
html, body { margin: 0; padding: 0; background: #ffffff;
  font-family: 'Segoe UI', 'DejaVu Sans', Arial, sans-serif; color: #1e293b; }
.slide { width: 13.333in; height: 7.5in; padding: 0.34in 0.50in 0.28in;
  position: relative; overflow: hidden; page-break-after: always;
  display: flex; flex-direction: column; border-top: 0.09in solid var(--accent); }
.slide:last-child { page-break-after: auto; }
.head { flex: 0 0 auto; border-bottom: 1px solid #e2e8f0; padding-bottom: 0.10in; margin-bottom: 0.14in; }
.badge { display: inline-block; background: var(--accent); color: #fff; font-size: 9.5pt;
  font-weight: 700; letter-spacing: 0.9px; padding: 3px 10px; border-radius: 3px; }
.title { font-size: 24pt; font-weight: 700; color: #0f172a; margin: 0.08in 0 0.03in; line-height: 1.12; }
.takeaway { font-size: 12.5pt; color: #475569; margin: 0; line-height: 1.25; }
.body { flex: 1 1 auto; min-height: 0; overflow: hidden; font-size: 13pt; line-height: 1.35; }
.body ul { margin: 0.03in 0 0.10in; padding-left: 0.24in; }
.body li { margin-bottom: 0.08in; }
.body strong { color: #0f172a; }
.body code { background: #f1f5f9; padding: 1px 4px; border-radius: 3px; font-size: 0.92em;
  font-family: Consolas, 'Courier New', monospace; color: #0f3d6e; }
.foot { flex: 0 0 auto; border-top: 1px solid #e2e8f0; padding-top: 0.07in; margin-top: 0.10in;
  font-size: 9pt; color: #64748b; display: flex; justify-content: space-between; }
.figs { display: grid; gap: 0.10in; height: 100%; min-height: 0; }
.figs.cols-1 { grid-template-columns: 1fr; }
.figs.cols-2 { grid-template-columns: 1fr 1fr; }
.figs.cols-3 { grid-template-columns: repeat(3, 1fr); }
.figs { grid-auto-rows: minmax(0, 1fr); }
figure { margin: 0; min-height: 0; min-width: 0; display: flex; flex-direction: column;
  border: 1px solid #e2e8f0; border-radius: 5px; padding: 0.05in; background: #fcfdff; }
.imgbox { flex: 1 1 auto; min-height: 0; display: flex; align-items: center; justify-content: center; overflow: hidden; }
.imgbox img { max-width: 100%; max-height: 100%; width: auto; height: auto; object-fit: contain; }
figcaption { flex: 0 0 auto; font-size: 8.5pt; color: #64748b; text-align: center;
  padding-top: 0.03in; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.two { display: grid; grid-template-columns: 1fr 1fr; gap: 0.28in; align-items: start; }
.split { display: grid; grid-template-columns: 46% 1fr; gap: 0.26in; height: 100%; min-height: 0; }
.txt { font-size: 12.2pt; line-height: 1.32; }
.figcol { min-height: 0; height: 100%; }
.two-stack { display: grid; grid-template-rows: 1fr 1fr; gap: 0.10in; height: 100%; }
table.data { width: 100%; border-collapse: collapse; font-size: 11pt; margin: 0.06in 0 0.12in; }
table.data th { background: #0f172a; color: #fff; text-align: left; padding: 5px 8px; font-weight: 600; font-size: 10.5pt; }
table.data td { border-bottom: 1px solid #e2e8f0; padding: 4px 8px; vertical-align: top; }
table.data tbody tr:nth-child(even) { background: #f8fafc; }
.callout { margin-top: 0.18in; background: #f1f5f9; border-left: 4px solid var(--accent);
  padding: 0.12in 0.16in; font-size: 11.5pt; color: #334155; border-radius: 0 4px 4px 0; }
.cover { justify-content: center; }
.cover .title { font-size: 38pt; margin-bottom: 0.05in; }
.cover .takeaway { font-size: 17pt; color: var(--accent); font-weight: 600; }
.cover-main { margin-top: 0.45in; }
.cover-metrics { display: flex; gap: 0.22in; }
.cover-metrics > div { flex: 1; background: #f8fafc; border: 1px solid #e2e8f0;
  border-top: 4px solid var(--accent); border-radius: 6px; padding: 0.24in 0.16in; text-align: center; }
.big { display: block; font-size: 30pt; font-weight: 700; color: #0f172a; line-height: 1.05; }
.lbl { display: block; font-size: 11pt; color: #475569; margin-top: 0.06in; }
.cover-note { font-size: 14pt; line-height: 1.6; color: #334155; margin: 0.40in 0 0; text-align: center; }
.cover-meta { font-size: 12pt; color: #64748b; margin-top: 0.30in; text-align: center; }
.cover code { background: #f1f5f9; padding: 2px 6px; border-radius: 3px; }
"""


def render_html() -> str:
    parts = []
    for idx, s in enumerate(slides, 1):
        accent = ACCENTS[s["phase"]]
        badge = PHASE_NAMES[s["phase"]]
        if s["cover"]:
            body_html = f'<div class="body">{s["body"]}</div>'
        elif s["figs"]:
            rows = (len(s["figs"]) + s["cols"] - 1) // s["cols"]
            grid = (f'<div class="body"><div class="figs cols-{s["cols"]}" '
                    f'style="grid-template-rows:repeat({rows},minmax(0,1fr))">'
                    + "".join(img_tag(n) for n in s["figs"]) + '</div></div>')
            body_html = grid if not s["body"] else ""
            if s["body"]:
                # mixed slides are already assembled in `body` via .split / .two
                body_html = f'<div class="body">{s["body"]}</div>'
        else:
            body_html = f'<div class="body">{s["body"]}</div>'
        parts.append(
            f'<section class="slide{" cover" if s["cover"] else ""}" '
            f'style="--accent:{accent}">'
            f'<div class="head"><span class="badge">{badge}</span>'
            f'<h1 class="title">{html.escape(s["title"])}</h1>'
            f'<p class="takeaway">{html.escape(s["takeaway"])}</p></div>'
            f'{body_html}'
            f'<div class="foot"><span>Flight Delay Early Alert · US BTS 2015 · '
            f'risk scores, not probabilities</span><span>{idx} / {len(slides)}</span></div>'
            f'</section>'
        )
    return ('<!doctype html><html lang="en"><head><meta charset="utf-8">'
            '<title>Flight Delay Early Alert - Presentation</title>'
            f'<style>{CSS}</style></head><body>{"".join(parts)}</body></html>')


def main() -> None:
    html_text = render_html()  # registers every figure via img_tag()
    all_figs = {p.name for p in FIG_DIR.glob("*.png")}
    assert len(all_figs) == 35, f"expected 35 figures, found {len(all_figs)}"
    assert len(used_figures) == len(set(used_figures)), "a figure was used twice"
    assert set(used_figures) == all_figs, (
        f"figure mismatch: unused={sorted(all_figs - set(used_figures))}, "
        f"unknown={sorted(set(used_figures) - all_figs)}"
    )
    assert EDGE.is_file(), f"Edge not found at {EDGE}"

    with tempfile.TemporaryDirectory(prefix="flight_pres_") as tmp:
        tmp_path = Path(tmp)
        html_file = tmp_path / "deck.html"
        html_file.write_text(html_text, encoding="utf-8")
        profile = tmp_path / "edge_profile"
        cmd = [
            str(EDGE), "--headless=new", "--disable-gpu", "--no-first-run",
            "--no-pdf-header-footer", f"--user-data-dir={profile}",
            f"--print-to-pdf={OUT_PDF}", html_file.as_uri(),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if not OUT_PDF.is_file():
            raise RuntimeError(f"Edge failed ({result.returncode}): {result.stderr[-1500:]}")

    reader = PdfReader(str(OUT_PDF))
    text = "\n".join(page.extract_text() or "" for page in reader.pages)
    assert len(reader.pages) == len(slides), (
        f"page count {len(reader.pages)} != slide count {len(slides)}"
    )
    for must in ("Flight Delay Early Alert", "0.3459", "0.4025", "0.2297",
                 "0.3929", "5,714,007", "8/8", "day_of_year"):
        assert must in text, f"missing expected text in PDF: {must}"
    print(f"PDF created: {OUT_PDF}")
    print(f"slides/pages: {len(reader.pages)} | figures embedded: {len(used_figures)}/35 "
          f"| size: {OUT_PDF.stat().st_size / 1e6:.2f} MB | selectable text chars: {len(text):,}")


if __name__ == "__main__":
    main()
