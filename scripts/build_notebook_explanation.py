"""Explain notebooks/00_complete_project.ipynb in a professor-ready study PDF.

Run from the project root:
    python scripts/build_notebook_explanation.py

Reads the notebook's 12 embedded figures directly from its outputs and builds a
21-slide walkthrough using only the numbers computed in that notebook.
Output: presentations/notebook_explanation.pdf
"""
from __future__ import annotations

import base64
import html
import subprocess
import tempfile
from pathlib import Path

import nbformat
from pypdf import PdfReader

import build_presentation as bp

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "00_complete_project.ipynb"
OUT = ROOT / "presentations" / "notebook_explanation.pdf"

# Extract the notebook's own PNG outputs in cell order (12 figures).
_nb = nbformat.read(NOTEBOOK, as_version=4)
FIG_BYTES: dict[int, str] = {}
_idx = 0
for _cidx, _cell in enumerate(_nb.cells):
    for _o in _cell.get("outputs", []):
        if "image/png" in _o.get("data", {}):
            raw = _o["data"]["image/png"]
            FIG_BYTES[_idx] = raw if isinstance(raw, str) else base64.b64encode(raw).decode("ascii")
            _idx += 1
assert len(FIG_BYTES) == 12, f"expected 12 figures in notebook, got {len(FIG_BYTES)}"

FIGURES = [
    "Class balance, all 5.71 M cleaned flights (notebook cell 12)",
    "Arrival delay distribution, 15-minute target cut (cell 13)",
    "Delay rate by departure hour, all cleaned flights (cell 15)",
    "Delay rate by hour and weekday heatmap (cell 16)",
    "Daily delay rate in 2015 (cell 17)",
    "Delay rate by airline and top-10 origin airports (cell 19)",
    "Four models, same features and folds (30k subsample, cell 27)",
    "Confusion matrix, ROC and PR curves, test set (cell 33)",
    "Precision, recall and F1 against the score cut (cell 35)",
    "Reliability diagram, test set (cell 36)",
    "Recall and false alarms by departure-hour band (cell 38)",
    "Global SHAP importance and direction (cell 44)",
]


def fig(i: int) -> str:
    return (f'<figure><div class="imgbox"><img src="data:image/png;base64,{FIG_BYTES[i]}" '
            f'alt="{html.escape(FIGURES[i])}"></div>'
            f'<figcaption>{html.escape(FIGURES[i])}</figcaption></figure>')


def two_figs(a: int, b: int) -> str:
    return (f'<div class="figs cols-2" style="grid-template-rows:1fr;height:calc(100% - 0.55in)">'
            + fig(a) + fig(b) + '</div>')


SLIDES = [
    dict(phase="0", cover=True, title="Flight Delay Early Alert — Notebook Explained",
         takeaway="A study guide to notebooks/00_complete_project.ipynb, section by section",
         body='<div class="cover-main"><div class="cover-metrics">'
              '<div><span class="big">53</span><span class="lbl">Notebook cells</span></div>'
              '<div><span class="big">12</span><span class="lbl">Notebook figures</span></div>'
              '<div><span class="big">0.4025</span><span class="lbl">Test F1 (frozen cut)</span></div>'
              '<div><span class="big">0.2297</span><span class="lbl">Unseen Nov-Dec F1</span></div>'
              '</div><p class="cover-note">One self-contained notebook: raw 592 MB file in chunks → '
              'cleaning → EDA → 13 features → XGBoost → frozen threshold → SHAP.<br>'
              '<strong>Every number below is computed in that notebook</strong> and checked against '
              'the project report.</p>'
              '<p class="cover-meta">Outputs are <strong>risk scores, not probabilities</strong> · '
              'Decision support, not automation</p></div>'),
    dict(phase="0", title="How the notebook is organised",
         takeaway="Read it top to bottom — each section builds directly on the previous one",
         body=bp.table(["Section", "Cells", "What it does", "Key output"], [
             ["Setup", "0–2", "Imports, seed 42, locate raw flights.csv (592 MB)", "Paths and constants"],
             ["1. Problem", "3–5", "Question, prediction moment, forbidden columns", "Label + 20-column guard"],
             ["2. Raw pass", "6–13", "12 chunks of 500k rows, cleaning, reservoir sample", "5,714,007 kept; 100k sample"],
             ["3. EDA", "14–20", "Hour, weekday, date, airline, airport rates", "Clock accumulation + 4 Jan correction"],
             ["4. Features", "21–24", "5 engineered features, 9 variants, pipeline", "V3: 13 features → 289 encoded"],
             ["5. Modelling", "25–28", "4 learners, same folds, top-k rule, locked XGBoost", "600 rounds, scale_pos_weight=3"],
             ["6. Evaluation", "29–41", "Day-grouped OOF cut, one test scoring, errors, period", "0.3929; F1 0.4025; Nov-Dec 0.2297"],
             ["7. SHAP", "42–47", "TreeSHAP via pred_contribs, one local flight", "Reconstruction 2.96e-06"],
             ["8. Summary", "48–52", "Printed summary, assertion check, limitations, app", "All 7 headline numbers OK"],
         ], ["16%", "10%", "44%", "30%"])),
    dict(phase="1", title="1. Problem definition and data understanding",
         takeaway="Predict arrival 15+ minutes late from the published schedule, before the day of operation",
         body='<div class="two"><div>'
              + bp.ul([
                  "<strong>Question:</strong> airline, route, date, scheduled departure/arrival, planned block time, distance → will it arrive 15+ minutes late?",
                  "<strong>Label:</strong> <code>is_delayed = ARRIVAL_DELAY &gt;= 15</code> (BTS industry definition).",
                  "<strong>Why useful:</strong> delay is not random — it accumulates by hour and differs by carrier, airport and month; a day-ahead warning leaves time to act.",
                  "<strong>Clock detail:</strong> <code>SCHEDULED_DEPARTURE</code> is local to origin, <code>SCHEDULED_ARRIVAL</code> local to destination; they differ by time-zone offset.",
              ]) + '</div><div>'
              + bp.table(["Forbidden group", "Columns"], [
                  ["Observed after departure", "DEPARTURE_TIME, DEPARTURE_DELAY, TAXI_OUT, WHEELS_OFF, ELAPSED_TIME, AIR_TIME, WHEELS_ON, TAXI_IN, ARRIVAL_TIME"],
                  ["Source of the target", "ARRIVAL_DELAY"],
                  ["Outcome", "CANCELLED, DIVERTED, CANCELLATION_REASON"],
                  ["Delay causes", "the five *_DELAY columns — they sum exactly to the label"],
                  ["Identifiers", "TAIL_NUMBER, FLIGHT_NUMBER"],
              ], ["30%", "70%"]) + '</div></div>'),
    dict(phase="2", title="2. Reading the 592 MB raw file in chunks",
         takeaway="12 chunks of 500,000 rows accumulate full-file evidence and a stratified reservoir sample",
         body='<div class="two"><div>' + bp.ul([
             "<strong>Compact dtypes</strong> (<code>RAW_DTYPES</code>) keep memory low: int8/int16/int32 and float32.",
             "<strong>Per chunk:</strong> counts, missing values, cancelled/diverted, numeric stats, delay histogram, and rates by hour, weekday, month, date, airline and origin.",
             "<strong>Reservoir sample (seed 42):</strong> random key per row; keep the 18,610 smallest delayed and 81,390 smallest on-time keys — order-independent.",
             "<strong>80/20 split by row index</strong> (80,000 train / 20,000 test), stratified at 18.61%, saved to <code>split_indices.csv</code>.",
         ]) + '</div><div>'
              + bp.table(["Full-file result", "Value"], [
                  ["Raw rows × columns", "5,819,079 × 31"],
                  ["Removed: cancelled / diverted", "89,884 / 15,187"],
                  ["Removed: missing block / 2400", "6 (all cancelled) / 1"],
                  ["<strong>Kept rows</strong>", "<strong>5,714,007</strong>"],
                  ["Delayed / on time", "1,063,438 / 4,650,569"],
                  ["Delay rate", "18.61%"],
                  ["Sample", "100,000 (80,000 / 20,000)"],
              ], ["66%", "34%"]) + '</div></div>'),
    dict(phase="2", title="2.1 Cleaning: the structural missingness identity",
         takeaway="89,884 + 15,187 = 105,071 = the missing arrival delays — not random missing data",
         body='<div class="split"><div class="txt">'
              + bp.table(["Rule", "Rows", "Why"], [
                  ["Cancelled", "89,884", "never arrived"],
                  ["Diverted", "15,187", "landed elsewhere"],
                  ["No block time", "6", "all cancelled"],
                  ["Arrival 2400", "1", "invalid clock"],
              ], ["34%", "16%", "50%"])
              + bp.ul(["<strong>0 duplicate rows</strong> on the identity key (airline + flight number + date + route).",
                       "Nothing imputed at dataset level — any imputation is learned inside the pipeline on training rows only."])
              + '</div><div class="figcol">' + fig(0) + '</div></div>'),
    dict(phase="2", title="2.2 The delay distribution",
         takeaway="A sharp peak near zero with a long right tail — mean 4.41 min, sd 39.27 min",
         body='<div class="split"><div class="txt">'
              + bp.ul(["The <strong>15-minute rule</strong> (dashed line) is the label, not a cleaned value.",
                       "Extreme delays kept: <strong>6,089</strong> over 6 h, <strong>868</strong> over 12 h, <strong>32</strong> over 24 h.",
                       "A threshold label makes magnitude irrelevant: 2 h late and 8 h late are the same answer.",
                       "61.39% of flights are on time or early; accuracy alone would be a trap."])
              + '</div><div class="figcol">' + fig(1) + '</div></div>'),
    dict(phase="3", title="3. EDA: delay accumulates through the day",
         takeaway="05–06 departures are 8.1% late; 20–22 departures are 24.5% late",
         body=two_figs(2, 3)
              + '<div class="callout" style="margin-top:0.10in;padding:0.08in 0.12in;font-size:10.5pt">'
              'A morning flight starts from an idle airport with a rested crew; an evening flight inherits the day\'s delay. '
              'The hour pattern repeats across every weekday — <strong>hour matters far more than weekday</strong>.</div>'),
    dict(phase="3", title="3. EDA: daily volatility and a data-driven correction",
         takeaway="Some days are much worse than others — and reading the dates straight from the data caught an error",
         body='<div class="split"><div class="txt">'
              + bp.ul(["Daily rate swings sharply across 2015; winter disruption creates severe outlier days.",
                       "<strong>Correction in cell 18:</strong> an earlier version of the docs named 30 December as the worst day at 43.7%. The data says the worst day is <strong>4 January</strong>, with 30 December third worst. The notebook is the source of truth.",
                       "<strong>Consequence:</strong> flights on the same day share weather, congestion and crew rotations — so validation must hold out whole days."])
              + '</div><div class="figcol">' + fig(4) + '</div></div>'),
    dict(phase="3", title="3. EDA: carriers and airports",
         takeaway="Airline spread 11.3% → 29.7%; origin spread (5,000+ flights) 8.2% → 24.7%",
         body='<div class="split"><div class="txt">'
              + bp.ul(["Airlines and busy origin airports differ substantially in delay rate.",
                       "This is <strong>association, not causation</strong>: carrier and airport are proxies for route mix, regional weather and hub congestion.",
                       "Every rate in this section uses all 5,714,007 cleaned rows, not the modelling sample.",
                       "Together with the hour and season effects, these findings justify the engineered time features and day-grouped validation."])
              + '</div><div class="figcol">' + fig(5) + '</div></div>'),
    dict(phase="4", title="4. Feature engineering and the leakage guard",
         takeaway="Three-layer guard: one forbidden list, assert_no_forbidden before every fit, reused everywhere",
         body=bp.table(["Engineered feature", "Built from", "Why"], [
             ["dep_minute", "SCHEDULED_DEPARTURE", "minutes since midnight (1735 → 1055), continuous time"],
             ["arrival_minute", "SCHEDULED_ARRIVAL", "same idea for scheduled arrival"],
             ["dep_hour", "dep_minute", "departure hour 0–23"],
             ["is_weekend_flight", "DAY_OF_WEEK", "Saturday/Sunday operating pattern"],
             ["day_of_year", "MONTH + DAY", "smooth seasonality (1–365) instead of coarse month"],
         ], ["27%", "27%", "46%"])
              + '<div class="callout"><strong>9 feature sets × 2 learners × 5 folds = 90 fits</strong> '
              '(recorded in <code>reports/04_feature_ablation.csv</code>). Approved set '
              '<strong>V3_minutes_swap</strong>: 10 numeric + 3 categorical = <strong>13 features</strong>; '
              'drops raw HHMM clock columns because the minute versions carry exactly the same information; '
              'keeps <code>DAY</code> and <code>day_of_year</code> because dropping them cost score.</div>'),
    dict(phase="4", title="4. Preprocessing pipeline",
         takeaway="All transforms are fitted on training rows only, inside one scikit-learn Pipeline",
         body='<div class="two"><div>' + bp.ul([
             "<strong>Numeric branch:</strong> median imputation (fallback — the schedule columns are complete), optional <code>StandardScaler</code> for the linear model.",
             "<strong>Categorical branch:</strong> most-frequent imputation + <code>OneHotEncoder(handle_unknown='ignore', min_frequency=0.001)</code>.",
             "<code>remainder='drop'</code> and <code>verbose_feature_names_out=False</code>.",
             "Result: <strong>289 encoded columns</strong> from 13 original features.",
         ]) + '</div><div>' + bp.table(["Layer of protection", "What it prevents"], [
             ["FORBIDDEN_COLUMNS (20)", "no post-departure or outcome column ever enters X"],
             ["assert_no_forbidden", "raises an exception instead of a warning"],
             ["Pipeline fit on train only", "no imputer, encoder or scaler statistic leaks from test"],
             ["Saved split by row index", "same 80,000 / 20,000 rows on every rerun"],
         ], ["42%", "58%"]) + '</div></div>'),
    dict(phase="5", title="5. Four learners on the same features and folds",
         takeaway="Dummy floor → linear reference → bagged trees → boosted trees; XGBoost leads",
         body='<div class="split"><div class="txt">'
              + bp.table(["Model", "F1 top-k", "ROC-AUC", "PR-AUC"], [
                  ["Dummy", "0.3196", "0.5000", "0.1902"],
                  ["LogisticRegression", "0.2998", "0.6319", "0.2734"],
                  ["RandomForest", "0.3303", "0.6533", "0.3021"],
                  ["<strong>XGBoost</strong>", "<strong>0.3361</strong>", "<strong>0.6632</strong>", "<strong>0.3170</strong>"],
              ], ["40%", "20%", "20%", "20%"])
              + bp.ul(["<strong>30,000 training rows × 3 folds</strong> so the notebook runs quickly; full ablation and tuning were 5-fold jobs in <code>scripts/</code>.",
                       "<strong>Top-k rule:</strong> flag the highest-scoring 18.6% of held-out rows — a 0.5 cut flags almost nothing at this prevalence."])
              + '</div><div class="figcol">' + fig(6) + '</div></div>'),
    dict(phase="5", title="5. The locked XGBoost configuration",
         takeaway="Chosen by randomised search on training rows only, ranked by PR-AUC",
         body=bp.table(["Parameter", "Value", "Role"], [
             ["n_estimators / learning_rate", "600 / 0.05", "shallow, slow boosting"],
             ["max_depth", "7", "captures interactions without deep overfitting"],
             ["min_child_weight / reg_lambda", "10 / 5", "regularisation"],
             ["subsample / colsample_bytree", "0.8 / 1.0", "row subsampling"],
             ["<strong>scale_pos_weight</strong>", "<strong>3</strong>", "trades precision for recall — catches more delays, more false alarms"],
         ], ["36%", "20%", "44%"])
              + '<div class="callout"><strong>Key side effect:</strong> <code>scale_pos_weight=3</code> shifts the margin '
              'upward, so the output is <strong>not a calibrated probability</strong>. It is a '
              '<strong>risk score</strong>, used with a threshold.</div>'),
    dict(phase="6", title="6. Threshold from day-grouped out-of-fold scores",
         takeaway="GroupKFold by calendar day (365 days) → 0.392906, fixed before the test set was touched",
         body='<div class="two"><div>' + bp.ul([
             "<strong>Why day-grouped:</strong> flights on the same day share weather, congestion and crew rotations; holding out whole days measures performance on unseen operating days.",
             "5 folds: ~64,000 train / ~16,000 validation each; 62 s total in the notebook.",
             "Threshold <strong>0.392906</strong> maximises F1 on 80,000 out-of-fold training scores.",
             "OOF F1 <strong>0.3847</strong> · precision 0.2856 · recall 0.5891 · ROC-AUC 0.6751 · PR-AUC 0.3222.",
         ]) + '</div><div>' + bp.table(["Rule", "How it is enforced here"], [
             ["Test set scored once", "fit locked model on 80,000 rows, score 20,000 test rows exactly once"],
             ["No test-based tuning", "the cut came from OOF training scores only"],
             ["Frozen cut", "0.392906 rounded to 0.3929 everywhere in docs and app"],
         ], ["34%", "66%"]) + '</div></div>'),
    dict(phase="6", title="6. The one test scoring",
         takeaway="F1 0.4025 · precision 0.2968 · recall 0.6252 · ROC-AUC 0.6975 · PR-AUC 0.3554 · Brier 0.1729",
         body='<div class="split"><div class="txt">'
              + bp.table(["", "Predicted on time", "Predicted late"], [
                  ["<strong>Actually on time</strong>", "TN 10,765", "FP 5,513"],
                  ["<strong>Actually late</strong>", "FN 1,395", "TP 2,327"],
              ], ["38%", "31%", "31%"])
              + bp.ul(["Flags <strong>39.2%</strong> of test flights and catches <strong>62.5%</strong> of delays.",
                       "<strong>Operations cost:</strong> a false alarm prepares a gate unnecessarily; a missed delay leaves a passenger unwarned.",
                       "Repeated verbatim in <code>models/metadata.json</code> and by the Streamlit artifact."])
              + '</div><div class="figcol">' + fig(7) + '</div></div>'),
    dict(phase="6", title="6. The threshold is a business dial",
         takeaway="Fewer alerts → raise the cut; more recall → lower it",
         body='<div class="split"><div class="txt">'
              + bp.ul(["Precision falls and recall rises as the cut is lowered; F1 peaks near the frozen 0.3929.",
                       "The operating point is a <strong>management decision</strong>, not a hidden model parameter.",
                       "The full trade-off table is in <code>reports/06_threshold_tradeoff.csv</code>."])
              + '</div><div class="figcol">' + fig(8) + '</div></div>'),
    dict(phase="6", title="6. Calibration and the blind spot",
         takeaway="Scores over-predict delay; early-morning flights are the weakest segment",
         body=two_figs(9, 10)
              + '<div class="callout" style="margin-top:0.10in;padding:0.08in 0.12in;font-size:10.5pt">'
              'Every reliability point sits <strong>below the dashed line</strong> (model score &gt; observed rate) → '
              'call it a <strong>risk score</strong>. Morning flights are rarely late, and when they are the cause '
              '(mechanical, crew, local weather) is not in the schedule; by afternoon/evening most delays are caught.</div>'),
    dict(phase="6", title="6. Unseen period: the honest range",
         takeaway="Train Jan–Oct, score Nov–Dec — two numbers, both belong in the report",
         body=bp.table(["Nov-Dec scenario (16,281 flights, 17.95% delayed)", "F1", "Precision", "Recall", "ROC-AUC"], [
             ["Frozen threshold 0.3929", "0.2297", "0.2529", "0.2104", "0.5936"],
             ["Cut re-tuned on the period (0.2201)", "0.3299", "0.2113", "0.7513", "0.5936"],
         ], ["52%", "12%", "12%", "12%", "12%"])
              + '<div class="two" style="margin-top:0.22in"><div>' + bp.ul([
                  "<strong>Part of the drop is threshold drift:</strong> Nov-Dec is quieter (17.95% vs 18.61% delayed), so the same cut flags only 14.94% of flights.",
                  "<strong>Part is a real loss of signal:</strong> ROC-AUC falls from 0.6975 to 0.5936 on a period the model never saw.",
              ]) + '</div><div>' + bp.ul([
                  "<strong>What we claim:</strong> useful ranking (ROC-AUC 0.70 on unseen flights of the same year, 0.59 on an unseen period), clearly ahead of the floor and linear baseline.",
                  "<strong>What we do not claim:</strong> that 0.40 F1 is what an airline will see next month — the honest range is <strong>0.23 to 0.40</strong>.",
              ]) + '</div></div>'),
    dict(phase="7", title="7. Global SHAP: what the model actually relies on",
         takeaway="TreeSHAP via XGBoost pred_contribs, 2,000 test rows, 289 encoded → 13 original features",
         body='<div class="split"><div class="txt">'
              + bp.ul(["<strong>Base value:</strong> −0.3504 (log-odds margin).",
                       "<strong>Reconstruction check:</strong> max |base + sum(SHAP) − margin| = <strong>2.96e-06</strong> — exact.",
                       "Left panel: mean |SHAP| ranking. Right panel: direction (red = high feature value pushing risk up/down).",
                       "Expected order confirmed: <strong>time of day</strong> first, then <strong>airline / airport</strong>, then block time and distance.",
                       "SHAP values are log-odds for a <strong>risk score</strong>, not probability percentage points."])
              + '</div><div class="figcol">' + fig(11) + '</div></div>'),
    dict(phase="7", title="7. One flight, explained to a member of staff",
         takeaway="The same six drivers the Streamlit app shows — signed, readable, reviewable",
         body=bp.table(["Highest-risk test flight", "Value"], [
             ["Route / carrier", "DL · MSP → MSN"],
             ["Date / departure", "7 July 2015 (Tue) · 19:56 (dep_minute 1196)"],
             ["Scheduled arrival / block / distance", "20:53 · 57 min · 228 miles"],
             ["<strong>Risk score vs threshold</strong>", "<strong>0.5812 &gt; 0.3929 → flag as likely late</strong>"],
         ], ["45%", "55%"])
              + '<div class="callout"><strong>Why the table matters:</strong> the app shows the flight, the score, '
              'the decision and the three to six largest signed drivers. Positive values raise the risk score, '
              'negative values lower it — making the decision reviewable instead of an unexplained number. '
              '<code>models/flight_delay_pipeline.joblib</code> + <code>metadata.json</code> are loaded by '
              '<code>app/streamlit_app.py</code>; the app never touches the dataset.</div>'),
    dict(phase="8", title="8. Summary, number check and limitations",
         takeaway="The notebook prints its own summary table and asserts every headline number against the report",
         body='<div class="two"><div>'
              + bp.table(["Printed from notebook variables", "Value"], [
                  ["Raw / cleaned flights", "5,819,079 / 5,714,007"],
                  ["Delay rate / sample", "18.61% / 100,000 (80k / 20k)"],
                  ["Features / encoded", "13 / 289"],
                  ["Frozen threshold", "0.3929"],
                  ["Test F1 / ROC-AUC / PR-AUC", "0.4025 / 0.6975 / 0.3554"],
                  ["Missed / false alarms", "1,395 / 5,513"],
                  ["Nov-Dec F1 (frozen)", "0.2297"],
              ], ["62%", "38%"]) + '</div><div>'
              + bp.ul([
                  "<strong>Assertion check (cell 50):</strong> all 7 headline numbers match the project report — a difference raises <code>AssertionError</code>.",
                  "<strong>Limitations:</strong> 2015 US domestic only; no weather, aircraft rotation or booking data; scores are risk scores, not probabilities.",
                  "<strong>Scope:</strong> all descriptive numbers are full-file; model performance is measured on the stratified 100,000-flight sample (<code>RANDOM_STATE = 42</code>).",
                  "<strong>Decision support only:</strong> the final call stays with the operations staff member.",
              ]) + '</div></div>'),
]


def render() -> str:
    parts = []
    for idx, s in enumerate(SLIDES, 1):
        accent = bp.ACCENTS[s["phase"]]
        badge = bp.PHASE_NAMES[s["phase"]]
        parts.append(
            f'<section class="slide{" cover" if s.get("cover") else ""}" '
            f'style="--accent:{accent}">'
            f'<div class="head"><span class="badge">{badge}</span>'
            f'<h1 class="title">{html.escape(s["title"])}</h1>'
            f'<p class="takeaway">{html.escape(s["takeaway"])}</p></div>'
            f'<div class="body">{s["body"]}</div>'
            f'<div class="foot"><span>Study guide to notebooks/00_complete_project.ipynb · '
            f'risk scores, not probabilities</span><span>{idx} / {len(SLIDES)}</span></div>'
            f'</section>'
        )
    return ('<!doctype html><html lang="en"><head><meta charset="utf-8">'
            '<title>Complete Project Notebook - Explained</title>'
            f'<style>{bp.CSS}</style></head><body>{"".join(parts)}</body></html>')


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    html_text = render()
    with tempfile.TemporaryDirectory(prefix="nb_explain_") as tmp:
        f = Path(tmp) / "deck.html"
        f.write_text(html_text, encoding="utf-8")
        cmd = [str(bp.EDGE), "--headless=new", "--disable-gpu", "--no-first-run",
               "--no-pdf-header-footer", f"--user-data-dir={Path(tmp) / 'profile'}",
               f"--print-to-pdf={OUT}", f.as_uri()]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if not OUT.is_file():
            raise RuntimeError(f"Edge failed ({result.returncode}): {result.stderr[-1000:]}")
    reader = PdfReader(str(OUT))
    imgs = sum(len(p.images) for p in reader.pages)
    text = "\n".join(p.extract_text() or "" for p in reader.pages)
    assert len(reader.pages) == len(SLIDES)
    assert imgs == 12, f"expected 12 notebook figures, got {imgs}"
    for must in ("0.3929", "0.4025", "0.2297", "43.7%", "2.96e-06", "MSP", "assert_no_forbidden"):
        assert must in text, f"missing expected text: {must}"
    print(f"Created {OUT.relative_to(ROOT)}: {len(reader.pages)} slides, {imgs} notebook figures, "
          f"{OUT.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
