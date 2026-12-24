"""Build a short, clean ~15-slide demo PDF for presenting the project in general.

Run from the project root:
    python scripts/build_short_presentation.py

Output: presentations/demo-presentation.pdf
Does not modify presentations/full-presentation.pdf. All numbers come from the docs
and the recorded evidence in reports/.
"""
from __future__ import annotations

import html
import subprocess
import tempfile
from pathlib import Path

import build_presentation as bp
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "presentations" / "demo-presentation.pdf"

SLIDES = [
    dict(phase="0", cover=True, title="Flight Delay Early Alert",
         takeaway="Schedule-only delay risk, explained with SHAP and served as a decision-support app",
         body='<div class="cover-main"><div class="cover-metrics">'
              '<div><span class="big">0.3459</span><span class="lbl">Day-grouped CV F1</span></div>'
              '<div><span class="big">0.4025</span><span class="lbl">Test F1</span></div>'
              '<div><span class="big">0.2297</span><span class="lbl">Unseen period F1</span></div>'
              '</div><p class="cover-note">US BTS 2015 · 5,819,079 scheduled flights · '
              '18.61% arrive 15+ minutes late<br>University Machine Learning Project · '
              'Phase 0 → Phase 8</p>'
              '<p class="cover-meta">Outputs are <strong>risk scores, not probabilities</strong> · '
              'Decision support, not automation</p></div>'),
    dict(phase="0", title="Problem: an early warning, not a post-mortem",
         takeaway="Predict from the published schedule alone whether a flight arrives 15+ minutes late",
         body='<div class="two"><div>'
              + bp.ul([
                  "<strong>Label:</strong> <code>is_delayed = ARRIVAL_DELAY &gt;= 15</code> — the BTS industry definition.",
                  "<strong>Users:</strong> airline operations control and airport ground staff.",
                  "<strong>Action:</strong> hold a connection, pre-position a spare aircraft, warn ground staff.",
              ]) + '</div><div>'
              + bp.ul([
                  "<strong>Why early:</strong> delay cascades through aircraft rotations, crews and connections.",
                  "<strong>Prediction moment:</strong> when the schedule is published, before the day of operation.",
                  "<strong>Not:</strong> a probability, a rebooking engine, or a claim about 2026.",
              ]) + '</div></div>'),
    dict(phase="1", title="Data and the leakage guard",
         takeaway="One year of every US domestic flight — the answer appears three times in the file",
         body='<div class="two"><div>'
              + bp.table(["Property", "Value"], [
                  ["Raw file", "5,819,079 × 31 (592 MB)"],
                  ["Cancelled / diverted", "89,884 / 15,187"],
                  ["Cleaned flights", "5,714,007"],
                  ["Delayed (18.61%)", "1,063,438"],
                  ["Carriers / airports", "14 / 628 & 629"],
                  ["Modelling sample", "100,000 (80k / 20k)"],
              ], ["52%", "48%"]) + '</div><div>'
              + bp.ul([
                  "<strong>20 forbidden columns</strong> in <code>src/config.py</code>, enforced by <code>assert_no_forbidden</code>.",
                  "Actual times, taxi times, delay, cancellation and diversion all happen <em>after</em> the prediction moment.",
                  "The five delay-cause columns <strong>sum exactly to the label</strong> on all 1,063,438 delayed flights.",
                  "<code>TAIL_NUMBER</code> and <code>FLIGHT_NUMBER</code> are identifiers, not schedule predictors.",
              ]) + '</div></div>'),
    dict(phase="2", title="Cleaning: four simple rules",
         takeaway="5,819,079 → 5,714,007 — remove the rows that cannot answer the question",
         body='<div class="split"><div class="txt">'
              + bp.table(["Rule", "Rows"], [
                  ["Drop cancelled", "89,884"],
                  ["Drop diverted", "15,187"],
                  ["Missing block time", "0"],
                  ["Invalid arrival 2400", "1"],
                  ["<strong>Kept</strong>", "<strong>5,714,007</strong>"],
              ], ["76%", "24%"])
              + bp.ul(["Identity: 89,884 + 15,187 = <strong>105,071</strong> = the missing arrival delays.",
                       "Extreme delays kept: the label is a 15-minute threshold, so magnitude is irrelevant.",
                       "No imputation here — learned transforms fit on training rows inside the Pipeline."])
              + '</div><div class="figcol">' + bp.img_tag("02_cleaning_removed.png") + '</div></div>'),
    dict(phase="3", title="EDA: the clock dominates",
         takeaway="Delay accumulates through the operating day as aircraft rotate",
         body='<div class="split"><div class="txt">'
              + bp.ul(["<strong>9.0% at 06:00 → 24.5% at 17:00</strong>; worst hour 19:00 at 26.2%.",
                       "Same pattern on every weekday, so it is not a weekend artefact.",
                       "All rates computed on <strong>all 5,714,007 cleaned rows</strong>."])
              + '</div><div class="figcol">' + bp.img_tag("03_departure_hour_vs_delay.png") + '</div></div>'),
    dict(phase="3", title="EDA: day volatility and causes",
         takeaway="Some days are 6% late, others 44% — that is why we validate by day",
         body='<div class="figs cols-2" style="grid-template-rows:1fr;height:calc(100% - 0.55in)">'
              + bp.img_tag("03_daily_delay_rate.png")
              + bp.img_tag("03_delay_cause_breakdown.png") + '</div>'
              '<div class="callout" style="margin-top:0.10in;padding:0.08in 0.12in;font-size:10.5pt">'
              'Daily range <strong>6.4% → 43.7%</strong> · Late aircraft + airline = <strong>73.8%</strong> of delay minutes, weather only <strong>5.1%</strong>.</div>'),
    dict(phase="4", title="Features: measured, not argued",
         takeaway="13 schedule features → 289 encoded columns; 90 ablation fits on training rows only",
         body='<div class="split"><div class="txt">'
              + bp.table(["Group", "Features"], [
                  ["Calendar", "MONTH, DAY, DAY_OF_WEEK, day_of_year, weekend"],
                  ["Times", "scheduled dep/arr, dep_minute, dep_hour, arrival_minute"],
                  ["Route", "AIRLINE, origin, destination"],
                  ["Geometry", "DISTANCE, SCHEDULED_TIME"],
              ], ["24%", "76%"])
              + bp.ul(["<strong>V3_minutes_swap</strong> won: dropping raw HHMM columns was worth +1.3 F1.",
                       "Median imputation + <code>OneHotEncoder(min_frequency=0.001)</code> inside a Pipeline."])
              + '</div><div class="figcol">' + bp.img_tag("04_feature_variants_cv.png") + '</div></div>'),
    dict(phase="5", title="Models: 200 search fits, 4 families",
         takeaway="XGBoost leads after tuning; ranking by threshold-free PR-AUC",
         body='<div class="split"><div class="txt">'
              + bp.table(["Model", "Stratified F1"], [
                  ["Dummy baseline", "0.1873"],
                  ["Logistic Regression", "0.2980"],
                  ["Random Forest", "0.3478"],
                  ["<strong>XGBoost (600 trees)</strong>", "<strong>0.3704</strong>"],
              ], ["66%", "34%"])
              + bp.ul(["Tuned XGBoost: depth 7, lr 0.05, <code>scale_pos_weight=3</code>.",
                       "~25,500 leaves vs ~1.6 M for the forest — small enough to ship and explain."])
              + '</div><div class="figcol">' + bp.img_tag("05_default_vs_tuned.png") + '</div></div>'),
    dict(phase="5", title="Honest cross-validation",
         takeaway="Holding out whole days costs ~2 points — that gap measures same-day memorisation",
         body='<div class="split"><div class="txt">'
              + bp.table(["Model", "Stratified", "Day-grouped"], [
                  ["Dummy", "0.1873", "0.1870"],
                  ["Logistic Regression", "0.2980", "0.2935"],
                  ["Random Forest", "0.3478", "0.3272"],
                  ["<strong>XGBoost</strong>", "<strong>0.3704</strong>", "<strong>0.3459</strong>"],
              ], ["46%", "27%", "27%"])
              + bp.ul(["Zero shared days between train and validation in all five folds.",
                       "XGBoost still wins — and 0.3704 is never quoted alone."])
              + '</div><div class="figcol">' + bp.img_tag("05_cv_scheme_comparison.png") + '</div></div>'),
    dict(phase="6", title="Threshold fixed before test scoring",
         takeaway="0.3929 came from day-grouped training scores; the test set was scored once",
         body='<div class="split"><div class="txt">'
              + bp.ul(["<strong>Test F1 0.4025</strong> · precision 0.2968 · recall 0.6252.",
                       "Confusion matrix <code>[10765, 5513, 1395, 2327]</code>.",
                       "39.2% of flights flagged to catch 62.5% of delays.",
                       "The cut is a business dial: fewer alerts → raise it; more recall → lower it."])
              + '</div><div class="figcol">' + bp.img_tag("06_threshold_tradeoff.png") + '</div></div>'),
    dict(phase="6", title="Four honest estimates",
         takeaway="100% of test rows share their day with training; Nov-Dec is genuinely unseen",
         body='<div class="split"><div class="txt">'
              + bp.table(["Estimate", "F1"], [
                  ["Day-grouped CV", "0.3459"],
                  ["Random-split test", "0.4025"],
                  ["<strong>Unseen Nov-Dec</strong>", "<strong>0.2297</strong>"],
                  ["Nov-Dec, retuned cut", "0.3299"],
              ], ["70%", "30%"])
              + bp.ul(["Test ROC-AUC <strong>0.6975</strong>, PR-AUC <strong>0.3554</strong>, Brier <strong>0.1729</strong>.",
                       "Never quote 0.40 alone."])
              + '</div><div class="figcol">' + bp.img_tag("06_estimate_comparison.png") + '</div></div>'),
    dict(phase="6", title="Risk score, and the known blind spot",
         takeaway="Scores over-predict by 5–25 points; early morning is structurally hard",
         body='<div class="figs cols-2" style="grid-template-rows:1fr;height:calc(100% - 0.55in)">'
              + bp.img_tag("06_calibration_curve.png")
              + bp.img_tag("06_error_by_hour_band.png") + '</div>'
              '<div class="callout" style="margin-top:0.10in;padding:0.08in 0.12in;font-size:10.5pt">'
              'Every calibration bin over-predicts → call it a <strong>risk score</strong>. '
              'Recall rises from <strong>0.25</strong> in early morning to <strong>0.81</strong> in the evening.</div>'),
    dict(phase="7", title="SHAP: the model agrees with the EDA",
         takeaway="Calendar and departure minute lead, then airline and airports",
         body='<div class="figs cols-2" style="grid-template-rows:1fr;height:calc(100% - 0.55in)">'
              + bp.img_tag("07_global_bar.png")
              + bp.img_tag("07_global_beeswarm.png") + '</div>'
              '<div class="callout" style="margin-top:0.10in;padding:0.08in 0.12in;font-size:10.5pt">'
              'TreeSHAP reconstruction error <strong>3.31e-06</strong> · ranking stable on early-morning flights '
              '(Spearman <strong>0.978</strong>) · <strong>association, not causation</strong>.</div>'),
    dict(phase="7", title="One flight, explained",
         takeaway="Plain-language factors that raise and lower the risk score",
         body='<div class="split"><div class="txt">'
              + bp.ul(["<strong>Case 1 — 0.9155, correctly flagged:</strong> 17:40 departure from Denver in early January.",
                       "Date, airport and late hour push the risk up; distance pulls it down.",
                       "The app shows grouped factors — calendar / season, departure time, arrival time — plus a technical expander.",
                       "Three deterministic local cases; one is deliberately a failure."])
              + '</div><div class="figcol">' + bp.img_tag("07_local_1.png") + '</div></div>'),
    dict(phase="8", title="The app and the honest takeaway",
         takeaway="2.25 MB artifact, 8/8 checks, no dataset at runtime — staff make the call",
         body='<div class="two"><div>'
              + bp.ul([
                  "<strong>Schedule form → risk score + flag + grouped SHAP factors.</strong>",
                  "Loads only <code>models/flight_delay_pipeline.joblib</code> + <code>metadata.json</code>.",
                  "Five warnings: late evening, early morning, time mismatch, year outside 2015, unknown category.",
                  "<strong>8/8 AppTest checks passed</strong>; reloaded artifact reproduces the test confusion matrix exactly.",
              ]) + '</div><div>'
              + bp.ul([
                  "<strong>Run:</strong> <code>python -m streamlit run app/streamlit_app.py</code> → <code>http://localhost:8501</code>",
                  "<strong>Limitations:</strong> 2015 only; no weather, no aircraft-rotation history; no probability calibrator.",
                  "<strong>Decision support only:</strong> the app never rebooks, cancels or penalises a flight.",
                  "<strong>Repo:</strong> github.com/ZiadAmin-Dev/flight-delay-early-alert",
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
            f'<div class="foot"><span>Flight Delay Early Alert · Short demo presentation · '
            f'risk scores, not probabilities</span><span>{idx} / {len(SLIDES)}</span></div>'
            f'</section>'
        )
    return ('<!doctype html><html lang="en"><head><meta charset="utf-8">'
            '<title>Flight Delay Early Alert - Short Demo</title>'
            f'<style>{bp.CSS}</style></head><body>{"".join(parts)}</body></html>')


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    html_text = render()
    assert (OUT.parent / "full-presentation.pdf").is_file(), "full-presentation.pdf missing"
    with tempfile.TemporaryDirectory(prefix="short_pres_") as tmp:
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
    for must in ("Flight Delay Early Alert", "0.3459", "0.4025", "0.2297",
                 "0.3929", "8/8", "risk scores"):
        assert must in text, f"missing expected text: {must}"
    print(f"Created {OUT.relative_to(ROOT)}: {len(reader.pages)} slides, {imgs} figures, "
          f"{OUT.stat().st_size / 1e6:.2f} MB (full-presentation.pdf untouched)")


if __name__ == "__main__":
    main()
