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
