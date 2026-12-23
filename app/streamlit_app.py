"""Streamlit decision-support prototype for flight delay risk.

The app loads only the saved pipeline and metadata; it never reads the dataset. Operations staff
enter the published schedule; engineered features are derived with the same
`add_engineered_features` code used in training (src/features.py).
"""
from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import MODELS_DIR
from src.explain import explain_rows, group_shap_values, phrase_for_group
from src.features import add_engineered_features, schedule_parts

st.set_page_config(page_title="Flight delay risk - decision support", layout="wide")


@st.cache_resource
def load_artifacts():
    pipeline = joblib.load(MODELS_DIR / "flight_delay_pipeline.joblib")
    metadata = json.loads((MODELS_DIR / "metadata.json").read_text(encoding="utf-8"))
    return pipeline, metadata


pipeline, meta = load_artifacts()
FEATURES = meta["features"]["numeric"] + meta["features"]["categorical"]
THRESHOLD = float(meta["threshold"])
MEDIANS = {key: value["median"] for key, value in meta["numeric_ranges"].items()}

st.title("Flight delay risk - decision-support prototype")
st.info(
    "This is a decision-support prototype only. It does not rebook, cancel or penalise any flight "
    "automatically - operations staff make the final decision. No passenger data is entered or stored."
)

with st.sidebar:
    st.header("About the model")
    st.write("**Four performance numbers (F1 for the delayed class):**")
    st.write("1. Day-grouped CV: **%.4f**" % meta["metrics"]["day_grouped_cv_f1"])
    st.write("2. Random-split test: **%.4f** - optimistic, same days in train and test"
             % meta["metrics"]["random_split_test_f1"])
    st.write("3. Unseen period (Nov-Dec 2015): **%.4f**" % meta["metrics"]["unseen_period_f1"])
    st.write("4. Unseen period, threshold re-tuned: **%.4f**" % meta["metrics"]["unseen_period_f1_retuned"])
    st.write(meta["metrics"]["realistic_statement"])
    st.caption("Outputs are risk scores, not probabilities.")
    st.caption("Trained on 2015 US domestic flights only.")

errors: list[str] = []
warnings: list[str] = []

st.header("Published schedule")
defaults = meta["default_flight"]


def hhmm(value: dt.time) -> int:
    return value.hour * 100 + value.minute


def minutes(value: dt.time) -> int:
    return value.hour * 60 + value.minute


def median_of(column: str) -> int:
    return int(round(meta["numeric_ranges"][column]["median"]))


flight_date = st.date_input("Flight date", dt.date.fromisoformat(defaults["date"]), key="flight_date")
# A shareable demo link can preview a future-year flight, e.g. ?year=2026.
year_override = st.query_params.get("year")
if year_override and str(year_override).isdigit():
    try:
        flight_date = flight_date.replace(year=int(year_override))
    except ValueError:
        pass

departure = st.time_input("Scheduled departure (local at origin)",
                          dt.time(defaults["scheduled_departure"] // 100,
                                  defaults["scheduled_departure"] % 100), key="departure")
arrival = st.time_input("Scheduled arrival (local at destination)",
                        dt.time(defaults["scheduled_arrival"] // 100,
                                defaults["scheduled_arrival"] % 100), key="arrival")
block_time = st.number_input("Scheduled block time (minutes)", 15, 900,
                             int(defaults["scheduled_time"]), key="block_time")
distance = st.number_input("Route distance (miles)", 10, 6000, int(defaults["distance"]), key="distance")


def categorical(label: str, column: str, default: str | None = None):
    known = list(meta["categories"][column])
    typical = default if default in known else meta["most_common"][column]
    choice = st.selectbox(label, known + ["Other..."], index=known.index(typical), key=f"sel_{column}")
    if choice == "Other...":
        custom = st.text_input(f"Enter value for {label}", key=f"custom_{column}")
        value = custom.strip().upper()
        if not value:
            errors.append(f"{label} is required when 'Other...' is selected.")
        elif value not in known:
            warnings.append(
                f"Unknown category '{value}' for {label}: the model ignores unseen categories "
                "(they become all-zero indicators), so treat this score with caution."
            )
        return value
    return choice


airline = categorical("Airline", "AIRLINE", defaults["airline"])
origin = categorical("Origin airport", "ORIGIN_AIRPORT", defaults["origin"])
destination = categorical("Destination airport", "DESTINATION_AIRPORT", defaults["destination"])

dep_hour = departure.hour
if origin and destination and origin == destination:
    errors.append("Origin and destination must be different airports.")
if block_time <= 0:
    errors.append("Scheduled block time must be positive.")
if distance <= 0:
    errors.append("Route distance must be positive.")

implied = (minutes(arrival) - minutes(departure)) % 1440
if abs(implied - int(block_time)) > 180:
    warnings.append(
        f"The scheduled arrival is {implied} minutes after departure but the block time says "
        f"{int(block_time)} minutes. A gap over three hours is usually a time-zone change or an "
        "entry error - please check both times."
    )
if dep_hour >= 21 or dep_hour <= 5:
    warnings.append(
        "Late-evening or night departure: delay accumulates through the operating day. In 2015, "
        "24.5% of 17:00 departures were late against 9.0% of 06:00 departures."
    )
if 6 <= dep_hour <= 9:
    st.caption(
        "Early-morning departure: this is the model's weakest segment - only about 25% of delays "
        "starting 06:00-09:59 were caught in evaluation."
    )
if flight_date.year != 2015:
    warnings.append(
        f"Flight year {flight_date.year} is outside the training window 2015. This prediction is an "
        "extrapolation: the model only knows 2015 schedules. Treat the score with extra caution."
    )

for message in warnings:
    st.warning(message)
for message in errors:
    st.error(message)
if errors:
    st.stop()

raw = {
    "AIRLINE": airline,
    "ORIGIN_AIRPORT": origin,
    "DESTINATION_AIRPORT": destination,
    "SCHEDULED_DEPARTURE": hhmm(departure),
    "SCHEDULED_ARRIVAL": hhmm(arrival),
    "SCHEDULED_TIME": int(block_time),
    "DISTANCE": int(distance),
}
raw.update(schedule_parts(flight_date, hhmm(departure), hhmm(arrival)))
processed = add_engineered_features(pd.DataFrame([raw]))
X = processed[FEATURES]

score = float(pipeline.predict_proba(X)[0, 1])
st.subheader("Result")
st.metric("Delay risk score", f"{score:.3f}")
st.caption(
    f"At the fixed threshold {THRESHOLD:.2f}, this is a "
    f"{'higher' if score >= THRESHOLD else 'lower'} risk flight. This is a risk score, not a probability."
)

try:
    result = explain_rows(pipeline, X, FEATURES)
    group_names, grouped = group_shap_values(result["shap_by_feature"][0], FEATURES)
    order = np.argsort(grouped[0])
    row = processed.iloc[0]
    raising = [phrase_for_group(group_names[j], row, MEDIANS) for j in order[-3:][::-1]]
    lowering = [phrase_for_group(group_names[j], row, MEDIANS) for j in order[:3]]
    st.subheader("Main factors for this flight")
    st.write("**Raises the risk score:** " + "; ".join(raising))
    st.write("**Lowers the risk score:** " + "; ".join(lowering))
    st.caption(
        "These are associations the model uses, not causes of delay. SHAP values are log-odds of "
        "the risk score. Calendar, departure time and arrival time are each shown as one factor."
    )
    with st.expander("Technical details (all per-feature SHAP values, log-odds)"):
        detail = pd.DataFrame({"feature": FEATURES, "shap_value": result["shap_by_feature"][0]})
        detail = detail.iloc[detail["shap_value"].abs().sort_values(ascending=False).index]
        st.dataframe(detail, width="stretch")
except Exception as exc:  # never crash the app on an explanation failure
    st.warning(f"Explanation unavailable for this input: {type(exc).__name__}")
