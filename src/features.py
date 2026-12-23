"""Feature engineering and feature-set definitions for the Flight Delay Early Alert project.

All choices follow the Phase 4 plan and are logged in docs/03_decisions_log.md.
Transforms here are deterministic (no learned parameters) and safe to use before or
inside a scikit-learn Pipeline.
"""
from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import FORBIDDEN_COLUMNS, RANDOM_STATE, TARGET, TEST_SIZE

# --- Allowed base columns (known when the schedule is published, not forbidden, not target) ---
# Confirmed against data/processed/flights_clean.csv (5,714,000 x 32).
CATEGORICAL_COLS = [
    "AIRLINE",
    "ORIGIN_AIRPORT",
    "DESTINATION_AIRPORT",
]

NUMERIC_COLS = [
    "MONTH",
    "DAY",
    "DAY_OF_WEEK",
    "SCHEDULED_DEPARTURE",   # HHMM, local time at origin
    "SCHEDULED_ARRIVAL",     # HHMM, local time at destination
    "SCHEDULED_TIME",        # planned block time in minutes
    "DISTANCE",              # great-circle distance in miles
]

ENGINEERED_NUMERIC = [
    "dep_minute",            # minutes since midnight, local departure
    "arrival_minute",        # minutes since midnight, local arrival
    "dep_hour",              # departure hour of day
    "is_weekend_flight",     # Saturday or Sunday departure
    "day_of_year",           # 1-365, smooth seasonality
]

# --- Feature-set variants used in the Phase 4 ablation (Section F) ---
V0_NUMERIC = list(NUMERIC_COLS)
V0_CATEGORICAL = list(CATEGORICAL_COLS)

V1_NUMERIC = V0_NUMERIC + ENGINEERED_NUMERIC
V1_CATEGORICAL = list(V0_CATEGORICAL)

V2_NUMERIC = V1_NUMERIC + ["is_peak_hour"]          # rejected hypothesis, measured
V2_CATEGORICAL = list(V1_CATEGORICAL)

# V3 removes the raw HHMM columns: dep_minute/arrival_minute are the same information,
# so keeping both is an exact redundancy.
V3_NUMERIC = [c for c in V1_NUMERIC if c not in {"SCHEDULED_DEPARTURE", "SCHEDULED_ARRIVAL"}]
V3_CATEGORICAL = list(V1_CATEGORICAL)

V4_NUMERIC = [c for c in V1_NUMERIC if c != "DAY"]
V4_CATEGORICAL = list(V1_CATEGORICAL)

V5_NUMERIC = [c for c in V1_NUMERIC if c != "day_of_year"]
V5_CATEGORICAL = list(V1_CATEGORICAL)

# V6-V8 combine the two candidate changes (minutes swap, calendar drops) so the final set
# is not knowingly worse than an untested combination.
V6_NUMERIC = [c for c in V3_NUMERIC if c != "DAY"]
V6_CATEGORICAL = list(V1_CATEGORICAL)

V7_NUMERIC = [c for c in V3_NUMERIC if c != "day_of_year"]
V7_CATEGORICAL = list(V1_CATEGORICAL)

V8_NUMERIC = [c for c in V3_NUMERIC if c not in {"DAY", "day_of_year"}]
V8_CATEGORICAL = list(V1_CATEGORICAL)

FEATURE_SETS = {
    "V0_base_10": (V0_NUMERIC, V0_CATEGORICAL),
    "V1_engineered_core": (V1_NUMERIC, V1_CATEGORICAL),
    "V2_add_is_peak_hour": (V2_NUMERIC, V2_CATEGORICAL),
    "V3_minutes_swap": (V3_NUMERIC, V3_CATEGORICAL),
    "V4_drop_day_of_month": (V4_NUMERIC, V4_CATEGORICAL),
    "V5_drop_day_of_year": (V5_NUMERIC, V5_CATEGORICAL),
    "V6_minutes_no_day": (V6_NUMERIC, V6_CATEGORICAL),
    "V7_minutes_no_day_of_year": (V7_NUMERIC, V7_CATEGORICAL),
    "V8_minutes_no_day_no_doy": (V8_NUMERIC, V8_CATEGORICAL),
}

# Approved final feature set (Decision #26): use these names in Phase 5 and the app.
FINAL_FEATURE_SET = "V3_minutes_swap"
FINAL_NUMERIC, FINAL_CATEGORICAL = FEATURE_SETS[FINAL_FEATURE_SET]
FINAL_FEATURES = FINAL_NUMERIC + FINAL_CATEGORICAL


def assert_no_forbidden(df: pd.DataFrame, feature_cols: list[str]) -> None:
    """Raise if any forbidden column or the target appears in the feature list."""
    bad = [c for c in feature_cols if c in set(FORBIDDEN_COLUMNS) | {TARGET}]
    if bad:
        raise ValueError(f"Forbidden/target columns found in features: {bad}")
    engineered = set(ENGINEERED_NUMERIC) | {"is_peak_hour"}
    missing = [c for c in feature_cols if c not in df.columns and c not in engineered]
    if missing:
        raise ValueError(f"Feature columns not present in df (and not engineered): {missing}")


def _hhmm_to_minutes(series: pd.Series) -> pd.Series:
    """Convert an HHMM clock value (e.g. 1735) to minutes since midnight (1055)."""
    return (series // 100) * 60 + (series % 100)


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add deterministic, schedule-time engineered features.

    New columns (all derivable from the published schedule):
    - dep_minute: minutes since midnight of the scheduled departure
    - arrival_minute: minutes since midnight of the scheduled arrival
    - dep_hour: hour of the scheduled departure (0-23)
    - is_weekend_flight: 1 if the departure is on Saturday or Sunday
    - day_of_year: 1-365 position of the date inside the year
    - is_peak_hour: 1 for 06:00-09:59 and 16:00-19:59 (only used by variant V2)

    The function copies the input and never modifies it in place.
    """
    out = df.copy()
    dep = _hhmm_to_minutes(out["SCHEDULED_DEPARTURE"])
    arr = _hhmm_to_minutes(out["SCHEDULED_ARRIVAL"])
    out["dep_minute"] = dep.astype("int16")
    out["arrival_minute"] = arr.astype("int16")
    out["dep_hour"] = (dep // 60).astype("int8")
    out["is_weekend_flight"] = out["DAY_OF_WEEK"].isin([6, 7]).astype("int8")
    out["day_of_year"] = pd.to_datetime(
        dict(year=2015, month=out["MONTH"].astype(int), day=out["DAY"].astype(int))
    ).dt.dayofyear.astype("int16")
    out["is_peak_hour"] = (
        out["dep_hour"].between(6, 9) | out["dep_hour"].between(16, 19)
    ).astype("int8")
    return out


def schedule_parts(date, departure_hhmm: int, arrival_hhmm: int) -> dict:
    """Derive the raw calendar/clock columns from values chosen in the app.

    Verified on all 5,714,000 cleaned rows in Phase 1/8: `DAY_OF_WEEK` follows the
    dataset convention 1=Monday ... 7=Sunday (`date.isoweekday()`), and `MONTH`/`DAY`
    come straight from the calendar date. See Decision #47.
    """
    import datetime as _dt

    if isinstance(date, str):
        date = _dt.date.fromisoformat(date)
    elif hasattr(date, "date") and not isinstance(date, _dt.date):
        date = date.date()
    return {
        "MONTH": int(date.month),
        "DAY": int(date.day),
        "DAY_OF_WEEK": int(date.isoweekday()),
        "SCHEDULED_DEPARTURE": int(departure_hhmm),
        "SCHEDULED_ARRIVAL": int(arrival_hhmm),
    }


def get_xy(df: pd.DataFrame, numeric_cols: list[str], categorical_cols: list[str]):
    """Return (X, y) for a given feature set, after asserting safety."""
    feature_cols = list(numeric_cols) + list(categorical_cols)
    assert_no_forbidden(df, feature_cols)
    X = df[feature_cols].copy()
    y = df[TARGET].copy()
    return X, y


def make_stratified_split(df: pd.DataFrame, test_size: float = TEST_SIZE, random_state: int = RANDOM_STATE):
    """Stratified train/test split on the target. Returns X_train, X_test, y_train, y_test, idx_train, idx_test."""
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    idx = df.index
    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X, y, idx,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    return X_train, X_test, y_train, y_test, idx_train, idx_test


def date_group(df: pd.DataFrame) -> pd.Series:
    """Calendar day of the flight, used as the grouping key for the duplicate-robust check.

    Flights on the same day share weather systems, crew rotations and airport congestion,
    so a random split lets the model see the same operating day in training and validation.
    Grouping by day measures the model on operating days it has never seen (Decision #20).
    """
    return (df["MONTH"].astype(int) * 100 + df["DAY"].astype(int)).astype("int16")
