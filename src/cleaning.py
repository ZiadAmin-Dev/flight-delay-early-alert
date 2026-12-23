"""Data cleaning utilities for the Flight Delay Early Alert project.

Cleaning is implemented in `notebooks/02_data_cleaning.ipynb` (executed, with before/after
evidence), following Decisions #8-#15. The full-file pass that writes
`data/processed/flights_clean.csv` is run by `scripts/build_dataset.py`, because the raw file
is 592 MB and the notebook has to re-run in about a minute; the notebook displays the recorded
full-file evidence and verifies the file the script wrote.

The rules themselves live in one place so the notebook and the script cannot drift apart:
`cleaning_report()` returns the counts each rule removes.
"""
from __future__ import annotations

import pandas as pd

from src.config import DELAY_THRESHOLD_MIN, TARGET

# Compact dtypes for the 592 MB raw file (read in chunks).
RAW_DTYPES = {
    "YEAR": "int16", "MONTH": "int8", "DAY": "int8", "DAY_OF_WEEK": "int8",
    "AIRLINE": "object", "FLIGHT_NUMBER": "int32", "TAIL_NUMBER": "object",
    "ORIGIN_AIRPORT": "object", "DESTINATION_AIRPORT": "object",
    "SCHEDULED_DEPARTURE": "float32", "DEPARTURE_TIME": "float32",
    "DEPARTURE_DELAY": "float32", "TAXI_OUT": "float32", "WHEELS_OFF": "float32",
    "SCHEDULED_TIME": "float32", "ELAPSED_TIME": "float32", "AIR_TIME": "float32",
    "DISTANCE": "float32", "WHEELS_ON": "float32", "TAXI_IN": "float32",
    "SCHEDULED_ARRIVAL": "float32", "ARRIVAL_TIME": "float32", "ARRIVAL_DELAY": "float32",
    "DIVERTED": "int8", "CANCELLED": "int8", "CANCELLATION_REASON": "object",
    "AIR_SYSTEM_DELAY": "float32", "SECURITY_DELAY": "float32", "AIRLINE_DELAY": "float32",
    "LATE_AIRCRAFT_DELAY": "float32", "WEATHER_DELAY": "float32",
}


def clean_chunk(chunk: pd.DataFrame, *, add_target: bool = True) -> pd.DataFrame:
    """Apply the approved cleaning rules to one chunk of the raw data.

    Rules (Decisions #9-#13):
    - keep only flights that actually arrived (drop cancelled and diverted flights);
    - drop rows without a scheduled block time (6 rows in the whole file);
    - drop rows whose scheduled arrival is written 2400 (not a valid HH:MM value);
    - add the binary target `is_delayed` = ARRIVAL_DELAY >= 15 minutes.
    Nothing is imputed here; imputation lives inside the model pipeline.
    """
    out = chunk.loc[(chunk["CANCELLED"] == 0) & (chunk["DIVERTED"] == 0)]
    out = out.loc[out["SCHEDULED_TIME"].notna()]
    out = out.loc[out["SCHEDULED_ARRIVAL"] < 2400]
    if add_target:
        out = out.assign(**{TARGET: (out["ARRIVAL_DELAY"] >= DELAY_THRESHOLD_MIN).astype("int8")})
    return out.copy()


def cleaning_report(chunk: pd.DataFrame) -> dict:
    """Counts removed by each cleaning rule for one chunk (summed by the caller)."""
    n_raw = int(len(chunk))
    cancelled = int((chunk["CANCELLED"] == 1).sum())
    diverted = int((chunk["DIVERTED"] == 1).sum())
    missing_block = int(((chunk["CANCELLED"] == 0) & (chunk["DIVERTED"] == 0) & chunk["SCHEDULED_TIME"].isna()).sum())
    bad_arrival = int(
        ((chunk["CANCELLED"] == 0) & (chunk["DIVERTED"] == 0) & chunk["SCHEDULED_TIME"].notna()
         & (chunk["SCHEDULED_ARRIVAL"] >= 2400)).sum()
    )
    kept = int(len(clean_chunk(chunk, add_target=False)))
    return {
        "raw_rows": n_raw,
        "cancelled": cancelled,
        "diverted": diverted,
        "missing_block_time": missing_block,
        "invalid_arrival_time": bad_arrival,
        "kept_rows": kept,
    }
