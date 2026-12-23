"""Build the cleaned dataset, the modelling sample, the split, and the full-data evidence.

Run from the project root:

    python scripts/build_dataset.py

The raw file is 592 MB and 5.8 M rows, so every full-file pass happens here, once, in
chunks of 500,000 rows. Outputs (all git-ignored except the evidence JSON):

- data/processed/flights_clean.csv        cleaned rows (Phase 2 output)
- data/processed/flights_model_sample.csv stratified 100,000-flight modelling sample
- data/processed/split_indices.csv         saved stratified 80/20 split of the sample
- data/processed/full_data_scan.json       the counts and rates quoted in Phases 1-3
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cleaning import RAW_DTYPES, clean_chunk, cleaning_report
from src.config import (
    DATA_PROCESSED,
    DATA_RAW,
    DELAY_THRESHOLD_MIN,
    MODEL_SAMPLE,
    RANDOM_STATE,
    SPLIT_PATH,
    TARGET,
    TEST_SIZE,
)
from src.features import make_stratified_split

CHUNK = 500_000
SAMPLE_ROWS = 100_000
CLEAN_COLS = [
    "YEAR", "MONTH", "DAY", "DAY_OF_WEEK", "AIRLINE", "FLIGHT_NUMBER", "TAIL_NUMBER",
    "ORIGIN_AIRPORT", "DESTINATION_AIRPORT", "SCHEDULED_DEPARTURE", "DEPARTURE_TIME",
    "DEPARTURE_DELAY", "TAXI_OUT", "WHEELS_OFF", "SCHEDULED_TIME", "ELAPSED_TIME",
    "AIR_TIME", "DISTANCE", "WHEELS_ON", "TAXI_IN", "SCHEDULED_ARRIVAL", "ARRIVAL_TIME",
    "ARRIVAL_DELAY", "DIVERTED", "CANCELLED", "CANCELLATION_REASON", "AIR_SYSTEM_DELAY",
    "SECURITY_DELAY", "AIRLINE_DELAY", "LATE_AIRCRAFT_DELAY", "WEATHER_DELAY", TARGET,
]
NUM_STATS = ["MONTH", "DAY", "DAY_OF_WEEK", "SCHEDULED_DEPARTURE", "SCHEDULED_TIME",
             "DISTANCE", "SCHEDULED_ARRIVAL", "ARRIVAL_DELAY"]


def main() -> None:
    started = time.time()
    DATA_PROCESSED.parent.mkdir(parents=True, exist_ok=True)
    clean_path = DATA_PROCESSED
    if clean_path.exists():
        clean_path.unlink()

    report = {}
    missing = {c: 0 for c in RAW_DTYPES}
    stats = {c: {"n": 0, "sum": 0.0, "sumsq": 0.0, "min": np.inf, "max": -np.inf} for c in NUM_STATS}
    hour_total = np.zeros(24); hour_delayed = np.zeros(24)
    dow_total = np.zeros(8); dow_delayed = np.zeros(8)
    month_total = np.zeros(13); month_delayed = np.zeros(13)
    date_total: dict[int, int] = {}; date_delayed: dict[int, int] = {}
    airline_total: dict[str, int] = {}; airline_delayed: dict[str, int] = {}
    origin_total: dict[str, int] = {}; origin_delayed: dict[str, int] = {}
    cause_sum = {"AIRLINE_DELAY": 0.0, "WEATHER_DELAY": 0.0, "AIR_SYSTEM_DELAY": 0.0,
                 "SECURITY_DELAY": 0.0, "LATE_AIRCRAFT_DELAY": 0.0}
    extreme = {"gt360": 0, "gt720": 0, "gt1440": 0}
    hist_edges = np.arange(-90, 481, 5); hist_counts = np.zeros(len(hist_edges) - 1)
    delay_sum = 0.0; delay_sumsq = 0.0; delay_n = 0
    dup_rows = 0
    target_counts = {0: 0, 1: 0}
    sample = {0: pd.DataFrame(), 1: pd.DataFrame()}
    sample_keys = {0: np.array([]), 1: np.array([])}
    per_class = {0: int(round(SAMPLE_ROWS * (1 - 0.1861))), 1: SAMPLE_ROWS - int(round(SAMPLE_ROWS * (1 - 0.1861)))}
    rng = np.random.default_rng(RANDOM_STATE)
    written = 0

    reader = pd.read_csv(DATA_RAW, dtype=RAW_DTYPES, chunksize=CHUNK)
    for i, chunk in enumerate(reader):
        for c in missing:
            missing[c] += int(chunk[c].isna().sum())
        rep = cleaning_report(chunk)
        for k, v in rep.items():
            report[k] = report.get(k, 0) + v
        clean = clean_chunk(chunk)
        clean = clean[CLEAN_COLS]
        clean.to_csv(clean_path, mode="a", header=(written == 0), index=False)
        written += len(clean)

        for c in NUM_STATS:
            v = clean[c].to_numpy(dtype="float64")
            m = ~np.isnan(v)
            if m.any():
                vv = v[m]
                stats[c]["n"] += int(m.sum()); stats[c]["sum"] += float(vv.sum())
                stats[c]["sumsq"] += float((vv * vv).sum())
                stats[c]["min"] = min(stats[c]["min"], float(vv.min()))
                stats[c]["max"] = max(stats[c]["max"], float(vv.max()))
        y = clean[TARGET].to_numpy(dtype="int8")
        d = clean["ARRIVAL_DELAY"].to_numpy(dtype="float64")
        dm = y == 1
        delay_n += len(d); delay_sum += float(d.sum()); delay_sumsq += float((d * d).sum())
        h, _ = np.histogram(d, bins=hist_edges); hist_counts += h
        extreme["gt360"] += int((d > 360).sum()); extreme["gt720"] += int((d > 720).sum())
        extreme["gt1440"] += int((d > 1440).sum())
        for name, col in (("hour", "SCHEDULED_DEPARTURE"), ("dow", "DAY_OF_WEEK"), ("month", "MONTH")):
            key = (clean[col].to_numpy(dtype="int32") // 100) if name == "hour" else clean[col].to_numpy(dtype="int32")
            tgt_t = {"hour": hour_total, "dow": dow_total, "month": month_total}[name]
            tgt_d = {"hour": hour_delayed, "dow": dow_delayed, "month": month_delayed}[name]
            np.add.at(tgt_t, key, 1); np.add.at(tgt_d, key, dm.astype("int32"))
        dd = (clean["MONTH"].astype("int32") * 100 + clean["DAY"].astype("int32")).to_numpy()
        for k, v in pd.Series(dd).value_counts().items():
            date_total[int(k)] = date_total.get(int(k), 0) + int(v)
        for k, v in pd.Series(dd[dm]).value_counts().items():
            date_delayed[int(k)] = date_delayed.get(int(k), 0) + int(v)
        for col, tot, dl in (("AIRLINE", airline_total, airline_delayed),
                             ("ORIGIN_AIRPORT", origin_total, origin_delayed)):
            vals = clean[col].to_numpy()
            for k, v in pd.Series(vals).value_counts().items():
                tot[str(k)] = tot.get(str(k), 0) + int(v)
            for k, v in pd.Series(vals[dm]).value_counts().items():
                dl[str(k)] = dl.get(str(k), 0) + int(v)
        delayed_rows = clean.loc[dm]
        for c in cause_sum:
            cause_sum[c] += float(delayed_rows[c].fillna(0).sum())
        key = clean[["AIRLINE", "FLIGHT_NUMBER", "YEAR", "MONTH", "DAY", "ORIGIN_AIRPORT",
                     "DESTINATION_AIRPORT"]].astype(str).agg("|".join, axis=1)
        dup_rows += int(len(key) - key.nunique())

        # stratified reservoir sample for the modelling file
        for cls in (0, 1):
            part = clean.loc[y == cls]
            if part.empty:
                continue
            target_counts[cls] += len(part)
            keys = rng.random(len(part))
            keep = pd.concat([sample[cls].assign(_k=sample_keys[cls]), part.assign(_k=keys)], ignore_index=True)
            keep = keep.nsmallest(per_class[cls], "_k")
            sample_keys[cls] = keep["_k"].to_numpy()
            sample[cls] = keep.drop(columns="_k")
        print(f"chunk {i}: rows={len(chunk):,} kept={len(clean):,} "
              f"({time.time() - started:.1f}s)", flush=True)

    model_df = pd.concat([sample[0], sample[1]], ignore_index=True)
    model_df = model_df.sample(frac=1.0, random_state=RANDOM_STATE).reset_index(drop=True)
    model_df.to_csv(MODEL_SAMPLE, index=False)

    X_train, X_test, y_train, y_test, idx_train, idx_test = make_stratified_split(model_df)
    split = pd.DataFrame({
        "row_index": np.concatenate([np.asarray(idx_train), np.asarray(idx_test)]),
        "split": ["train"] * len(idx_train) + ["test"] * len(idx_test),
    }).sort_values("row_index")
    split.to_csv(SPLIT_PATH, index=False)

    scan = {
        "raw": {"rows": int(report["raw_rows"]), "columns": len(RAW_DTYPES), "missing": missing},
        "cleaning": {
            "cancelled": int(report["cancelled"]),
            "diverted": int(report["diverted"]),
            "missing_block_time": int(report["missing_block_time"]),
            "invalid_arrival_time": int(report["invalid_arrival_time"]),
            "kept_rows": int(report["kept_rows"]),
        },
        "target": {
            "definition": f"ARRIVAL_DELAY >= {DELAY_THRESHOLD_MIN}",
            "delayed": int(report["kept_rows"]) and int(target_counts[1]),
            "on_time": int(target_counts[0]),
            "delayed_rate": round(target_counts[1] / (target_counts[0] + target_counts[1]), 6),
        },
        "numeric_stats": {
            c: {
                "n": s["n"], "min": s["min"], "max": s["max"],
                "mean": round(s["sum"] / s["n"], 4),
                "std": round(float(np.sqrt(max(s["sumsq"] / s["n"] - (s["sum"] / s["n"]) ** 2, 0))), 4),
            } for c, s in stats.items()
        },
        "delay": {
            "mean": round(delay_sum / delay_n, 4),
            "std": round(float(np.sqrt(delay_sumsq / delay_n - (delay_sum / delay_n) ** 2)), 4),
            "hist_edges": hist_edges.tolist(), "hist_counts": hist_counts.tolist(),
            "extreme": extreme,
        },
        "rate_by_hour": [[h, int(hour_total[h]), int(hour_delayed[h])] for h in range(24)],
        "rate_by_dow": [[k, int(dow_total[k]), int(dow_delayed[k])] for k in range(1, 8)],
        "rate_by_month": [[m, int(month_total[m]), int(month_delayed[m])] for m in range(1, 13)],
        "rate_by_date": sorted([[k, date_total[k], date_delayed.get(k, 0)] for k in date_total],
                               key=lambda r: r[2] / r[1]),
        "rate_by_airline": sorted([[k, airline_total[k], airline_delayed.get(k, 0)] for k in airline_total],
                                  key=lambda r: -(r[2] / r[1])),
        "rate_by_origin": sorted([[k, origin_total[k], origin_delayed.get(k, 0)] for k in origin_total
                                  if origin_total[k] >= 5000], key=lambda r: -(r[2] / r[1])),
        "cause_minutes_total": cause_sum,
        "n_dates": len(date_total),
        "identity_duplicate_rows": int(dup_rows),
        "sample": {
            "rows": int(len(model_df)), "delayed_rate": round(float(model_df[TARGET].mean()), 6),
            "train_rows": int(len(idx_train)), "test_rows": int(len(idx_test)),
            "train_delayed_rate": round(float(y_train.mean()), 6),
            "test_delayed_rate": round(float(y_test.mean()), 6),
        },
    }
    (DATA_PROCESSED.parent / "full_data_scan.json").write_text(
        json.dumps(scan, indent=1), encoding="utf-8"
    )
    print(json.dumps(scan["cleaning"], indent=1))
    print(json.dumps(scan["sample"], indent=1))
    print("clean rows written:", f"{written:,}", "| sample:", len(model_df))
    print(f"finished in {time.time() - started:.1f}s")


if __name__ == "__main__":
    main()
