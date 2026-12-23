"""Build and verify the Phase 8 model artifact. Run from the project root.

The app never touches the dataset: this script is a one-off local build step. It refits the
locked configuration on the 80,000 training rows, writes `models/flight_delay_pipeline.joblib`
and `models/metadata.json`, then reloads the artifact and checks that it reproduces the Phase 6
test metrics exactly.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import MODELS_DIR, RANDOM_STATE, SPLIT_PATH
from src.features import FINAL_CATEGORICAL, FINAL_FEATURE_SET, FINAL_NUMERIC, FEATURE_SETS, get_xy
from src.modeling import build_pipeline, load_frame

MODEL_PATH = MODELS_DIR / "flight_delay_pipeline.joblib"
META_PATH = MODELS_DIR / "metadata.json"
RAW_NUMERIC_INPUTS = ["SCHEDULED_DEPARTURE", "SCHEDULED_ARRIVAL", "SCHEDULED_TIME", "DISTANCE"]
RAW_CATEGORICAL_INPUTS = ["AIRLINE", "ORIGIN_AIRPORT", "DESTINATION_AIRPORT"]


def _json_number(value):
    v = float(value)
    return int(v) if v.is_integer() else round(v, 4)


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    started = time.time()
    best = json.loads((ROOT / "reports" / "05_best_configs.json").read_text())
    params = best["XGBoost"]["params"]
    metrics = json.loads((ROOT / "reports" / "06_test_metrics.json").read_text())
    threshold = float(metrics["threshold_from_oof"])

    df = load_frame()
    split = pd.read_csv(SPLIT_PATH)
    train_idx = split.loc[split["split"] == "train", "row_index"].to_numpy()
    test_idx = split.loc[split["split"] == "test", "row_index"].to_numpy()
    numeric, categorical = FEATURE_SETS[FINAL_FEATURE_SET]
    X_train, y_train = get_xy(df.loc[train_idx], numeric, categorical)
    X_test, y_test = get_xy(df.loc[test_idx], numeric, categorical)

    print("fitting the locked pipeline on", len(X_train), "training rows ...")
    pipeline = build_pipeline("XGBoost", params, FINAL_FEATURE_SET).fit(X_train, y_train)
    joblib.dump(pipeline, MODEL_PATH)

    dtrain = df.loc[train_idx]
    ranges = {c: {"min": _json_number(dtrain[c].min()), "max": _json_number(dtrain[c].max()),
                  "median": _json_number(dtrain[c].median())} for c in RAW_NUMERIC_INPUTS}
    categories = {c: [str(v) for v in sorted(dtrain[c].dropna().unique())] for c in RAW_CATEGORICAL_INPUTS}
    most_common = {c: str(dtrain[c].mode().iloc[0]) for c in RAW_CATEGORICAL_INPUTS}
    top_route = dtrain.groupby(["ORIGIN_AIRPORT", "DESTINATION_AIRPORT"]).size().sort_values(ascending=False)
    origin, destination = top_route.index[0]
    typical_dep = int(dtrain["SCHEDULED_DEPARTURE"].mode().iloc[0])
    typical_block = _json_number(dtrain["SCHEDULED_TIME"].median())
    route_rows = dtrain.loc[(dtrain["ORIGIN_AIRPORT"] == origin) & (dtrain["DESTINATION_AIRPORT"] == destination)]
    typical_arrival = int(route_rows["SCHEDULED_ARRIVAL"].mode().iloc[0])
    typical_distance = _json_number(route_rows["DISTANCE"].median())

    metadata = {
        "model": "XGBClassifier (tree_method=hist)",
        "phase": "Phase 8 artifact",
        "random_state": RANDOM_STATE,
        "threshold": round(threshold, 4),
        "threshold_note": ("Chosen on day-grouped out-of-fold scores from the 80,000 training rows "
                           "(Phase 6, Decision #30); the test set never influenced it."),
        "features": {
            "numeric": list(FINAL_NUMERIC),
            "categorical": list(FINAL_CATEGORICAL),
            "n_total": len(FINAL_NUMERIC) + len(FINAL_CATEGORICAL),
            "n_encoded": int(len(pipeline.named_steps["preprocess"].get_feature_names_out())),
            "feature_set": FINAL_FEATURE_SET,
        },
        "categories": categories,
        "most_common": most_common,
        "default_flight": {
            "date": "2015-06-15",
            "airline": most_common["AIRLINE"],
            "origin": origin,
            "destination": destination,
            "scheduled_departure": typical_dep,
            "scheduled_arrival": typical_arrival,
            "scheduled_time": typical_block,
            "distance": typical_distance,
        },
        "numeric_ranges": ranges,
        "model_params": params,
        "metrics": {
            "stratified_cv_f1": 0.3704,
            "day_grouped_cv_f1": 0.3459,
            "random_split_test_f1": metrics["test_at_oof_threshold"]["f1"],
            "random_split_test_roc_auc": metrics["test_at_oof_threshold"]["roc_auc"],
            "unseen_period_f1": metrics["time_split"]["f1"],
            "unseen_period_roc_auc": metrics["time_split"]["roc_auc"],
            "unseen_period_f1_retuned": metrics["time_split"]["best_f1_on_period"],
            "brier_score": metrics["test_at_oof_threshold"]["brier"],
            "realistic_statement": ("F1 on unseen flights of the same year is about 0.40 at the frozen "
                                    "threshold; on a period the model never saw (Nov-Dec 2015) it is "
                                    "0.23-0.33. Scores are risk scores, not probabilities."),
            "output_label": "risk score (log-odds shifted by scale_pos_weight=3), not a probability",
        },
        "data_scope": {
            "year": 2015,
            "country": "United States domestic",
            "airlines": int(len(categories["AIRLINE"])),
            "origin_airports": int(len(categories["ORIGIN_AIRPORT"])),
            "note": "The model only knows 2015; any other year is an extrapolation.",
        },
        "warnings": {
            "late_evening": ("Delay accumulates during the day: 24.5% of 17:00 departures were late in "
                             "2015 against 9.0% of 06:00 departures."),
            "early_morning": ("06:00-09:59 delays are the weakest segment: only 25% were caught in "
                              "evaluation."),
            "unseen_route": ("A route that never appears in training produces all-zero airport "
                             "indicators, so treat the score with caution."),
        },
        "artifact": "models/flight_delay_pipeline.joblib",
    }
    META_PATH.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    reloaded = joblib.load(MODEL_PATH)
    scores = reloaded.predict_proba(X_test)[:, 1]
    pred = (scores >= threshold).astype(int)
    cm = confusion_matrix(y_test, pred, labels=[0, 1]).ravel().tolist()
    expected = metrics["test_at_oof_threshold"]["confusion_matrix"]
    print("reloaded confusion matrix:", cm, "| Phase 6:", expected)
    assert cm == expected, "reloaded artifact does not reproduce Phase 6"
    print("reloaded F1 %.4f | precision %.4f | recall %.4f | ROC-AUC %.4f | PR-AUC %.4f" % (
        f1_score(y_test, pred), precision_score(y_test, pred), recall_score(y_test, pred),
        roc_auc_score(y_test, scores), average_precision_score(y_test, scores)))
    for idx in [int(test_idx[0]), int(test_idx[100]), int(test_idx[-1])]:
        print("  row %d: %.6f" % (idx, float(reloaded.predict_proba(df.loc[[idx], numeric + categorical])[0, 1])))
    print("artifact size: %.2f MB" % (MODEL_PATH.stat().st_size / 1e6))
    print("build + verify finished in %.1f s" % (time.time() - started))


if __name__ == "__main__":
    main()
