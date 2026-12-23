"""Phase 6: turn the saved prediction files into the evaluation evidence.

Inputs (written by scripts/run_jobs.py):
- reports/predictions/oof_fold*.csv   day-grouped out-of-fold scores for the locked model
- reports/predictions/locked_xgb.csv  test-set scores for the locked model
- reports/predictions/tuned_rf.csv, tuned_lr.csv, time_xgb.csv

Outputs:
- reports/06_test_metrics.json      headline numbers quoted in the report and the app
- reports/06_threshold_tradeoff.csv precision/recall/F1 against the cut
- reports/06_error_by_segment.csv   where the model fails
- reports/06_calibration.csv        score bin vs observed delay rate
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import SPLIT_PATH, TARGET
from src.modeling import load_frame

REPORTS = ROOT / "reports"
PRED = REPORTS / "predictions"


def topk_positives(scores, rate) -> np.ndarray:
    k = int(round(float(rate) * len(scores)))
    flags = np.zeros(len(scores), dtype=int)
    flags[np.argsort(-np.asarray(scores), kind="stable")[:k]] = 1
    return flags


def oof_scores() -> pd.DataFrame:
    parts = [pd.read_csv(p) for p in sorted(PRED.glob("oof_fold*.csv"))]
    oof = pd.concat(parts, ignore_index=True).sort_values("row_index")
    return oof


def best_f1(scores, y) -> tuple[float, float]:
    from sklearn.metrics import precision_recall_curve

    precision, recall, thresholds = precision_recall_curve(y, scores)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros_like(precision), where=(precision + recall) > 0)
    idx = int(np.argmax(f1[:-1]))
    return float(thresholds[idx]), float(f1[idx])


def headline(y, scores, threshold: float) -> dict:
    flags = (scores >= threshold).astype(int)
    cm = confusion_matrix(y, flags, labels=[0, 1]).ravel().tolist()
    return {
        "n": int(len(y)),
        "threshold": round(threshold, 6),
        "accuracy": round(float((flags == y).mean()), 4),
        "precision": round(float(precision_score(y, flags, zero_division=0)), 4),
        "recall": round(float(recall_score(y, flags, zero_division=0)), 4),
        "f1": round(float(f1_score(y, flags, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y, scores)), 4),
        "pr_auc": round(float(average_precision_score(y, scores)), 4),
        "brier": round(float(brier_score_loss(y, scores)), 4),
        "confusion_matrix": cm,
        "flagged_rate": round(float(flags.mean()), 4),
        "actual_delay_rate": round(float(y.mean()), 4),
    }


def main() -> None:
    oof = oof_scores()
    threshold, oof_f1 = best_f1(oof["score"].to_numpy(), oof["y"].to_numpy())
    oof_metrics = headline(oof["y"].to_numpy(), oof["score"].to_numpy(), threshold)
    oof_metrics["oof_best_f1_at_threshold"] = round(oof_f1, 4)

    test = pd.read_csv(PRED / "locked_xgb.csv")
    y = test[TARGET].to_numpy()
    scores = test["score"].to_numpy()
    test_metrics = headline(y, scores, threshold)
    # the same operating rule used for model comparison: flag the top-k share
    k = int(round(y.mean() * len(y)))
    topk_flags = np.zeros(len(y), dtype=int)
    topk_flags[np.argsort(-scores, kind="stable")[:k]] = 1
    test_metrics_topk = {
        "rule": "flag the top-k share equal to the test delay rate",
        "precision": round(float(precision_score(y, topk_flags, zero_division=0)), 4),
        "recall": round(float(recall_score(y, topk_flags, zero_division=0)), 4),
        "f1": round(float(f1_score(y, topk_flags, zero_division=0)), 4),
    }

    # threshold trade-off curve
    rows = []
    for cut in np.round(np.arange(0.05, 0.96, 0.05), 2):
        flags = (scores >= cut).astype(int)
        rows.append({
            "threshold": float(cut),
            "precision": round(float(precision_score(y, flags, zero_division=0)), 4),
            "recall": round(float(recall_score(y, flags, zero_division=0)), 4),
            "f1": round(float(f1_score(y, flags, zero_division=0)), 4),
            "flagged_rate": round(float(flags.mean()), 4),
        })
    tradeoff = pd.DataFrame(rows)
    tradeoff.to_csv(REPORTS / "06_threshold_tradeoff.csv", index=False)

    # calibration bins
    bins = np.linspace(0, 1, 11)
    frame = pd.DataFrame({"score": scores, "y": y})
    frame["bin"] = pd.cut(frame["score"], bins=bins, include_lowest=True, right=False)
    cal = frame.groupby("bin", observed=True).agg(
        n=("y", "size"), mean_score=("score", "mean"), observed_rate=("y", "mean")
    ).reset_index()
    cal["bin_left"] = [iv.left for iv in cal["bin"]]
    cal["gap"] = (cal["observed_rate"] - cal["mean_score"]).round(4)
    cal[["bin_left", "n", "mean_score", "observed_rate", "gap"]].round(4).to_csv(
        REPORTS / "06_calibration.csv", index=False
    )

    # error analysis by segment
    df = load_frame()
    split = pd.read_csv(SPLIT_PATH)
    test_idx = split.loc[split["split"] == "test", "row_index"].to_numpy()
    test_rows = df.loc[test_idx].reset_index(drop=True)
    assert len(test_rows) == len(test), "prediction file does not match the test split"
    flags = (scores >= threshold).astype(int)
    test_rows["flag"] = flags
    test_rows["score"] = scores

    def segment(col: str, label: str) -> pd.DataFrame:
        g = test_rows.groupby(col, observed=True).apply(
            lambda s: pd.Series({
                "label": label,
                "n": len(s),
                "delay_rate": round(float(s[TARGET].mean()), 4),
                "recall": round(float(((s["flag"] == 1) & (s[TARGET] == 1)).sum() / max(int(s[TARGET].sum()), 1)), 4),
                "false_alarm_rate": round(float(((s["flag"] == 1) & (s[TARGET] == 0)).sum() / max(int((s[TARGET] == 0).sum()), 1)), 4),
                "mean_score": round(float(s["score"].mean()), 4),
            }), include_groups=False)
        g = g.reset_index().rename(columns={col: "segment"})
        return g

    test_rows["dep_band"] = pd.cut(test_rows["dep_hour"], bins=[-1, 5, 9, 13, 17, 21, 23],
                                    labels=["00-05", "06-09", "10-13", "14-17", "18-21", "22-23"])
    test_rows["distance_band"] = pd.cut(test_rows["DISTANCE"], bins=[0, 400, 800, 1200, 2000, 5000],
                                        labels=["<400", "400-800", "800-1200", "1200-2000", "2000+"])
    segments = pd.concat([
        segment("dep_band", "departure hour band"),
        segment("distance_band", "distance band (miles)"),
        segment("MONTH", "month"),
        segment("AIRLINE", "airline"),
    ], ignore_index=True)
    segments.to_csv(REPORTS / "06_error_by_segment.csv", index=False)

    # unseen-period check: train Jan-Oct, score Nov-Dec
    time_pred = pd.read_csv(PRED / "time_xgb.csv")
    time_metrics = headline(time_pred[TARGET].to_numpy(), time_pred["score"].to_numpy(), threshold)
    time_best_thr, time_best_f1 = best_f1(time_pred["score"].to_numpy(), time_pred[TARGET].to_numpy())
    time_metrics["best_threshold_on_period"] = round(time_best_thr, 4)
    time_metrics["best_f1_on_period"] = round(time_best_f1, 4)

    # same-day overlap between training and test rows
    train_idx = split.loc[split["split"] == "train", "row_index"].to_numpy()
    train_rows = df.loc[train_idx]
    train_days = set(zip(train_rows["MONTH"].astype(int), train_rows["DAY"].astype(int)))
    test_days = list(zip(test_rows["MONTH"].astype(int), test_rows["DAY"].astype(int)))
    overlap = float(np.mean([d in train_days for d in test_days]))
    day_rates = test_rows.groupby(["MONTH", "DAY"])[TARGET].mean()
    p = float(test_rows[TARGET].mean())
    var_between = float(((day_rates - p) ** 2).mean())
    var_total = float(test_rows[TARGET].var())
    icc = var_between / var_total if var_total else 0.0

    payload = {
        "locked_model": "XGBoost (tuned, day-grouped OOF threshold)",
        "threshold_from_oof": round(threshold, 6),
        "oof": oof_metrics,
        "test_at_oof_threshold": test_metrics,
        "test_at_topk_rule": test_metrics_topk,
        "time_split": time_metrics,
        "other_models_on_test": {
            name: {
                "roc_auc": round(float(roc_auc_score(
                    pd.read_csv(PRED / f"{name}.csv")[TARGET],
                    pd.read_csv(PRED / f"{name}.csv")["score"])), 4),
                "pr_auc": round(float(average_precision_score(
                    pd.read_csv(PRED / f"{name}.csv")[TARGET],
                    pd.read_csv(PRED / f"{name}.csv")["score"])), 4),
                "f1_topk": round(float(f1_score(
                    pd.read_csv(PRED / f"{name}.csv")[TARGET],
                    topk_positives(pd.read_csv(PRED / f"{name}.csv")["score"].to_numpy(),
                                   pd.read_csv(PRED / f"{name}.csv")[TARGET].mean()))), 4),
            }
            for name in ("tuned_rf", "tuned_lr")
        },
        "same_day_overlap": {
            "share_of_test_rows_whose_day_is_in_train": round(overlap, 4),
            "share_of_delay_variance_between_days": round(icc, 4),
            "n_test_days": int(len(day_rates)),
            "day_delay_rate_min": round(float(day_rates.min()), 4),
            "day_delay_rate_max": round(float(day_rates.max()), 4),
        },
    }
    (REPORTS / "06_test_metrics.json").write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(json.dumps(payload, indent=1))


if __name__ == "__main__":
    main()
