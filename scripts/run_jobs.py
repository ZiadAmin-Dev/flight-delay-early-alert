"""Resumable, budgeted job runner for every measured fit in the project.

The project environment has one CPU core, and each Python process is short-lived, so a
cross-validation run cannot be one long call. Instead every fit is a *job*: one model
configuration on one fold. The queue lives in JSON, each finished job is appended to a CSV
straight away, and re-running the same command continues where the last call stopped.

    python scripts/run_jobs.py --queue reports/_queue_ablation.json \
        --results reports/_jobs_ablation.csv --budget 90

Job kinds
- ``cv``:   fit on one fold of the training rows, score the held-out fold.
- ``oof``:  fit on one fold, store out-of-fold scores for the threshold choice (Phase 6).
- ``test``: fit on all training rows, store scores for the test rows (Phase 6).
- ``time``: fit on January-October, store scores for November-December (Phase 6).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import RANDOM_STATE, SPLIT_PATH
from src.features import FEATURE_SETS, TARGET, date_group
from src.modeling import build_pipeline, describe_complexity, load_frame

RESULTS_COLUMNS = ["job_id", "kind", "feature_set", "model", "config", "scheme", "fold",
                   "f1", "f1_at_0_5", "threshold", "roc_auc", "pr_auc", "fit_time_s",
                   "complexity", "n_rows", "seconds"]


def topk_positives(scores, train_rate) -> np.ndarray:
    """Flag the highest-scoring share of rows equal to the training delay rate.

    With 18.6% delayed flights a 0.5 cut labels almost nothing as delayed, and a cut tuned
    on the model's own training scores is biased for tree ensembles (their training scores
    saturate near 0 and 1). The comparison therefore uses one rule everywhere: alert on the
    top `p` share of held-out flights, where `p` is the delay rate in the training rows.
    Ranking instead of a fixed cut also keeps the trivial DummyClassifier honest: a constant
    score cannot flag everything. Only training labels and held-out scores are used.
    """
    k = int(round(float(train_rate) * len(scores)))
    order = np.argsort(-np.asarray(scores), kind="stable")
    flags = np.zeros(len(scores), dtype=int)
    flags[order[:k]] = 1
    return flags


def load_context() -> dict:
    df = load_frame()
    split = pd.read_csv(SPLIT_PATH)
    train_idx = split.loc[split["split"] == "train", "row_index"].to_numpy()
    test_idx = split.loc[split["split"] == "test", "row_index"].to_numpy()
    train = df.loc[train_idx].reset_index(drop=True)
    test = df.loc[test_idx].reset_index(drop=True)
    return {"df": df, "train": train, "test": test, "train_idx": train_idx, "test_idx": test_idx}


def fold_indices(train: pd.DataFrame, scheme: str) -> list[tuple[np.ndarray, np.ndarray]]:
    y = train[TARGET]
    if scheme == "group":
        groups = date_group(train)
        cv = GroupKFold(n_splits=5)
        return list(cv.split(train, y, groups=groups))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    return list(cv.split(train, y))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--queue", required=True)
    parser.add_argument("--results", required=True)
    parser.add_argument("--budget", type=float, default=90.0)
    args = parser.parse_args()

    started = time.time()
    queue = json.loads(Path(args.queue).read_text())
    results_path = Path(args.results)
    done = set()
    if results_path.exists():
        done = set(pd.read_csv(results_path)["job_id"].astype(str))
    todo = [j for j in queue if str(j["job_id"]) not in done]
    print(f"queue {Path(args.queue).name}: {len(queue)} jobs, {len(done)} done, {len(todo)} to run", flush=True)
    if not todo:
        print("nothing to do", flush=True)
        return

    ctx = load_context()
    train, test = ctx["train"], ctx["test"]
    folds = {scheme: fold_indices(train, scheme) for scheme in ("stratified", "group")}
    pred_dir = ROOT / "reports" / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    ran = 0
    for job in todo:
        if time.time() - started > args.budget:
            break
        kind = job["kind"]
        feature_set = job.get("feature_set", "V3_minutes_swap")
        numeric, categorical = FEATURE_SETS[feature_set]
        cols = list(numeric) + list(categorical)
        pipeline = build_pipeline(job["model"], job.get("params") or {}, feature_set)
        t0 = time.time()
        row = {
            "job_id": str(job["job_id"]), "kind": kind, "feature_set": feature_set,
            "model": job["model"], "config": job.get("config", "default"),
            "scheme": job.get("scheme", "stratified"), "fold": job.get("fold", -1),
        }
        if kind == "cv":
            tr_idx, va_idx = folds[job["scheme"]][job["fold"]]
            X_tr, y_tr = train.loc[tr_idx, cols], train.loc[tr_idx, TARGET]
            X_va, y_va = train.loc[va_idx, cols], train.loc[va_idx, TARGET]
            pipeline.fit(X_tr, y_tr)
            scores = pipeline.predict_proba(X_va)[:, 1]
            flags = topk_positives(scores, float(np.mean(y_tr)))
            threshold = float(np.min(scores[flags == 1])) if flags.any() else 0.5
            row.update({
                "f1": float(f1_score(y_va, flags)),
                "f1_at_0_5": float(f1_score(y_va, (scores >= 0.5).astype(int))),
                "threshold": round(threshold, 6),
                "roc_auc": float(roc_auc_score(y_va, scores)),
                "pr_auc": float(average_precision_score(y_va, scores)),
                "complexity": str(describe_complexity(job["model"], pipeline)),
                "n_rows": int(len(tr_idx)),
            })
        elif kind == "oof":
            tr_idx, va_idx = folds["group"][job["fold"]]
            X_tr, y_tr = train.loc[tr_idx, cols], train.loc[tr_idx, TARGET]
            X_va = train.loc[va_idx, cols]
            pipeline.fit(X_tr, y_tr)
            scores = pipeline.predict_proba(X_va)[:, 1]
            out = pd.DataFrame({"row_index": va_idx, "y": train.loc[va_idx, TARGET].to_numpy(), "score": scores})
            out.to_csv(pred_dir / f"oof_fold{job['fold']}.csv", index=False)
            row.update({"threshold": None,
                        "complexity": str(describe_complexity(job["model"], pipeline)),
                        "f1": float(f1_score(out["y"], (scores >= 0.5).astype(int))),
                        "f1_at_0_5": float(f1_score(out["y"], (scores >= 0.5).astype(int))),
                        "roc_auc": float(roc_auc_score(out["y"], scores)),
                        "pr_auc": float(average_precision_score(out["y"], scores)),
                        "n_rows": int(len(tr_idx))})
        elif kind in ("test", "time"):
            if kind == "test":
                fit_rows, score_rows = train, test
            else:
                fit_rows = train.loc[train["MONTH"] <= 10]
                score_rows = pd.concat([train.loc[train["MONTH"] > 10], test.loc[test["MONTH"] > 10]])
            pipeline.fit(fit_rows[cols], fit_rows[TARGET])
            scores = pipeline.predict_proba(score_rows[cols])[:, 1]
            flags = topk_positives(scores, float(fit_rows[TARGET].mean()))
            threshold = float(np.min(scores[flags == 1])) if flags.any() else 0.5
            out = score_rows[["MONTH", "DAY", TARGET]].reset_index().rename(columns={"index": "row_index"})
            out["score"] = scores
            out.to_csv(pred_dir / f"{job['config']}.csv", index=False)
            row.update({"threshold": round(threshold, 6),
                        "complexity": str(describe_complexity(job["model"], pipeline)),
                        "f1": float(f1_score(out[TARGET], flags)),
                        "f1_at_0_5": float(f1_score(out[TARGET], (scores >= 0.5).astype(int))),
                        "roc_auc": float(roc_auc_score(out[TARGET], scores)),
                        "pr_auc": float(average_precision_score(out[TARGET], scores)),
                        "n_rows": int(len(fit_rows))})
        else:
            raise ValueError(f"unknown kind {kind}")
        row["fit_time_s"] = round(time.time() - t0, 2)
        row["seconds"] = row["fit_time_s"]
        pd.DataFrame([row])[RESULTS_COLUMNS].to_csv(
            results_path, mode="a", header=not results_path.exists(), index=False
        )
        ran += 1
        print(f"  [{ran}] {row['job_id']} f1={row.get('f1', float('nan')):.4f} "
              f"{row['fit_time_s']}s", flush=True)

    remaining = len(todo) - ran
    print(f"ran {ran} jobs in {time.time() - started:.1f}s; {remaining} left in this queue", flush=True)


if __name__ == "__main__":
    main()
