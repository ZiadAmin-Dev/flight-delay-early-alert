"""Generate the job queues for Phase 4 (ablation) and Phase 5 (baselines, tuning, day-grouped).

Queues are plain JSON lists so `scripts/run_jobs.py` can resume them. Run this once, before
the measurement runs; re-running it is safe (it overwrites the queue files).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import SPLIT_PATH, TARGET
from src.features import FEATURE_SETS
from src.modeling import N_ITER, load_frame, sample_param_combos

REPORTS = ROOT / "reports"


def main() -> None:
    df = load_frame()
    split = pd.read_csv(SPLIT_PATH)
    train = df.loc[split.loc[split["split"] == "train", "row_index"].to_numpy()]
    pos = int(train[TARGET].sum())
    neg_pos_ratio = (len(train) - pos) / pos

    # --- Phase 4: feature-set ablation, 2 cheap-and-fast learners x 9 variants x 5 folds ---
    ablation = []
    for variant in FEATURE_SETS:
        for model in ("LogisticRegression", "RandomForest"):
            for fold in range(5):
                ablation.append({
                    "job_id": f"ablation|{variant}|{model}|f{fold}", "kind": "cv",
                    "feature_set": variant, "model": model, "config": "default",
                    "scheme": "stratified", "fold": fold,
                })
    (REPORTS / "_queue_ablation.json").write_text(json.dumps(ablation, indent=1))

    # --- Phase 5: baselines, tuned candidates, day-grouped check ---
    jobs = []
    for model in ("DummyClassifier", "LogisticRegression", "RandomForest", "XGBoost"):
        for fold in range(5):
            jobs.append({"job_id": f"base|{model}|f{fold}", "kind": "cv", "model": model,
                         "config": "default", "scheme": "stratified", "fold": fold})
    for model in ("LogisticRegression", "RandomForest", "XGBoost"):
        for c, params in enumerate(sample_param_combos(model, N_ITER[model], neg_pos_ratio=neg_pos_ratio)):
            for fold in range(5):
                jobs.append({"job_id": f"tuned|{model}|c{c:02d}|f{fold}", "kind": "cv", "model": model,
                             "config": f"cand_{c:02d}", "params": params, "scheme": "stratified",
                             "fold": fold})
    (REPORTS / "_queue_tuned.json").write_text(json.dumps(jobs, indent=1))

    print("ablation jobs:", len(ablation), "| phase 5 jobs:", len(jobs))
    print("negative/positive ratio on training rows:", round(neg_pos_ratio, 4))


if __name__ == "__main__":
    main()
