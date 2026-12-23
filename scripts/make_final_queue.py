"""Build the queue for the final comparison table.

Rows of `reports/05_model_comparison.csv` are measured with one consistent operating rule
(flag the top `p` share of held-out flights, `p` = training delay rate), so they are run as
their own queue instead of being copied out of the search log:

- 4 default baselines, stratified 5-fold;
- the best tuned configuration of each tuned family (chosen by mean PR-AUC in the search log);
- the same models under the day-grouped 5-fold scheme (Decision #20).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

REPORTS = ROOT / "reports"


def main() -> None:
    search = pd.read_csv(REPORTS / "_jobs_tuned.csv")
    queue = json.loads((REPORTS / "_queue_tuned.json").read_text())
    params_by_config = {}
    for job in queue:
        params_by_config.setdefault((job["model"], job["config"]), job.get("params") or {})

    agg = (
        search.groupby(["model", "config"])
        .agg(pr_auc=("pr_auc", "mean"), f1=("f1", "mean"), roc_auc=("roc_auc", "mean"))
        .reset_index()
    )
    tuned_models = ["LogisticRegression", "RandomForest", "XGBoost"]
    best = {}
    for model in tuned_models:
        sub = agg.loc[agg["model"] == model].sort_values("pr_auc", ascending=False)
        best[model] = sub.iloc[0]["config"]
    print("best tuned configuration per model:", best)

    jobs = []
    for model in ("DummyClassifier", "LogisticRegression", "RandomForest", "XGBoost"):
        for fold in range(5):
            jobs.append({"job_id": f"final|baseline|{model}|f{fold}", "kind": "cv", "model": model,
                         "config": "default", "stage": "baseline", "scheme": "stratified", "fold": fold})
    for model in tuned_models:
        cfg = best[model]
        for fold in range(5):
            jobs.append({"job_id": f"final|tuned|{model}|f{fold}", "kind": "cv", "model": model,
                         "config": cfg, "stage": "tuned", "scheme": "stratified", "fold": fold,
                         "params": params_by_config[(model, cfg)]})
    for model in ("DummyClassifier", "LogisticRegression", "RandomForest", "XGBoost"):
        cfg = best.get(model, "default")
        for fold in range(5):
            jobs.append({"job_id": f"final|grouped|{model}|f{fold}", "kind": "cv", "model": model,
                         "config": cfg, "stage": "groupkfold", "scheme": "group", "fold": fold,
                         "params": params_by_config.get((model, cfg), {})})
    (REPORTS / "_queue_final.json").write_text(json.dumps(jobs, indent=1))
    (REPORTS / "05_best_configs.json").write_text(json.dumps(
        {m: {"config": c, "params": params_by_config[(m, c)]} for m, c in best.items()}, indent=1))
    print("final queue jobs:", len(jobs))


if __name__ == "__main__":
    main()
