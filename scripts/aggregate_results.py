"""Turn the per-fold job logs into the two evidence tables.

- reports/04_feature_ablation.csv : Phase 4, 9 feature-set variants x 2 learners x 5 folds
- reports/05_model_comparison.csv : Phase 5/6, baseline vs tuned vs day-grouped, mean +- std

Every number is a mean over the five folds of the same saved split, so the tables can be
rebuilt from the job logs at any time (`python scripts/aggregate_results.py`).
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


def _agg(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    out = df.groupby(keys).agg(
        n_folds=("fold", "count"),
        f1_mean=("f1", "mean"), f1_std=("f1", "std"),
        roc_auc_mean=("roc_auc", "mean"), roc_auc_std=("roc_auc", "std"),
        pr_auc_mean=("pr_auc", "mean"), pr_auc_std=("pr_auc", "std"),
        fit_time_mean_s=("fit_time_s", "mean"),
        total_fit_s=("fit_time_s", "sum"),
    ).reset_index()
    for c in ["f1_mean", "f1_std", "roc_auc_mean", "roc_auc_std", "pr_auc_mean", "pr_auc_std"]:
        out[c] = out[c].round(4)
    out["fit_time_mean_s"] = out["fit_time_mean_s"].round(2)
    out["total_fit_s"] = out["total_fit_s"].round(1)
    return out


def main() -> None:
    abl = pd.read_csv(REPORTS / "_jobs_ablation.csv")
    table = _agg(abl, ["feature_set", "model"]).rename(columns={"feature_set": "variant"})
    table = table.sort_values(["model", "f1_mean"], ascending=[True, False])
    table.to_csv(REPORTS / "04_feature_ablation.csv", index=False)
    print("04_feature_ablation.csv rows:", len(table))

    final = pd.read_csv(REPORTS / "_jobs_final.csv")
    best = json.loads((REPORTS / "05_best_configs.json").read_text())
    final["stage"] = final["job_id"].str.split("|").str[1]
    final["config_label"] = final.apply(
        lambda r: r["config"] if r["stage"] != "tuned" else f"tuned ({r['config']})", axis=1
    )
    final["cv_scheme"] = final["scheme"].map({"stratified": "StratifiedKFold", "group": "GroupKFold(day)"})
    rows = []
    for (stage, model, config_label, scheme), sub in final.groupby(
        ["stage", "model", "config_label", "cv_scheme"], sort=False
    ):
        agg = _agg(sub, ["model"]).iloc[0]
        params = {}
        if stage == "tuned":
            params = best.get(model, {}).get("params", {})
        elif stage == "groupkfold" and model in best:
            params = best[model]["params"]
        rows.append({
            "stage": stage, "model": model, "config": config_label, "cv_scheme": scheme,
            "n_folds": int(agg["n_folds"]),
            "f1_mean": agg["f1_mean"], "f1_std": agg["f1_std"],
            "roc_auc_mean": agg["roc_auc_mean"], "roc_auc_std": agg["roc_auc_std"],
            "pr_auc_mean": agg["pr_auc_mean"], "pr_auc_std": agg["pr_auc_std"],
            "fit_time_mean_s": agg["fit_time_mean_s"], "total_fit_s": agg["total_fit_s"],
            "search_best_params": str(params) if params else "",
            "complexity": str(sub["complexity"].iloc[0]),
        })
    order = {"baseline": 0, "tuned": 1, "groupkfold": 2}
    out = pd.DataFrame(rows).sort_values(["stage", "model"], key=lambda s: s.map(order) if s.name == "stage" else s)
    out.to_csv(REPORTS / "05_model_comparison.csv", index=False)
    print("05_model_comparison.csv rows:", len(out))
    print(out[["stage", "model", "cv_scheme", "f1_mean", "roc_auc_mean", "pr_auc_mean"]].to_string(index=False))


if __name__ == "__main__":
    main()
