"""Sensitivity of risk scores to the month feature only (Phase 8 refinement).

Five fixed test flights are scored with the locked model while only `MONTH` changes; day,
times, airline, route and distance stay as recorded. This does NOT refit or change the model.
"""
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import MODELS_DIR, SPLIT_PATH
from src.features import FEATURE_SETS, FINAL_FEATURE_SET, get_xy
from src.modeling import load_frame

MONTHS = list(range(1, 13))


def main() -> None:
    pipeline = joblib.load(MODELS_DIR / "flight_delay_pipeline.joblib")
    df = load_frame()
    split = pd.read_csv(SPLIT_PATH)
    test_idx = split.loc[split["split"] == "test", "row_index"].to_numpy()
    numeric, categorical = FEATURE_SETS[FINAL_FEATURE_SET]
    X_test, _ = get_xy(df.loc[test_idx], numeric, categorical)
    rows = [int(X_test.index[0]), int(X_test.index[100]), int(X_test.index[1000]),
            int(X_test.index[5000]), int(X_test.index[-1])]

    records = []
    for row in rows:
        base = X_test.loc[[row]].copy()
        scores = {m: float(pipeline.predict_proba(base.assign(MONTH=m))[0, 1]) for m in MONTHS}
        records.append({
            "row": row,
            "original_month": int(base.iloc[0]["MONTH"]),
            **{f"score_month_{m}": round(scores[m], 4) for m in MONTHS},
            "range_across_months": round(max(scores.values()) - min(scores.values()), 4),
        })
    table = pd.DataFrame(records)
    out = ROOT / "reports" / "month_sensitivity.csv"
    table.to_csv(out, index=False)
    print(table[["row", "original_month", "range_across_months"]].to_string(index=False))
    print("\nmean score range across months: %.4f" % table["range_across_months"].mean())
    print("max  score range across months: %.4f" % table["range_across_months"].max())
    print("saved:", out.relative_to(ROOT).as_posix())


if __name__ == "__main__":
    main()
