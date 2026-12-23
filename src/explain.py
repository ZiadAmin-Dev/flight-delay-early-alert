"""Phase 7 SHAP helpers shared by the notebook and the Phase 8 Streamlit app.

Keep this small: it only (1) runs a TreeExplainer on the fitted XGBoost booster,
(2) maps the one-hot encoded columns back to the original schedule features, and
(3) checks that SHAP values + base value reconstruct the model margin.

Units: SHAP values are in the model's raw margin (log-odds) space. Because the
locked model uses `scale_pos_weight`, that margin is deliberately shifted, so these
values explain a *risk score*, not a probability (Decision #31).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import xgboost as xgb

# `shap.TreeExplainer` cannot read the booster written by xgboost 3.x here: the saved config
# stores `base_score` as the string "[4.079273E-1]", which the shap version in this environment
# fails to parse ("could not convert string to float"). XGBoost computes the same TreeSHAP
# values itself with `pred_contribs=True`, and the reconstruction check below proves the values
# are consistent with the model's own margin, so that is what we use (Decision #32).

# Staff-facing groups: several columns describe one operating concept.
FEATURE_GROUPS = {
    "calendar / season": ["MONTH", "DAY", "DAY_OF_WEEK", "is_weekend_flight", "day_of_year"],
    "departure time of day": ["SCHEDULED_DEPARTURE", "dep_minute", "dep_hour"],
    "arrival time of day": ["SCHEDULED_ARRIVAL", "arrival_minute"],
}
CATEGORICAL_LABELS = {
    "AIRLINE": "airline",
    "ORIGIN_AIRPORT": "origin airport",
    "DESTINATION_AIRPORT": "destination airport",
}


def one_hot_to_original_map(preprocessor, original_cols: list[str]) -> list[str]:
    """One entry per encoded column: the original schedule feature it came from.

    One-hot columns are named like ``AIRLINE_DL``; numeric columns keep their own name.
    Prefixes emitted by ColumnTransformer are stripped.
    """
    mapping = []
    for name in preprocessor.get_feature_names_out():
        clean = name
        for prefix in ("num__", "cat__"):
            if clean.startswith(prefix):
                clean = clean[len(prefix):]
        hit = next((c for c in original_cols if clean == c), None)
        if hit is None:
            hit = next((c for c in original_cols if clean.startswith(c + "_")), None)
        if hit is None:
            raise ValueError(f"cannot map encoded column {name!r} to a source feature")
        mapping.append(hit)
    return mapping


def _positive_class_shap(values):
    """XGBoost may return (rows, features, classes); keep the positive class."""
    if getattr(values, "ndim", 2) == 3:
        return values[:, :, -1]
    return values


def explain_rows(pipeline, X: pd.DataFrame, original_feature_cols: list[str]) -> dict:
    """Explain rows of a fitted pipeline and aggregate SHAP to the original features.

    Returns a dict with ``shap_by_feature`` (rows x n_features, log-odds), ``base_value``,
    ``X_encoded``, ``mapping``, ``margin`` and ``max_reconstruction_error``.
    """
    preprocess = pipeline.named_steps["preprocess"]
    model = pipeline.named_steps["model"]
    X_encoded = preprocess.transform(X)

    dmat = xgb.DMatrix(X_encoded)
    contribs = np.asarray(model.get_booster().predict(dmat, pred_contribs=True))
    encoded_shap = contribs[:, :-1]
    base = float(contribs[0, -1])

    mapping = one_hot_to_original_map(preprocess, original_feature_cols)
    position = {col: i for i, col in enumerate(original_feature_cols)}
    aggregated = np.zeros((encoded_shap.shape[0], len(original_feature_cols)))
    for encoded_col, source in enumerate(mapping):
        aggregated[:, position[source]] += encoded_shap[:, encoded_col]

    margin = model.get_booster().predict(dmat, output_margin=True)
    error = float(np.max(np.abs((base + aggregated.sum(axis=1)) - margin)))

    return {
        "shap_by_feature": aggregated,
        "base_value": base,
        "encoded_shap": encoded_shap,
        "X_encoded": X_encoded,
        "mapping": mapping,
        "margin": margin,
        "max_reconstruction_error": error,
        "explainer": None,
    }


def group_shap_values(values, feature_cols: list[str]) -> tuple[list[str], np.ndarray]:
    """Sum related columns into staff-facing factors.

    Returns (group_names, grouped_values); the original per-feature values are never
    discarded, so the app can show them in a technical expander.
    """
    position = {col: i for i, col in enumerate(feature_cols)}
    grouped_members: list[tuple[str, list[str]]] = []
    used: set[str] = set()
    for name, members in FEATURE_GROUPS.items():
        present = [c for c in members if c in position]
        if present:
            grouped_members.append((name, present))
            used |= set(present)
    grouped_members += [(col, [col]) for col in feature_cols if col not in used]

    matrix = np.atleast_2d(np.asarray(values))
    grouped = np.column_stack([
        matrix[:, [position[col] for col in members]].sum(axis=1)
        for _, members in grouped_members
    ])
    return [name for name, _ in grouped_members], grouped


def phrase_for_group(name: str, row: pd.Series, train_medians: dict | None = None) -> str:
    """Plain-language phrase for a grouped factor, including its actual value."""
    if name == "calendar / season":
        return "calendar / season: %02d/%02d" % (int(row["MONTH"]), int(row["DAY"]))
    if name == "departure time of day":
        return "departure at %02d:%02d" % (int(row["dep_minute"]) // 60, int(row["dep_minute"]) % 60)
    if name == "arrival time of day":
        return "scheduled arrival at %02d:%02d" % (
            int(row["arrival_minute"]) // 60, int(row["arrival_minute"]) % 60,
        )
    return plain_phrase(name, row[name], train_medians)


def plain_phrase(feature: str, value, train_medians: dict | None = None) -> str:
    """Short, non-causal wording for a feature value, shared by notebook and app."""
    medians = train_medians or {}
    if feature in CATEGORICAL_LABELS:
        return "%s: %s" % (CATEGORICAL_LABELS[feature], value)
    if feature == "SCHEDULED_TIME":
        cut = medians.get("SCHEDULED_TIME")
        if cut is None:
            return "a %d-minute scheduled block time" % int(value)
        return "a long scheduled block time" if value > cut else "a short scheduled block time"
    if feature == "DISTANCE":
        cut = medians.get("DISTANCE")
        if cut is None:
            return "a %d-mile route" % int(value)
        return "a long route" if value > cut else "a short route"
    if feature == "MONTH":
        return "month %d" % int(value)
    if feature == "DAY":
        return "day %d of the month" % int(value)
    if feature == "DAY_OF_WEEK":
        names = {1: "Monday", 2: "Tuesday", 3: "Wednesday", 4: "Thursday", 5: "Friday", 6: "Saturday", 7: "Sunday"}
        return names.get(int(value), "weekday %s" % value)
    if feature == "is_weekend_flight":
        return "a weekend flight" if value == 1 else "a weekday flight"
    if feature == "day_of_year":
        return "day %d of the year" % int(value)
    if feature == "dep_hour":
        return "departure hour %02d:00" % int(value)
    if feature == "dep_minute":
        return "departure at %02d:%02d" % (int(value) // 60, int(value) % 60)
    if feature == "arrival_minute":
        return "arrival at %02d:%02d" % (int(value) // 60, int(value) % 60)
    if feature == "SCHEDULED_DEPARTURE":
        return "scheduled departure %04d" % int(value)
    if feature == "SCHEDULED_ARRIVAL":
        return "scheduled arrival %04d" % int(value)
    return feature.replace("_", " ")


def mean_abs_ranking(result: dict, original_feature_cols: list[str]) -> pd.DataFrame:
    """Global importance table, sorted by mean absolute SHAP value (log-odds)."""
    values = np.abs(result["shap_by_feature"])
    return (
        pd.DataFrame({
            "feature": original_feature_cols,
            "mean_abs_shap": values.mean(axis=0),
        })
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
