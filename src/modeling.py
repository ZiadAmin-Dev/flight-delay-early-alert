"""Phase 5 modelling helpers: CV evaluation, search spaces, complexity, day groups.

Everything here works on training rows only. The test split is loaded by
`load_model_data` for its row count, but no function in this module fits or
scores on test rows - that is reserved for Phase 6 (Decision #28).

Decisions referenced: #3 (split), #5 (model set), #20 (day-grouped check),
#26 (V7 features), #28 (three-number reporting).
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    GroupKFold,
    ParameterSampler,
    StratifiedKFold,
    cross_validate,
)
from xgboost import XGBClassifier

from src.config import MODEL_SAMPLE, RANDOM_STATE, SPLIT_PATH
from src.features import (
    FEATURE_SETS,
    FINAL_FEATURE_SET,
    add_engineered_features,
    date_group,
    get_xy,
)
from src.pipeline import build_model_pipeline

SCORING = {"f1": "f1", "roc_auc": "roc_auc", "pr_auc": "average_precision"}

# Search budget approved in Phase 5 (Decision #24): the search runs one candidate and one
# fold per job so it can be resumed on a single core, so the budgets stay modest.
N_ITER = {"LogisticRegression": 20, "RandomForest": 6, "XGBoost": 10}


def load_frame() -> pd.DataFrame:
    """Load the modelling sample with engineered features added."""
    df = pd.read_csv(MODEL_SAMPLE)
    return add_engineered_features(df)


def load_model_data(feature_set: str = FINAL_FEATURE_SET) -> tuple[pd.DataFrame, pd.Series, pd.Series, dict]:
    """Load the sample, apply a feature set, and keep the saved split.

    Returns (X_train, y_train, groups, meta) where `groups` is the calendar day of each
    training row, used by the day-grouped check (Decision #20).
    """
    df = load_frame()
    numeric, categorical = FEATURE_SETS[feature_set]

    split = pd.read_csv(SPLIT_PATH)
    train_idx = split.loc[split["split"] == "train", "row_index"].to_numpy()
    test_idx = split.loc[split["split"] == "test", "row_index"].to_numpy()
    if len(train_idx) + len(test_idx) != len(df):
        raise ValueError("saved split does not cover the modelling sample")

    X_train, y_train = get_xy(df.loc[train_idx], numeric, categorical)
    groups = date_group(df.loc[train_idx]).reset_index(drop=True)
    meta = {
        "n_train": int(len(train_idx)),
        "n_test": int(len(test_idx)),
        "n_features": len(numeric) + len(categorical),
        "n_days": int(groups.nunique()),
    }
    return X_train, y_train, groups, meta


def make_cv(n_splits: int = 5) -> StratifiedKFold:
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)


def make_estimator(name: str, params: dict | None = None):
    """Return a fresh estimator for `name` (library defaults or Phase 5 tuned params)."""
    params = dict(params or {})
    if name == "DummyClassifier":
        return DummyClassifier(strategy=params.pop("strategy", "prior"), random_state=RANDOM_STATE)
    if name == "LogisticRegression":
        return LogisticRegression(max_iter=1000, random_state=RANDOM_STATE, **params)
    if name == "RandomForest":
        return RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1, **params)
    if name == "XGBoost":
        return XGBClassifier(
            tree_method="hist",
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=1,
            **params,
        )
    raise ValueError(f"unknown model: {name}")


def build_pipeline(name: str, params: dict | None = None, feature_set: str = FINAL_FEATURE_SET):
    numeric, categorical = FEATURE_SETS[feature_set]
    return build_model_pipeline(
        make_estimator(name, params),
        numeric,
        categorical,
        scale_numeric=(name == "LogisticRegression"),
    )


def describe_complexity(name: str, fitted_pipeline) -> dict:
    """Summarise model size in the terms that make sense for each family."""
    model = fitted_pipeline.named_steps["model"]
    if name == "LogisticRegression":
        coefs = model.coef_.ravel()
        return {
            "n_coefficients": int(coefs.size),
            "n_nonzero_coefficients": int((np.abs(coefs) > 1e-8).sum()),
        }
    if name == "RandomForest":
        depths = [tree.get_depth() for tree in model.estimators_]
        return {
            "n_trees": int(model.n_estimators),
            "max_depth_param": None if model.max_depth is None else int(model.max_depth),
            "mean_tree_depth": round(float(np.mean(depths)), 3),
            "total_leaves": int(sum(tree.get_n_leaves() for tree in model.estimators_)),
        }
    if name == "XGBoost":
        booster = model.get_booster()
        frame = booster.trees_to_dataframe()
        return {
            "n_boosting_rounds": int(booster.num_boosted_rounds()),
            "max_depth_param": None if model.max_depth is None else int(model.max_depth),
            "observed_tree_depth": _max_xgb_tree_depth(frame),
            "total_nodes": int(len(frame)),
            "total_leaves": int((frame["Feature"] == "Leaf").sum()),
        }
    if name == "DummyClassifier":
        return {"strategy": model.strategy}
    return {}


def _max_xgb_tree_depth(frame: pd.DataFrame) -> int:
    """Longest root-to-leaf path over the boosted trees in a `trees_to_dataframe` frame."""
    deepest = 0
    for tree_id, tree in frame.groupby("Tree", sort=False):
        root = f"{tree_id}-0"
        depth = {root: 0}
        stack = [root]
        while stack:
            node = stack.pop()
            children = tree.loc[tree["ID"] == node, ["Yes", "No"]].to_numpy().ravel()
            for child in children:
                if isinstance(child, str) and child not in depth:
                    depth[child] = depth[node] + 1
                    deepest = max(deepest, depth[child])
                    stack.append(child)
    return int(deepest)


def fold_scores(name: str, pipeline, X_tr, y_tr, X_va, y_va) -> dict:
    """Fit one pipeline on one fold and score it. Returns a flat dict."""
    started = time.time()
    pipeline.fit(X_tr, y_tr)
    fit_time = time.time() - started
    scores = pipeline.predict_proba(X_va)[:, 1]
    pred = (scores >= 0.5).astype(int)
    from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

    return {
        "f1": float(f1_score(y_va, pred)),
        "roc_auc": float(roc_auc_score(y_va, scores)),
        "pr_auc": float(average_precision_score(y_va, scores)),
        "fit_time_s": float(fit_time),
        "complexity": str(describe_complexity(name, pipeline)),
    }


def evaluate_cv(
    name: str,
    pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    cv,
    *,
    groups: pd.Series | None = None,
    config: str = "default",
    stage: str = "baseline",
) -> dict:
    """Cross-validate one pipeline and return a flat result row (used for spot checks)."""
    started = time.time()
    kwargs = dict(cv=cv, scoring=SCORING, n_jobs=1, return_estimator=True)
    if groups is not None:
        kwargs["groups"] = groups
    scores = cross_validate(pipeline, X, y, **kwargs)
    elapsed = time.time() - started
    return {
        "stage": stage,
        "model": name,
        "config": config,
        "cv_scheme": "GroupKFold(day)" if groups is not None else "StratifiedKFold",
        "n_folds": int(len(scores["fit_time"])),
        "f1_mean": float(np.mean(scores["test_f1"])),
        "f1_std": float(np.std(scores["test_f1"])),
        "roc_auc_mean": float(np.mean(scores["test_roc_auc"])),
        "roc_auc_std": float(np.std(scores["test_roc_auc"])),
        "pr_auc_mean": float(np.mean(scores["test_pr_auc"])),
        "pr_auc_std": float(np.std(scores["test_pr_auc"])),
        "fit_time_mean_s": float(np.mean(scores["fit_time"])),
        "total_cv_s": float(elapsed),
        "search_seconds": np.nan,
        "search_best_params": "",
        "complexity": str(describe_complexity(name, scores["estimator"][-1])),
    }


def param_grid(name: str, neg_pos_ratio: float | None = None) -> dict:
    """Search space for one model. Keys use the pipeline prefix `model__`."""
    if name == "LogisticRegression":
        return {
            "model__C": np.logspace(-3, 2, 200),
            "model__class_weight": [None, "balanced"],
        }
    if name == "RandomForest":
        # Trimmed for a single-core run (Decision #24). `max_depth=None` together with
        # `max_features=None` scans all encoded columns at every split and grows trees to
        # full depth, which is the expensive corner of Random Forest for no known gain here.
        return {
            "model__n_estimators": [150, 300],
            "model__max_depth": [10, 20, 30],
            "model__min_samples_leaf": [1, 2, 5, 10],
            "model__max_features": ["sqrt"],
            "model__class_weight": [None, "balanced"],
        }
    if name == "XGBoost":
        if neg_pos_ratio is None:
            raise ValueError("XGBoost grid needs the training negative/positive ratio")
        return {
            "model__n_estimators": [200, 400, 600],
            "model__learning_rate": [0.05, 0.1, 0.2],
            "model__max_depth": [3, 5, 7],
            "model__min_child_weight": [1, 5, 10],
            "model__subsample": [0.8, 1.0],
            "model__colsample_bytree": [0.8, 1.0],
            "model__scale_pos_weight": [1, round(neg_pos_ratio, 2), 3],
            "model__reg_lambda": [1, 5],
        }
    raise ValueError(f"no search space for {name}")


def sample_param_combos(name: str, n_iter: int, *, neg_pos_ratio: float | None = None) -> list[dict]:
    """Draw `n_iter` candidate parameter sets with the project seed.

    This is the same draw `RandomizedSearchCV` makes; the candidates are expanded into
    one job per candidate and fold so the search can be resumed (Decision #24).
    """
    sampler = ParameterSampler(
        param_grid(name, neg_pos_ratio), n_iter=n_iter, random_state=RANDOM_STATE
    )
    combos = []
    for draw in sampler:
        combos.append({k.replace("model__", ""): (v.item() if hasattr(v, "item") else v) for k, v in draw.items()})
    return combos


def grouped_fold_report(X: pd.DataFrame, y: pd.Series, groups: pd.Series, n_splits: int = 5) -> pd.DataFrame:
    """Per-fold sizes and class balance under day-grouped CV, to check the fold construction."""
    cv = GroupKFold(n_splits=n_splits)
    rows = []
    for fold, (train_idx, valid_idx) in enumerate(cv.split(X, y, groups=groups)):
        rows.append(
            {
                "fold": fold,
                "train_rows": int(len(train_idx)),
                "valid_rows": int(len(valid_idx)),
                "valid_delay_rate": round(float(y.iloc[valid_idx].mean()), 4),
                "days_shared_train_valid": int(
                    len(set(groups.iloc[train_idx]) & set(groups.iloc[valid_idx]))
                ),
            }
        )
    return pd.DataFrame(rows)
