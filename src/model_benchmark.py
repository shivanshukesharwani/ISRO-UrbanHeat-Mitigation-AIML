"""
src/model_benchmark.py
======================
Model benchmarking layer for the ISRO Urban Heat Mitigation pipeline.

Benchmarks 4 regression algorithms on the same train/test split:
  1. Random Forest         (RandomizedSearchCV tuning)
  2. Extra Trees Regressor (default good params)
  3. Gradient Boosting     (default good params)
  4. XGBoost Regressor     (RandomizedSearchCV tuning)

All models use identical:
  - Feature set (from config.FEATURE_COLUMNS)
  - Train / test split (same random_state)
  - Evaluation metrics: R², MAE, RMSE
  - Timing: training time + prediction time

Public API
----------
run_benchmark(heat_gdf)              -> (pd.DataFrame, best_model, results_list)
save_benchmark_outputs(...)          -> None
update_eval_report_with_benchmark(report, results_df, best_model_name) -> dict
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV, train_test_split

from src.config import (
    BEST_MODEL_FILE,
    ET_IMPORTANCE_FILE,
    FEATURE_COLUMNS,
    MODEL_COMPARISON_FILE,
    RF_IMPORTANCE_FILE,
    RF_N_ESTIMATORS,
    RF_RANDOM_STATE,
    TARGET_COLUMN,
    TRAIN_TEST_SPLIT,
    XGB_IMPORTANCE_FILE,
)
from src.utils import save_csv, save_json

logger = logging.getLogger("isro_pipeline")

# ── Hyperparameter search spaces ───────────────────────────────────────────────

# RandomForest search space
RF_PARAMS: dict = {
    "n_estimators": [100, 200, 300, 400],
    "max_depth": [None, 10, 20, 30, 40],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
    "max_features": ["sqrt", "log2", 0.5, 0.7],
}

# GradientBoosting search space (scikit-learn GBR valid parameters only)
GB_PARAMS: dict = {
    "n_estimators": [100, 200, 300, 400],
    "learning_rate": [0.01, 0.05, 0.1, 0.15, 0.2],
    "max_depth": [3, 4, 5, 6, 7],
    "subsample": [0.6, 0.7, 0.8, 0.9, 1.0],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
}

# ExtraTrees search space
ET_PARAMS: dict = {
    "n_estimators": [100, 200, 300, 400],
    "max_depth": [None, 10, 20, 30],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
    "max_features": ["sqrt", "log2", 0.5, 0.7],
}

# XGBoost search space (xgboost-specific parameters)
XGB_PARAMS: dict = {
    "n_estimators": [100, 200, 300, 400],
    "learning_rate": [0.01, 0.05, 0.1, 0.15, 0.2],
    "max_depth": [3, 4, 5, 6, 7, 9],
    "subsample": [0.6, 0.7, 0.8, 0.9, 1.0],
    "colsample_bytree": [0.6, 0.7, 0.8, 0.9, 1.0],
    "reg_alpha": [0, 0.01, 0.1],
    "reg_lambda": [1, 1.5, 2],
}

# Keep legacy aliases for internal fixed-config constructors
_RF_PARAM_DIST = RF_PARAMS
_XGB_PARAM_DIST = XGB_PARAMS

# Extra Trees: well-known performant fixed config (used when tuned=False)
_ET_FIXED_PARAMS: dict = {
    "n_estimators": 300,
    "min_samples_split": 2,
    "min_samples_leaf": 1,
    "max_features": "sqrt",
    "random_state": RF_RANDOM_STATE,
    "n_jobs": -1,
}

# Gradient Boosting: sensible fixed config (scikit-learn GBT can't parallelise)
_GBT_PARAMS: dict = {
    "n_estimators": 300,
    "learning_rate": 0.1,
    "max_depth": 5,
    "subsample": 0.8,
    "min_samples_split": 5,
    "random_state": RF_RANDOM_STATE,
}

# Map estimator class names → their own search spaces
_ESTIMATOR_PARAM_MAP: dict[str, dict] = {
    "RandomForestRegressor": RF_PARAMS,
    "GradientBoostingRegressor": GB_PARAMS,
    "ExtraTreesRegressor": ET_PARAMS,
    "XGBRegressor": XGB_PARAMS,
}


# ── Public API ─────────────────────────────────────────────────────────────────


def run_benchmark(
    heat_gdf: "gpd.GeoDataFrame",  # noqa: F821
    feature_cols: list[str] = FEATURE_COLUMNS,
    target_col: str = TARGET_COLUMN,
    test_size: float = TRAIN_TEST_SPLIT,
    n_iter_search: int = 15,
    cv_folds: int = 3,
) -> tuple[pd.DataFrame, Any, list[dict]]:
    """
    Benchmark four regression models on the same train/test split.

    The split is created ONCE so every model sees identical data — ensuring a
    fair apples-to-apples comparison.  Random Forest and XGBoost are further
    tuned with :class:`~sklearn.model_selection.RandomizedSearchCV`.

    Args:
        heat_gdf:      Fully-featured GeoDataFrame (from feature engineering).
        feature_cols:  Feature column names (auto-filters to those present).
        target_col:    Target column (default Temperature).
        test_size:     Held-out fraction for evaluation.
        n_iter_search: Number of parameter combinations to try in random search.
        cv_folds:      Cross-validation folds during tuning.

    Returns:
        Tuple of:
          - results_df : DataFrame sorted by R² (best first)
          - best_model : Fitted estimator with the highest R²
          - results_list: Raw list of per-model result dicts (includes importances)
    """
    # ── Build feature matrix ───────────────────────────────────────────────────
    available = [c for c in feature_cols if c in heat_gdf.columns]
    skipped = [c for c in feature_cols if c not in heat_gdf.columns]
    if skipped:
        logger.warning("Benchmark: skipping missing columns: %s", skipped)
    if not available:
        raise ValueError("No valid feature columns for benchmark.")

    X: pd.DataFrame = heat_gdf[available].copy()
    y: pd.Series = heat_gdf[target_col].copy()

    # ── Single shared split ────────────────────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=RF_RANDOM_STATE
    )
    logger.info(
        "Benchmark split: %d train / %d test | %d features",
        len(X_train), len(X_test), len(available),
    )

    # ── Define models to benchmark ─────────────────────────────────────────────
    xgb_model, xgb_tuned = _build_xgb(RF_RANDOM_STATE)

    model_configs: list[dict] = [
        {
            "name": "RandomForest",
            "tuned": True,
            "model": RandomForestRegressor(random_state=RF_RANDOM_STATE, n_jobs=-1),
        },
        {
            "name": "ExtraTrees",
            "tuned": True,
            "model": ExtraTreesRegressor(random_state=RF_RANDOM_STATE, n_jobs=-1),
        },
        {
            "name": "GradientBoosting",
            "tuned": True,
            "model": GradientBoostingRegressor(random_state=RF_RANDOM_STATE),
        },
        {
            "name": "XGBoost",
            "tuned": xgb_tuned,
            "model": xgb_model,
        },
    ]

    results_list: list[dict] = []

    for cfg in model_configs:
        name: str = cfg["name"]
        logger.info("-" * 50)
        logger.info("Benchmarking: %s …", name)

        model, train_sec, best_params = _fit_model(
            cfg["model"],
            X_train, y_train,
            n_iter=n_iter_search,
            cv=cv_folds,
            tuned=cfg["tuned"],
        )

        # Prediction timing
        t_pred = time.perf_counter()
        preds = model.predict(X_test)
        predict_sec = time.perf_counter() - t_pred

        # Metrics
        r2 = float(r2_score(y_test, preds))
        mae = float(mean_absolute_error(y_test, preds))
        rmse = float(np.sqrt(mean_squared_error(y_test, preds)))

        # Feature importance
        importance_df: pd.DataFrame | None = None
        if hasattr(model, "feature_importances_"):
            importance_df = pd.DataFrame(
                {
                    "feature": available,
                    "importance": model.feature_importances_,
                }
            ).sort_values("importance", ascending=False)

        logger.info(
            "  %s | R²=%.4f | MAE=%.4f °C | RMSE=%.4f °C | train=%.1f s | predict=%.3f s",
            name, r2, mae, rmse, train_sec, predict_sec,
        )
        if best_params:
            logger.info("  Best params: %s", best_params)
        if importance_df is not None:
            for _, row in importance_df.head(5).iterrows():
                logger.info("    %-30s %.4f", row["feature"], row["importance"])

        results_list.append(
            {
                "model_name": name,
                "r2": round(r2, 6),
                "mae": round(mae, 6),
                "rmse": round(rmse, 6),
                "train_time_s": round(train_sec, 2),
                "predict_time_s": round(predict_sec, 4),
                "tuned": cfg["tuned"],
                "best_params": best_params or {},
                "importance_df": importance_df,
                "fitted_model": model,
            }
        )

    # ── Sort by R² ─────────────────────────────────────────────────────────────
    results_list.sort(key=lambda x: x["r2"], reverse=True)

    results_df = pd.DataFrame(
        [
            {
                "model": r["model_name"],
                "r2": r["r2"],
                "mae": r["mae"],
                "rmse": r["rmse"],
                "train_time_s": r["train_time_s"],
                "predict_time_s": r["predict_time_s"],
                "tuned": r["tuned"],
            }
            for r in results_list
        ]
    )

    best_result = results_list[0]
    best_model = best_result["fitted_model"]

    logger.info("=" * 50)
    logger.info(
        "BENCHMARK WINNER: %s  R²=%.4f  MAE=%.4f  RMSE=%.4f",
        best_result["model_name"],
        best_result["r2"],
        best_result["mae"],
        best_result["rmse"],
    )
    logger.info("=" * 50)

    return results_df, best_model, results_list


def save_benchmark_outputs(
    results_df: pd.DataFrame,
    results_list: list[dict],
) -> None:
    """
    Persist all benchmark artefacts to ``outputs/reports/``:

    - ``model_comparison.csv``
    - ``random_forest_importance.csv``
    - ``extra_trees_importance.csv``
    - ``xgboost_importance.csv``

    Args:
        results_df:   Benchmark summary DataFrame (sorted by R²).
        results_list: Raw per-model dicts from :func:`run_benchmark`.
    """
    # Model comparison table
    save_csv(results_df.drop(columns=["tuned"], errors="ignore"),
             MODEL_COMPARISON_FILE, logger=logger)

    # Per-model feature importance CSVs
    importance_map: dict[str, Path] = {
        "RandomForest": RF_IMPORTANCE_FILE,
        "ExtraTrees": ET_IMPORTANCE_FILE,
        "XGBoost": XGB_IMPORTANCE_FILE,
    }

    for result in results_list:
        name = result["model_name"]
        imp_df = result.get("importance_df")
        if imp_df is not None and name in importance_map:
            save_csv(imp_df, importance_map[name], logger=logger)


def save_best_model(best_model: Any, path: Path = BEST_MODEL_FILE) -> None:
    """
    Persist the winning model to ``outputs/models/best_model.pkl``.

    Args:
        best_model: Fitted scikit-learn / XGBoost estimator.
        path:       Destination path.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, path)
    logger.info("Best model saved → %s  (%s)", path, type(best_model).__name__)


def update_eval_report_with_benchmark(
    report: dict,
    results_df: pd.DataFrame,
    best_model_name: str,
) -> dict:
    """
    Inject benchmark results into the existing evaluation report dict.

    Adds ``best_model``, ``best_r2``, and ``comparison_results`` keys.

    Args:
        report:          Existing evaluation report from training pipeline.
        results_df:      Benchmark summary DataFrame.
        best_model_name: Name of the winning model.

    Returns:
        Updated report dict.
    """
    report = dict(report)  # shallow copy

    best_row = results_df[results_df["model"] == best_model_name].iloc[0]
    report["best_model"] = best_model_name
    report["best_r2"] = float(best_row["r2"])
    report["comparison_results"] = results_df.to_dict(orient="records")

    logger.info(
        "Evaluation report updated: best_model=%s  best_r2=%.4f",
        best_model_name, float(best_row["r2"]),
    )
    return report


# ── Private helpers ────────────────────────────────────────────────────────────


def _build_xgb(random_state: int) -> tuple[Any, bool]:
    """
    Construct an XGBRegressor, falling back gracefully if not installed.

    Returns:
        (estimator, tuned) — tuned=True when XGBoost is available so that
        RandomizedSearchCV will be used with XGB_PARAMS; tuned=False for the
        GradientBoosting fallback so that GB_PARAMS is used instead.
    """
    try:
        from xgboost import XGBRegressor  # type: ignore
        return XGBRegressor(
            random_state=random_state,
            n_jobs=-1,
            tree_method="hist",   # fast histogram method
            verbosity=0,
        ), True
    except ImportError:
        logger.warning("xgboost not installed — replacing with GradientBoosting.")
        return GradientBoostingRegressor(random_state=random_state), True


def _fit_model(
    model: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_iter: int,
    cv: int,
    tuned: bool,
) -> tuple[Any, float, dict | None]:
    """
    Fit a model, optionally wrapping it in RandomizedSearchCV.

    The correct parameter grid is selected automatically by inspecting the
    estimator's class name, ensuring that no estimator receives hyperparameters
    that belong to a different algorithm.

    Returns:
        (fitted_model, elapsed_seconds, best_params_or_None)
    """
    estimator_class = type(model).__name__
    param_dist: dict | None = _ESTIMATOR_PARAM_MAP.get(estimator_class) if tuned else None

    if tuned and param_dist:
        search = RandomizedSearchCV(
            model,
            param_distributions=param_dist,
            n_iter=n_iter,
            scoring="r2",
            cv=cv,
            random_state=RF_RANDOM_STATE,
            n_jobs=-1,
            verbose=0,
            refit=True,
        )
        t0 = time.perf_counter()
        search.fit(X_train, y_train)
        elapsed = time.perf_counter() - t0
        return search.best_estimator_, elapsed, search.best_params_
    else:
        t0 = time.perf_counter()
        model.fit(X_train, y_train)
        elapsed = time.perf_counter() - t0
        return model, elapsed, None
