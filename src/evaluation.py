"""
src/evaluation.py
=================
Standalone evaluation and reporting module.

Computes and persists:
  - R², MAE, RMSE regression metrics
  - Feature importance table
  - Dataset summary statistics
  - Full evaluation report as JSON + CSV

Public API
----------
compute_metrics(model, X_test, y_test)  -> dict
compute_feature_importance(model, feature_cols) -> pd.DataFrame
compute_dataset_summary(heat_gdf)       -> dict
generate_evaluation_report(...)         -> dict
save_evaluation_report(report, path)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import geopandas as gpd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.config import (
    COL_BUILDING_COUNT,
    COL_COOLING_TEMP,
    COL_HEAT_LEVEL,
    COL_NDVI,
    COL_TEMP,
    EVAL_REPORT_FILE,
    FEATURE_COLUMNS,
    FEATURE_IMPORTANCE_FILE,
    TARGET_COLUMN,
)
from src.utils import save_csv, save_json

logger = logging.getLogger("isro_pipeline")


# ── Public API ─────────────────────────────────────────────────────────────────


def compute_metrics(
    model: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, float]:
    """
    Compute standard regression metrics on held-out test data.

    Args:
        model:  Fitted scikit-learn regressor.
        X_test: Test feature matrix.
        y_test: True target values.

    Returns:
        Dictionary with keys: ``r2``, ``mae``, ``rmse``, ``n_test_samples``.
    """
    preds: np.ndarray = model.predict(X_test)

    metrics = {
        "r2": round(float(r2_score(y_test, preds)), 6),
        "mae": round(float(mean_absolute_error(y_test, preds)), 6),
        "rmse": round(float(np.sqrt(mean_squared_error(y_test, preds))), 6),
        "n_test_samples": int(len(y_test)),
    }

    logger.info(
        "Metrics  |  R²=%.4f  |  MAE=%.4f °C  |  RMSE=%.4f °C  |  n=%d",
        metrics["r2"],
        metrics["mae"],
        metrics["rmse"],
        metrics["n_test_samples"],
    )
    return metrics


def compute_feature_importance(
    model: Any,
    feature_cols: list[str] = FEATURE_COLUMNS,
) -> pd.DataFrame:
    """
    Extract and rank feature importances from a tree-based model.

    Args:
        model:        Fitted estimator with ``feature_importances_`` attribute.
        feature_cols: Names corresponding to the columns used during training.

    Returns:
        DataFrame with columns ``feature`` and ``importance``,
        sorted descending by importance.

    Raises:
        AttributeError: If the model does not expose ``feature_importances_``.
    """
    if not hasattr(model, "feature_importances_"):
        raise AttributeError(
            f"{type(model).__name__} does not expose feature_importances_. "
            "Only tree-based models support this."
        )

    importance_df = (
        pd.DataFrame(
            {
                "feature": feature_cols,
                "importance": model.feature_importances_,
            }
        )
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )

    for _, row in importance_df.iterrows():
        logger.info(
            "  Feature: %-20s  Importance: %.4f",
            row["feature"],
            row["importance"],
        )

    return importance_df


def compute_dataset_summary(heat_gdf: gpd.GeoDataFrame) -> dict[str, Any]:
    """
    Generate descriptive statistics and value counts for the engineered dataset.

    Covers: temperature range, NDVI stats, building count stats,
    heat level distribution, and cooling reduction stats.

    Args:
        heat_gdf: Fully-engineered GeoDataFrame from feature engineering.

    Returns:
        Nested dictionary suitable for JSON serialisation.
    """
    summary: dict[str, Any] = {
        "total_points": int(len(heat_gdf)),
        "temperature": _series_stats(heat_gdf[COL_TEMP]),
        "ndvi": _series_stats(heat_gdf[COL_NDVI]),
    }

    if COL_BUILDING_COUNT in heat_gdf.columns:
        summary["building_count"] = _series_stats(heat_gdf[COL_BUILDING_COUNT])

    if COL_HEAT_LEVEL in heat_gdf.columns:
        summary["heat_level_distribution"] = (
            heat_gdf[COL_HEAT_LEVEL].value_counts().to_dict()
        )

    if COL_COOLING_TEMP in heat_gdf.columns:
        reduction = heat_gdf[COL_TEMP] - heat_gdf[COL_COOLING_TEMP]
        summary["cooling_reduction"] = {
            "mean_reduction_celsius": round(float(reduction.mean()), 4),
            "max_reduction_celsius": round(float(reduction.max()), 4),
            "min_reduction_celsius": round(float(reduction.min()), 4),
        }

    logger.debug("Dataset summary computed: %d top-level keys", len(summary))
    return summary


def generate_evaluation_report(
    model: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    heat_gdf: gpd.GeoDataFrame,
    feature_cols: list[str] = FEATURE_COLUMNS,
) -> dict[str, Any]:
    """
    Assemble a comprehensive evaluation report combining metrics,
    feature importances, and dataset summary.

    Args:
        model:        Fitted estimator.
        X_test:       Test feature matrix.
        y_test:       True target values.
        heat_gdf:     Fully-engineered GeoDataFrame.
        feature_cols: Feature column names used during training.

    Returns:
        Complete report dictionary.
    """
    report: dict[str, Any] = {
        "model_type": type(model).__name__,
        "metrics": compute_metrics(model, X_test, y_test),
        "dataset_summary": compute_dataset_summary(heat_gdf),
    }

    try:
        importance_df = compute_feature_importance(model, feature_cols)
        report["feature_importance"] = importance_df.to_dict(orient="records")
    except AttributeError as exc:
        logger.warning("Skipping feature importance: %s", exc)

    return report


def save_evaluation_report(
    report: dict[str, Any],
    json_path: Path = EVAL_REPORT_FILE,
    importance_csv_path: Path = FEATURE_IMPORTANCE_FILE,
) -> None:
    """
    Persist the evaluation report to disk.

    Saves:
    - Full report as JSON → *json_path*
    - Feature importance table as CSV → *importance_csv_path*

    Args:
        report:               Report dictionary from
                              :func:`generate_evaluation_report`.
        json_path:            Destination for the JSON report.
        importance_csv_path:  Destination for the importance CSV.
    """
    save_json(report, json_path, logger=logger)

    if "feature_importance" in report:
        importance_df = pd.DataFrame(report["feature_importance"])
        save_csv(importance_df, importance_csv_path, logger=logger)


# ── Private helpers ────────────────────────────────────────────────────────────


def _series_stats(series: pd.Series) -> dict[str, float]:
    """Return basic descriptive statistics for a numeric Series."""
    return {
        "min": round(float(series.min()), 4),
        "max": round(float(series.max()), 4),
        "mean": round(float(series.mean()), 4),
        "std": round(float(series.std()), 4),
        "median": round(float(series.median()), 4),
    }
