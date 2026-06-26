"""
src/train_model.py
==================
Model training layer for the ISRO Urban Heat Mitigation pipeline.

Extracted and generalised from:
  - notebooks/04_ml_model.ipynb      (single-feature RF)
  - notebooks/05_building_density_feature.ipynb  (two-feature RF)

Public API
----------
get_model(model_type, **kwargs)  -> estimator
train_model(model, X, y)         -> fitted estimator
evaluate_model(model, X, y)      -> dict
save_model(model, path)
load_model(path)                  -> estimator
"""

from __future__ import annotations

import logging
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
from sklearn.model_selection import train_test_split

from src.config import (
    COL_BUILDING_AREA_RATIO,
    COL_BUILDING_COUNT,
    COL_BUILDING_DENSITY,
    COL_MAX_BUILDING_AREA,
    COL_MEAN_BUILDING_AREA,
    COL_NEAREST_BUILDING_DIST,
    COL_NDVI,
    COL_TEMP,
    COL_TOTAL_BUILDING_AREA,
    FEATURE_COLUMNS,
    MODEL_FILE,
    RF_N_ESTIMATORS,
    RF_RANDOM_STATE,
    TARGET_COLUMN,
    TRAIN_TEST_SPLIT,
)

logger = logging.getLogger("isro_pipeline")

# Registry of supported model types – extend here for future models
_MODEL_REGISTRY: dict[str, type] = {
    "random_forest": RandomForestRegressor,
    "extra_trees": ExtraTreesRegressor,
    "gradient_boosting": GradientBoostingRegressor,
}


# ── Public API ─────────────────────────────────────────────────────────────────


def get_model(
    model_type: str = "random_forest",
    n_estimators: int = RF_N_ESTIMATORS,
    random_state: int = RF_RANDOM_STATE,
    **kwargs: Any,
) -> RandomForestRegressor | GradientBoostingRegressor:
    """
    Factory function that returns an **unfitted** scikit-learn regressor.

    Supports future model expansion via ``_MODEL_REGISTRY``.

    Args:
        model_type:    Key from ``_MODEL_REGISTRY``.
                       Currently: ``"random_forest"`` (default),
                       ``"gradient_boosting"``.
        n_estimators:  Number of trees (default from ``config.py``).
        random_state:  RNG seed for reproducibility.
        **kwargs:      Any additional keyword arguments forwarded to the
                       estimator constructor.

    Returns:
        Unfitted scikit-learn regressor instance.

    Raises:
        ValueError: If *model_type* is not in ``_MODEL_REGISTRY``.
    """
    if model_type not in _MODEL_REGISTRY:
        available = list(_MODEL_REGISTRY.keys())
        raise ValueError(
            f"Unknown model_type '{model_type}'. "
            f"Available: {available}"
        )

    cls = _MODEL_REGISTRY[model_type]
    model = cls(
        n_estimators=n_estimators,
        random_state=random_state,
        **kwargs,
    )
    logger.debug(
        "Model created: %s  (n_estimators=%d, random_state=%d)",
        cls.__name__,
        n_estimators,
        random_state,
    )
    return model


def train_model(
    model: Any,
    heat_gdf: "gpd.GeoDataFrame",  # noqa: F821
    feature_cols: list[str] = FEATURE_COLUMNS,
    target_col: str = TARGET_COLUMN,
    test_size: float = TRAIN_TEST_SPLIT,
) -> tuple[Any, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Fit *model* on the feature matrix derived from *heat_gdf*.

    Automatically uses every column listed in ``FEATURE_COLUMNS`` (from
    ``config.py``) that is actually present in *heat_gdf*.  This means
    the model will seamlessly pick up new features added by the feature
    engineering pipeline without requiring changes here.

    Args:
        model:        Unfitted estimator (from :func:`get_model`).
        heat_gdf:     Fully-featured GeoDataFrame from feature engineering.
        feature_cols: List of candidate feature column names.  Columns that
                      are absent from *heat_gdf* are skipped with a warning.
        target_col:   Target column name (default ``"Temperature"``).
        test_size:    Fraction of data held out for evaluation.

    Returns:
        Tuple of ``(fitted_model, X_train, X_test, y_train, y_test)``.

    Raises:
        KeyError: If *target_col* is missing from *heat_gdf*.
        ValueError: If no valid feature columns remain after filtering.
    """
    # ── Auto-detect available feature columns ──────────────────────────────────
    available: list[str] = []
    skipped: list[str] = []
    for col in feature_cols:
        if col in heat_gdf.columns:
            available.append(col)
        else:
            skipped.append(col)

    if skipped:
        logger.warning(
            "Skipping %d feature column(s) not present in GeoDataFrame: %s",
            len(skipped),
            skipped,
        )
    if not available:
        raise ValueError(
            "No valid feature columns found in GeoDataFrame. "
            f"Requested: {feature_cols}"
        )
    if target_col not in heat_gdf.columns:
        raise KeyError(f"Target column '{target_col}' not found in GeoDataFrame.")

    X: pd.DataFrame = heat_gdf[available].copy()
    y: pd.Series = heat_gdf[target_col].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=RF_RANDOM_STATE
    )

    logger.info(
        "Training %s on %d samples  |  %d features: %s  |  target: %s",
        type(model).__name__,
        len(X_train),
        len(available),
        available,
        target_col,
    )

    model.fit(X_train, y_train)

    logger.info(
        "Training complete  |  train size=%d  test size=%d",
        len(X_train),
        len(X_test),
    )
    return model, X_train, X_test, y_train, y_test


def evaluate_model(
    model: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, Any]:
    """
    Compute regression metrics and feature importances.

    Metrics computed:
    - R² (coefficient of determination)
    - MAE (mean absolute error)
    - RMSE (root mean squared error)
    - Feature importances (if model exposes ``feature_importances_``)

    Args:
        model:  Fitted estimator.
        X_test: Test feature matrix.
        y_test: True target values.

    Returns:
        Dictionary with keys ``r2``, ``mae``, ``rmse``,
        ``n_test_samples``, and optionally ``feature_importance``.
    """
    preds: np.ndarray = model.predict(X_test)

    r2 = float(r2_score(y_test, preds))
    mae = float(mean_absolute_error(y_test, preds))
    rmse = float(np.sqrt(mean_squared_error(y_test, preds)))

    results: dict[str, Any] = {
        "r2": round(r2, 6),
        "mae": round(mae, 6),
        "rmse": round(rmse, 6),
        "n_test_samples": int(len(y_test)),
        "model_type": type(model).__name__,
    }

    # Feature importance (RF, GBT, etc.)
    if hasattr(model, "feature_importances_"):
        importance_df = pd.DataFrame(
            {
                "feature": X_test.columns.tolist(),
                "importance": model.feature_importances_,
            }
        ).sort_values("importance", ascending=False)
        results["feature_importance"] = importance_df.to_dict(orient="records")

    logger.info(
        "Evaluation  |  R²=%.4f  MAE=%.4f °C  RMSE=%.4f °C  (n=%d)",
        r2,
        mae,
        rmse,
        len(y_test),
    )

    if hasattr(model, "feature_importances_"):
        for row in results["feature_importance"]:
            logger.info(
                "  Feature importance  |  %-20s %.4f",
                row["feature"],
                row["importance"],
            )

    return results


def save_model(model: Any, path: Path = MODEL_FILE) -> None:
    """
    Persist a fitted model to disk using :mod:`joblib`.

    Args:
        model: Fitted scikit-learn estimator.
        path:  Destination path (default ``outputs/models/random_forest_model.pkl``).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    logger.info("Model saved → %s", path)


def load_model(path: Path = MODEL_FILE) -> Any:
    """
    Load a previously serialised model from disk.

    Args:
        path: Path to a ``.pkl`` file created by :func:`save_model`.

    Returns:
        Fitted scikit-learn estimator.

    Raises:
        FileNotFoundError: If *path* does not exist.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"No model found at {path}. Run with --train first."
        )
    model = joblib.load(path)
    logger.info("Model loaded ← %s  (%s)", path, type(model).__name__)
    return model
