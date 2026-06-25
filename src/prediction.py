"""
src/prediction.py
=================
Prediction layer for the ISRO Urban Heat Mitigation pipeline.

Supports:
  - Single-point temperature prediction
  - Model-based cooling scenario prediction
  - Batch prediction over the full dataset
  - Export to CSV and GeoJSON

Public API
----------
predict_temperature(model, features_df)  -> np.ndarray
predict_cooling(model, heat_gdf)         -> gpd.GeoDataFrame
batch_prediction(model, heat_gdf)        -> gpd.GeoDataFrame
export_predictions(result_gdf, csv_path, geojson_path)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd

from src.config import (
    COL_BUILDING_COUNT,
    COL_COOLING_TEMP,
    COL_NDVI,
    COL_PREDICTED_TEMP,
    COL_TEMP,
    COOLING_NDVI_COEFFICIENT,
    FEATURE_COLUMNS,
    PREDICTIONS_FILE,
    REPORT_DIR,
)
from src.utils import save_csv

logger = logging.getLogger("isro_pipeline")


# ── Public API ─────────────────────────────────────────────────────────────────


def predict_temperature(
    model: Any,
    features_df: pd.DataFrame,
    feature_cols: list[str] = FEATURE_COLUMNS,
) -> np.ndarray:
    """
    Run inference on an arbitrary feature DataFrame.

    Validates that all required *feature_cols* are present before calling
    ``model.predict``.

    Args:
        model:        Fitted scikit-learn regressor.
        features_df:  DataFrame whose columns include *feature_cols*.
        feature_cols: Feature columns to extract (default from ``config.py``).

    Returns:
        1-D NumPy array of predicted temperatures (°C).

    Raises:
        KeyError: If any of *feature_cols* are missing from *features_df*.

    Example::

        preds = predict_temperature(model, pd.DataFrame({
            "NDVI": [0.25],
            "building_count": [12],
        }))
        # array([32.4])
    """
    missing = [c for c in feature_cols if c not in features_df.columns]
    if missing:
        raise KeyError(
            f"Missing feature columns: {missing}. "
            f"Required: {feature_cols}"
        )

    X = features_df[feature_cols]
    preds: np.ndarray = model.predict(X)

    logger.debug(
        "predict_temperature: %d sample(s)  |  pred range [%.2f – %.2f] °C",
        len(preds),
        preds.min(),
        preds.max(),
    )
    return preds


def predict_cooling(
    model: Any,
    heat_gdf: gpd.GeoDataFrame,
    ndvi_increase: float = 0.1,
    feature_cols: list[str] = FEATURE_COLUMNS,
) -> gpd.GeoDataFrame:
    """
    Estimate temperature after a hypothetical NDVI increase using the
    trained model (model-based cooling scenario).

    This is a proper model-based scenario analysis:
    for each point we increase its NDVI by *ndvi_increase* (clamped to ≤ 1),
    then ask the model to re-predict temperature with those modified features.

    The difference between original and predicted temperature is the
    estimated cooling effect.

    Args:
        model:          Fitted estimator.
        heat_gdf:       Fully-featured GeoDataFrame.
        ndvi_increase:  Hypothetical NDVI delta applied to every point
                        (default 0.1 = 10 % greening).
        feature_cols:   Feature columns used during training.

    Returns:
        Copy of *heat_gdf* with additional columns:
        - ``predicted_temp``      – model prediction on *original* features
        - ``scenario_ndvi``       – modified NDVI value
        - ``scenario_pred_temp``  – model prediction after NDVI increase
        - ``model_cooling``       – estimated cooling (°C)
    """
    result: gpd.GeoDataFrame = heat_gdf.copy()

    # Original prediction
    result[COL_PREDICTED_TEMP] = predict_temperature(model, result, feature_cols)

    # Scenario: increase NDVI, keep other features the same
    scenario_df = result[feature_cols].copy()
    scenario_df[COL_NDVI] = (scenario_df[COL_NDVI] + ndvi_increase).clip(upper=1.0)

    result["scenario_ndvi"] = scenario_df[COL_NDVI]
    result["scenario_pred_temp"] = model.predict(scenario_df)
    result["model_cooling"] = result[COL_PREDICTED_TEMP] - result["scenario_pred_temp"]

    avg_cooling = result["model_cooling"].mean()
    logger.info(
        "Model-based cooling scenario  |  NDVI +%.2f  |  avg cooling %.4f °C",
        ndvi_increase,
        avg_cooling,
    )
    return result


def batch_prediction(
    model: Any,
    heat_gdf: gpd.GeoDataFrame,
    feature_cols: list[str] = FEATURE_COLUMNS,
) -> gpd.GeoDataFrame:
    """
    Add ``predicted_temp`` predictions for every row in *heat_gdf*.

    Args:
        model:        Fitted estimator.
        heat_gdf:     Fully-featured GeoDataFrame.
        feature_cols: Feature columns (default from ``config.py``).

    Returns:
        Copy of *heat_gdf* with ``predicted_temp`` column added.
    """
    result: gpd.GeoDataFrame = heat_gdf.copy()
    result[COL_PREDICTED_TEMP] = predict_temperature(model, result, feature_cols)

    logger.info(
        "Batch prediction complete  |  %d rows  |  "
        "pred range [%.2f – %.2f] °C  |  actual range [%.2f – %.2f] °C",
        len(result),
        result[COL_PREDICTED_TEMP].min(),
        result[COL_PREDICTED_TEMP].max(),
        result[COL_TEMP].min(),
        result[COL_TEMP].max(),
    )
    return result


def export_predictions(
    result_gdf: gpd.GeoDataFrame,
    csv_path: Path = PREDICTIONS_FILE,
    geojson_path: Path | None = None,
) -> None:
    """
    Persist prediction results to CSV and (optionally) GeoJSON.

    The GeoJSON output preserves the geometry column for spatial analysis
    or visualisation in GIS tools.

    Args:
        result_gdf:   GeoDataFrame from :func:`batch_prediction` or
                      :func:`predict_cooling`.
        csv_path:     Destination CSV file.
        geojson_path: Destination GeoJSON file.  Defaults to
                      ``outputs/reports/predictions.geojson``.
    """
    # Resolve default GeoJSON path
    if geojson_path is None:
        geojson_path = csv_path.parent / (csv_path.stem + ".geojson")

    # Save CSV (drop geometry for readability)
    csv_cols = [c for c in result_gdf.columns if c != "geometry"]
    save_csv(result_gdf[csv_cols], csv_path, logger=logger)

    # Save GeoJSON
    geojson_path.parent.mkdir(parents=True, exist_ok=True)
    result_gdf.to_file(geojson_path, driver="GeoJSON")
    logger.info("Saved GeoJSON → %s  (%d features)", geojson_path.name, len(result_gdf))
