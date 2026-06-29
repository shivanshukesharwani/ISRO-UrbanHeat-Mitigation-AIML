"""
services/model_service.py
=========================
Singleton-like service to load and cache the best model and engineered dataset.
Implements prediction and scenario simulation functions.
"""

import logging
from pathlib import Path
from typing import Any, Tuple
import joblib
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point

from src.config import (
    BEST_MODEL_FILE,
    ENGINEERED_DATASET_FILE,
    FEATURE_COLUMNS,
    COL_TEMP,
    COL_NDVI,
    COL_PREDICTED_TEMP,
    COL_LAT,
    COL_LON,
)

logger = logging.getLogger("isro_pipeline")

# Caches
_MODEL_CACHE: Any = None
_DATASET_CACHE: pd.DataFrame = None
_GEO_DATASET_CACHE: gpd.GeoDataFrame = None


def get_model() -> Any:
    """Load the best ML model from outputs/models/best_model.pkl once and cache it."""
    global _MODEL_CACHE
    if _MODEL_CACHE is None:
        if not BEST_MODEL_FILE.exists():
            logger.error("Model file not found at %s", BEST_MODEL_FILE)
            raise FileNotFoundError(f"Model file not found: {BEST_MODEL_FILE}")
        logger.info("Loading ML model from %s...", BEST_MODEL_FILE)
        _MODEL_CACHE = joblib.load(BEST_MODEL_FILE)
    return _MODEL_CACHE


def get_dataset() -> pd.DataFrame:
    """Load the engineered dataset CSV once and cache it."""
    global _DATASET_CACHE
    if _DATASET_CACHE is None:
        if not ENGINEERED_DATASET_FILE.exists():
            logger.error("Engineered dataset file not found at %s", ENGINEERED_DATASET_FILE)
            raise FileNotFoundError(f"Dataset file not found: {ENGINEERED_DATASET_FILE}")
        logger.info("Loading engineered dataset from %s...", ENGINEERED_DATASET_FILE)
        _DATASET_CACHE = pd.read_csv(ENGINEERED_DATASET_FILE)
    return _DATASET_CACHE


def get_geo_dataset() -> gpd.GeoDataFrame:
    """Load the dataset and convert it to a GeoDataFrame (cached)."""
    global _GEO_DATASET_CACHE
    if _GEO_DATASET_CACHE is None:
        df = get_dataset()
        # Recreate geometries from lon, lat if they are not explicitly present in GDF format
        geometry = [Point(xy) for xy in zip(df[COL_LON], df[COL_LAT])]
        _GEO_DATASET_CACHE = gpd.GeoDataFrame(df, geometry=geometry, crs="EPSG:4326")
    return _GEO_DATASET_CACHE


def run_cooling_simulation(
    ndvi_increase: float = 0.0,
    tree_plantation: float = 0.0,
    green_roof: float = 0.0,
    cool_roof: float = 0.0,
    reflective_surface: float = 0.0,
    water_body: float = 0.0,
) -> Tuple[gpd.GeoDataFrame, dict]:
    """
    Simulate the cooling scenario based on greening and albedo mitigation parameters.
    
    Interventions are mapped to inputs:
    - NDVI increase = base_ndvi_increase + tree_plantation * 0.003 + green_roof * 0.0015 + water_body * 0.001
    - Cool Roof / Reflective surface albedo direct temperature offset:
      offset = cool_roof * 0.006 °C + reflective_surface * 0.003 °C
      
    Args:
        ndvi_increase: base NDVI increase delta (0.0 to 0.5)
        tree_plantation: percentage of tree plantation (0-100)
        green_roof: percentage of green roofs on buildings (0-100)
        cool_roof: percentage of cool roofs (0-100)
        reflective_surface: percentage of reflective surfaces (0-100)
        water_body: percentage of water bodies (0-100)
        
    Returns:
        A tuple of (result_gdf, summary_dict)
    """
    model = get_model()
    gdf = get_geo_dataset().copy()

    # Calculate cumulative NDVI increase
    delta_ndvi = (
        ndvi_increase
        + (tree_plantation / 100.0) * 0.30
        + (green_roof / 100.0) * 0.15
        + (water_body / 100.0) * 0.10
    )
    
    # Calculate direct cooling from albedo interventions
    direct_cooling_offset = (cool_roof / 100.0) * 0.60 + (reflective_surface / 100.0) * 0.30

    # Original predicted temperature (if not already predicted)
    if COL_PREDICTED_TEMP not in gdf.columns:
        gdf[COL_PREDICTED_TEMP] = model.predict(gdf[FEATURE_COLUMNS])

    # Copy features for scenario prediction
    X_scenario = gdf[FEATURE_COLUMNS].copy()
    X_scenario[COL_NDVI] = (X_scenario[COL_NDVI] + delta_ndvi).clip(upper=1.0)

    # Perform scenario model prediction
    scenario_pred_temp = model.predict(X_scenario)

    # Apply direct cooling offset (albedo reduction)
    scenario_pred_temp = scenario_pred_temp - direct_cooling_offset

    # Save to gdf
    gdf["scenario_ndvi"] = X_scenario[COL_NDVI]
    gdf["scenario_pred_temp"] = scenario_pred_temp
    gdf["model_cooling"] = gdf[COL_PREDICTED_TEMP] - scenario_pred_temp

    # Compile summary stats
    mean_orig = gdf[COL_TEMP].mean()
    mean_pred_orig = gdf[COL_PREDICTED_TEMP].mean()
    mean_scenario = scenario_pred_temp.mean()
    avg_cooling = gdf["model_cooling"].mean()
    max_cooling = gdf["model_cooling"].max()
    
    summary = {
        "original_avg_temp": float(mean_orig),
        "predicted_avg_temp": float(mean_pred_orig),
        "simulated_avg_temp": float(mean_scenario),
        "avg_cooling": float(avg_cooling),
        "max_cooling": float(max_cooling),
        "delta_ndvi": float(delta_ndvi),
        "direct_cooling_offset": float(direct_cooling_offset),
        "points_count": len(gdf),
    }

    logger.info(
        "Cooling Simulation Run: Delta NDVI: %.4f | Albedo Offset: %.4f°C | Avg Cooling: %.4f°C",
        delta_ndvi,
        direct_cooling_offset,
        avg_cooling,
    )

    return gdf, summary


def run_prediction_on_csv(df: pd.DataFrame) -> Tuple[pd.DataFrame, bool, str]:
    """
    Run predictions on an uploaded CSV file.
    Validates feature columns and fills missing ones with defaults if necessary.
    
    Args:
        df: Input DataFrame uploaded by user.
        
    Returns:
        A tuple of (result_df, success, message)
    """
    model = get_model()
    
    # Check FEATURE_COLUMNS
    missing = [col for col in FEATURE_COLUMNS if col not in df.columns]
    if missing:
        msg = f"Missing required columns: {missing}. Please ensure your dataset includes all features."
        return df, False, msg

    try:
        # Select features and predict
        X = df[FEATURE_COLUMNS]
        preds = model.predict(X)
        
        # Add predictions and classifications
        df[COL_PREDICTED_TEMP] = preds
        
        # Categorize heat level
        def classify_heat(t):
            if t < 30.0:
                return "Low"
            elif t < 35.0:
                return "Medium"
            else:
                return "High"

        df[COL_HEAT_LEVEL] = df[COL_PREDICTED_TEMP].apply(classify_heat)
        
        # Hotspot flag (Top 10% predicted temperature)
        threshold = df[COL_PREDICTED_TEMP].quantile(0.90)
        df["is_hotspot"] = (df[COL_PREDICTED_TEMP] >= threshold).astype(int)
        
        # Risk factor
        temps = df[COL_PREDICTED_TEMP]
        t_min, t_max = temps.min(), temps.max()
        t_span = (t_max - t_min) if (t_max - t_min) > 0 else 1.0
        norm_t = (temps - t_min) / t_span
        
        if "building_density" in df.columns:
            bd = df["building_density"]
            bd_min, bd_max = bd.min(), bd.max()
            bd_span = (bd_max - bd_min) if (bd_max - bd_min) > 0 else 1.0
            norm_bd = (bd - bd_min) / bd_span
            risk_score = norm_t * 0.6 + norm_bd * 0.4
        else:
            ndvi = df[COL_NDVI]
            ndvi_min, ndvi_max = ndvi.min(), ndvi.max()
            ndvi_span = (ndvi_max - ndvi_min) if (ndvi_max - ndvi_min) > 0 else 1.0
            norm_ndvi = (ndvi - ndvi_min) / ndvi_span
            risk_score = norm_t * 0.7 + (1.0 - norm_ndvi) * 0.3
            
        df["risk_score"] = (risk_score * 4 + 1).round(1)
        
        return df, True, "Prediction completed successfully."
    except Exception as e:
        logger.exception("Error running prediction on CSV:")
        return df, False, f"Prediction error: {str(e)}"
