"""
src/feature_engineering.py
===========================
Feature engineering pipeline for the ISRO Urban Heat Mitigation project.

Extracts reusable logic from:
  - notebooks/03_feature_engineering.ipynb  (heat GeoDataFrame, heat_level)
  - notebooks/05_building_density_feature.ipynb  (building_count via spatial join)
  - notebooks/07_cooling_scenarios.ipynb  (cooling_temp formula)

Public API
----------
create_heat_geodataframe(df)              -> gpd.GeoDataFrame
add_building_features(heat_gdf, bldgs)   -> gpd.GeoDataFrame  ← single spatial join, all features
add_building_count(heat_gdf, bldgs)      -> gpd.GeoDataFrame  ← backward-compat alias
add_nearest_building_distance(heat_gdf, bldgs) -> gpd.GeoDataFrame
add_heat_level(heat_gdf)                 -> gpd.GeoDataFrame
add_cooling_scenario(heat_gdf)           -> gpd.GeoDataFrame
engineer_all_features(df, bldgs)         -> gpd.GeoDataFrame

New features added (v2)
-----------------------
building_density          – buildings per m² inside buffer (count / buffer_area)
total_building_area       – sum of footprint areas (m²) inside buffer
mean_building_area        – mean footprint area (m²) inside buffer
max_building_area         – largest footprint area (m²) inside buffer
nearest_building_distance – Euclidean distance to the nearest building centroid (m)
building_area_ratio       – total_building_area / buffer_area  (coverage fraction)
"""

from __future__ import annotations

import logging
import math

import geopandas as gpd
import numpy as np
import pandas as pd

from src.config import (
    BUILDING_BUFFER_METERS,
    COL_BUILDING_COUNT,
    COL_BUILDING_DENSITY,
    COL_BUILDING_AREA_RATIO,
    COL_COOLING_TEMP,
    COL_HEAT_LEVEL,
    COL_LAT,
    COL_LON,
    COL_MAX_BUILDING_AREA,
    COL_MEAN_BUILDING_AREA,
    COL_NEAREST_BUILDING_DIST,
    COL_NDVI,
    COL_TEMP,
    COL_TOTAL_BUILDING_AREA,
    COOLING_NDVI_COEFFICIENT,
    CRS_GEOGRAPHIC,
    CRS_PROJECTED,
    HEAT_LEVEL_BINS,
)

logger = logging.getLogger("isro_pipeline")

# Precomputed buffer area (m²) for a circle of radius BUILDING_BUFFER_METERS
_BUFFER_AREA_M2: float = math.pi * BUILDING_BUFFER_METERS ** 2


# ── Public functions ───────────────────────────────────────────────────────────


def create_heat_geodataframe(df: pd.DataFrame) -> gpd.GeoDataFrame:
    """
    Convert the tabular heat dataset into a :class:`~geopandas.GeoDataFrame`.

    Requires ``lat`` and ``lon`` columns (added by :func:`~src.data_loader.load_dataset`).
    Sets the coordinate reference system to WGS-84 (EPSG:4326).

    Args:
        df: Heat dataset from :func:`~src.data_loader.load_dataset`.

    Returns:
        GeoDataFrame with a ``geometry`` column of ``POINT(lon, lat)`` in EPSG:4326.

    Raises:
        KeyError: If ``lat`` or ``lon`` columns are not present.
    """
    if COL_LAT not in df.columns or COL_LON not in df.columns:
        raise KeyError(
            f"Columns '{COL_LAT}' and '{COL_LON}' must be present. "
            "Run load_dataset() first."
        )

    heat_gdf: gpd.GeoDataFrame = gpd.GeoDataFrame(
        df.copy(),
        geometry=gpd.points_from_xy(df[COL_LON], df[COL_LAT]),
        crs=CRS_GEOGRAPHIC,
    )

    logger.debug(
        "Heat GeoDataFrame created: %d points, CRS=%s",
        len(heat_gdf),
        CRS_GEOGRAPHIC,
    )
    return heat_gdf


def add_building_features(
    heat_gdf: gpd.GeoDataFrame,
    buildings_gdf: gpd.GeoDataFrame,
    buffer_m: int = BUILDING_BUFFER_METERS,
) -> gpd.GeoDataFrame:
    """
    Compute **all** building-proximity features in a **single spatial join**.

    Avoids redundant projections and join operations by aggregating every
    statistic in one ``groupby`` pass over the joined result.

    Features added
    --------------
    building_count          : int   – number of buildings within *buffer_m*
    building_density        : float – building_count / buffer_area_m²
    total_building_area     : float – sum of footprint areas inside buffer (m²)
    mean_building_area      : float – mean footprint area inside buffer (m²)
    max_building_area       : float – largest footprint area inside buffer (m²)
    building_area_ratio     : float – total_building_area / buffer_area_m²

    Points with no buildings in their buffer receive 0 for all features.

    Args:
        heat_gdf:      Heat GeoDataFrame (any CRS; reprojected internally).
        buildings_gdf: Building footprints (must expose ``building_area`` col
                       or it will be computed from geometry).
        buffer_m:      Buffer radius in metres (default from ``config.py``).

    Returns:
        Copy of *heat_gdf* with six new numeric columns.
    """
    buffer_area_m2 = math.pi * buffer_m ** 2
    logger.debug(
        "add_building_features: buffer=%d m  area=%.1f m²", buffer_m, buffer_area_m2
    )

    # ── Project to metric CRS ──────────────────────────────────────────────────
    heat_proj: gpd.GeoDataFrame = heat_gdf.to_crs(CRS_PROJECTED).copy()
    bldgs_proj: gpd.GeoDataFrame = buildings_gdf.to_crs(CRS_PROJECTED).copy()

    # Ensure building_area column exists (m²)
    if "building_area" not in bldgs_proj.columns:
        bldgs_proj["building_area"] = bldgs_proj.geometry.area
        logger.debug("Computed building_area from geometry.")

    # ── Buffer heat points ─────────────────────────────────────────────────────
    heat_buf: gpd.GeoDataFrame = heat_proj.copy()
    heat_buf["geometry"] = heat_buf.geometry.buffer(buffer_m)

    # ── Single spatial join ────────────────────────────────────────────────────
    joined: gpd.GeoDataFrame = gpd.sjoin(
        bldgs_proj[["geometry", "building_area"]],
        heat_buf[["geometry"]],
        predicate="intersects",
        how="inner",
    )

    # ── Aggregate all statistics in one groupby pass ───────────────────────────
    agg: pd.DataFrame = (
        joined.groupby("index_right")["building_area"]
        .agg(
            building_count="count",
            total_building_area="sum",
            mean_building_area="mean",
            max_building_area="max",
        )
        .reset_index()
        .rename(columns={"index_right": "_heat_idx"})
    )

    # Derived ratio features
    agg[COL_BUILDING_DENSITY] = agg["building_count"] / buffer_area_m2
    agg[COL_BUILDING_AREA_RATIO] = agg["total_building_area"] / buffer_area_m2

    # Rename aggregated columns to config names
    agg = agg.rename(
        columns={
            "building_count": COL_BUILDING_COUNT,
            "total_building_area": COL_TOTAL_BUILDING_AREA,
            "mean_building_area": COL_MEAN_BUILDING_AREA,
            "max_building_area": COL_MAX_BUILDING_AREA,
        }
    )

    # ── Merge back to original GeoDataFrame ───────────────────────────────────
    result: gpd.GeoDataFrame = heat_gdf.copy()

    feature_cols = [
        COL_BUILDING_COUNT,
        COL_BUILDING_DENSITY,
        COL_TOTAL_BUILDING_AREA,
        COL_MEAN_BUILDING_AREA,
        COL_MAX_BUILDING_AREA,
        COL_BUILDING_AREA_RATIO,
    ]
    for col in feature_cols:
        result[col] = 0.0

    agg = agg.set_index("_heat_idx")
    for col in feature_cols:
        if col in agg.columns:
            result[col] = result[col].add(agg[col], fill_value=0)

    # Cast count to integer
    result[COL_BUILDING_COUNT] = result[COL_BUILDING_COUNT].astype(int)

    # ── Log summary ───────────────────────────────────────────────────────────
    n_with_buildings = (result[COL_BUILDING_COUNT] > 0).sum()
    logger.info(
        "Building features added  |  %d / %d points have buildings in %d-m buffer",
        n_with_buildings,
        len(result),
        buffer_m,
    )
    logger.info(
        "  building_count       range [%d – %d]  mean %.2f",
        result[COL_BUILDING_COUNT].min(),
        result[COL_BUILDING_COUNT].max(),
        result[COL_BUILDING_COUNT].mean(),
    )
    logger.info(
        "  building_density     range [%.4f – %.4f]  mean %.4f",
        result[COL_BUILDING_DENSITY].min(),
        result[COL_BUILDING_DENSITY].max(),
        result[COL_BUILDING_DENSITY].mean(),
    )
    logger.info(
        "  total_building_area  range [%.1f – %.1f] m²  mean %.1f",
        result[COL_TOTAL_BUILDING_AREA].min(),
        result[COL_TOTAL_BUILDING_AREA].max(),
        result[COL_TOTAL_BUILDING_AREA].mean(),
    )
    logger.info(
        "  building_area_ratio  range [%.4f – %.4f]  mean %.4f",
        result[COL_BUILDING_AREA_RATIO].min(),
        result[COL_BUILDING_AREA_RATIO].max(),
        result[COL_BUILDING_AREA_RATIO].mean(),
    )
    return result


# Backward-compatible alias – existing callers that use add_building_count()
# still work; internally delegates to the richer add_building_features().
def add_building_count(
    heat_gdf: gpd.GeoDataFrame,
    buildings_gdf: gpd.GeoDataFrame,
    buffer_m: int = BUILDING_BUFFER_METERS,
) -> gpd.GeoDataFrame:
    """
    Backward-compatible wrapper around :func:`add_building_features`.

    Computes all building features in one spatial join and returns the
    full result.  Kept for API compatibility; prefer
    :func:`add_building_features` in new code.

    Args:
        heat_gdf:      Heat GeoDataFrame.
        buildings_gdf: Building footprints.
        buffer_m:      Buffer radius in metres.

    Returns:
        GeoDataFrame with all six building feature columns.
    """
    return add_building_features(heat_gdf, buildings_gdf, buffer_m=buffer_m)


def add_nearest_building_distance(
    heat_gdf: gpd.GeoDataFrame,
    buildings_gdf: gpd.GeoDataFrame,
) -> gpd.GeoDataFrame:
    """
    Compute the distance (metres) from each heat point to its nearest
    building centroid using :func:`~geopandas.GeoDataFrame.sjoin_nearest`.

    This is a separate spatial operation from the buffer join and cannot
    be folded into :func:`add_building_features` without losing accuracy.

    Args:
        heat_gdf:      Heat GeoDataFrame (any CRS; reprojected internally).
        buildings_gdf: Building footprints (any CRS).

    Returns:
        Copy of *heat_gdf* with ``nearest_building_distance`` column (m).
        Points that have no building within the entire dataset return NaN,
        which is subsequently filled with the column maximum.
    """
    logger.debug("Computing nearest_building_distance via sjoin_nearest …")

    # Project to metric CRS for distance in metres
    heat_proj: gpd.GeoDataFrame = heat_gdf.to_crs(CRS_PROJECTED).copy()
    bldgs_proj: gpd.GeoDataFrame = buildings_gdf.to_crs(CRS_PROJECTED).copy()

    # Use building centroids for distance (faster than full polygon distance)
    bldgs_centroids: gpd.GeoDataFrame = bldgs_proj.copy()
    bldgs_centroids["geometry"] = bldgs_proj.geometry.centroid

    # sjoin_nearest – available in geopandas ≥ 0.10
    nearest: gpd.GeoDataFrame = gpd.sjoin_nearest(
        heat_proj[["geometry"]],
        bldgs_centroids[["geometry"]],
        how="left",
        distance_col=COL_NEAREST_BUILDING_DIST,
    )

    # sjoin_nearest may return duplicate rows if equidistant; keep first
    nearest = nearest[~nearest.index.duplicated(keep="first")]

    result: gpd.GeoDataFrame = heat_gdf.copy()
    result[COL_NEAREST_BUILDING_DIST] = nearest[COL_NEAREST_BUILDING_DIST].values

    # Fill NaN (no buildings at all in dataset – shouldn't happen) with max
    if result[COL_NEAREST_BUILDING_DIST].isna().any():
        fill_val = result[COL_NEAREST_BUILDING_DIST].max()
        result[COL_NEAREST_BUILDING_DIST] = result[COL_NEAREST_BUILDING_DIST].fillna(fill_val)
        logger.warning(
            "%d NaN values in nearest_building_distance filled with max (%.1f m).",
            result[COL_NEAREST_BUILDING_DIST].isna().sum(),
            fill_val,
        )

    logger.info(
        "nearest_building_distance added  |  range [%.1f – %.1f] m  mean %.1f m",
        result[COL_NEAREST_BUILDING_DIST].min(),
        result[COL_NEAREST_BUILDING_DIST].max(),
        result[COL_NEAREST_BUILDING_DIST].mean(),
    )
    return result


def add_heat_level(heat_gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """
    Classify temperature into ordinal heat-level categories.

    Creates a ``heat_level`` column using :func:`pandas.cut` with
    ``HEAT_LEVEL_BINS`` equal-width bins.  Labels: ``["Low", "Medium", "High"]``.

    This replicates the logic from ``notebooks/03_feature_engineering.ipynb``
    (cell 5).

    Args:
        heat_gdf: GeoDataFrame with a ``Temperature`` column.

    Returns:
        Copy of *heat_gdf* with ``heat_level`` column added.
    """
    if COL_TEMP not in heat_gdf.columns:
        raise KeyError(f"'{COL_TEMP}' column not found in GeoDataFrame.")

    labels = ["Low", "Medium", "High"]
    if HEAT_LEVEL_BINS != len(labels):
        labels = [str(i) for i in range(1, HEAT_LEVEL_BINS + 1)]

    result: gpd.GeoDataFrame = heat_gdf.copy()
    result[COL_HEAT_LEVEL] = pd.cut(
        result[COL_TEMP],
        bins=HEAT_LEVEL_BINS,
        labels=labels,
    )

    counts = result[COL_HEAT_LEVEL].value_counts().to_dict()
    logger.info("heat_level distribution: %s", counts)
    return result


def add_cooling_scenario(heat_gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """
    Estimate a post-greening temperature using the NDVI-scaling formula from
    ``notebooks/07_cooling_scenarios.ipynb`` (cell 1).

    Formula::

        cooling_temp = Temperature − (NDVI × COOLING_NDVI_COEFFICIENT)

    where ``COOLING_NDVI_COEFFICIENT = 5.0`` (configured in ``config.py``).

    Note:
        This is a heuristic estimate, not a physically-based simulation.
        See ``REPORT.md`` for caveats.

    Args:
        heat_gdf: GeoDataFrame with ``Temperature`` and ``NDVI`` columns.

    Returns:
        Copy of *heat_gdf* with ``cooling_temp`` column added.
    """
    if COL_TEMP not in heat_gdf.columns or COL_NDVI not in heat_gdf.columns:
        raise KeyError(
            f"Columns '{COL_TEMP}' and '{COL_NDVI}' are required."
        )

    result: gpd.GeoDataFrame = heat_gdf.copy()
    result[COL_COOLING_TEMP] = (
        result[COL_TEMP] - result[COL_NDVI] * COOLING_NDVI_COEFFICIENT
    )

    avg_reduction = (result[COL_TEMP] - result[COL_COOLING_TEMP]).mean()
    max_reduction = (result[COL_TEMP] - result[COL_COOLING_TEMP]).max()

    logger.info(
        "Cooling scenario applied  |  avg reduction %.2f °C  |  max reduction %.2f °C",
        avg_reduction,
        max_reduction,
    )
    return result


def engineer_all_features(
    df: pd.DataFrame,
    buildings_gdf: gpd.GeoDataFrame,
    buffer_m: int = BUILDING_BUFFER_METERS,
) -> gpd.GeoDataFrame:
    """
    Orchestrate the complete feature-engineering pipeline.

    Steps:
    1. :func:`create_heat_geodataframe`       – wrap tabular data as GeoDataFrame
    2. :func:`add_building_features`          – single spatial join → 6 building features
    3. :func:`add_nearest_building_distance`  – nearest-building distance
    4. :func:`add_heat_level`                 – ordinal temperature classification
    5. :func:`add_cooling_scenario`           – NDVI-based cooling estimate

    Args:
        df:            Heat dataset from :func:`~src.data_loader.load_dataset`.
        buildings_gdf: Building footprints from
                       :func:`~src.data_loader.load_building_data`.
        buffer_m:      Buffer radius in metres for building features.

    Returns:
        Fully-featured GeoDataFrame ready for model training.
        New columns vs v1: building_density, total_building_area,
        mean_building_area, max_building_area, nearest_building_distance,
        building_area_ratio.
    """
    logger.info("Step 1/5 – Creating heat GeoDataFrame …")
    heat_gdf = create_heat_geodataframe(df)

    logger.info(
        "Step 2/5 – Computing building features (single spatial join, buffer=%d m) …",
        buffer_m,
    )
    heat_gdf = add_building_features(heat_gdf, buildings_gdf, buffer_m=buffer_m)

    logger.info("Step 3/5 – Computing nearest building distance …")
    heat_gdf = add_nearest_building_distance(heat_gdf, buildings_gdf)

    logger.info("Step 4/5 – Classifying heat levels …")
    heat_gdf = add_heat_level(heat_gdf)

    logger.info("Step 5/5 – Applying cooling scenario …")
    heat_gdf = add_cooling_scenario(heat_gdf)

    new_cols = [
        COL_BUILDING_COUNT,
        COL_BUILDING_DENSITY,
        COL_TOTAL_BUILDING_AREA,
        COL_MEAN_BUILDING_AREA,
        COL_MAX_BUILDING_AREA,
        COL_NEAREST_BUILDING_DIST,
        COL_BUILDING_AREA_RATIO,
        COL_HEAT_LEVEL,
        COL_COOLING_TEMP,
    ]
    logger.info(
        "Feature engineering complete  |  %d rows × %d cols  |  new features: %s",
        len(heat_gdf),
        len(heat_gdf.columns),
        new_cols,
    )
    return heat_gdf
