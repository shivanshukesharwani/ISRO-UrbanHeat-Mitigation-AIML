"""
src/data_loader.py
==================
Data ingestion layer for the ISRO Urban Heat Mitigation pipeline.

Provides:
  - load_dataset()       – Load the Lucknow heat CSV, parse lat/lon
  - load_building_data() – Load OSM building footprints GeoJSON
  - validate_dataset()   – Basic sanity checks on the heat dataset

All paths are resolved through ``src.config``; no absolute paths here.
"""

from __future__ import annotations

import json
import logging

import geopandas as gpd
import pandas as pd

from src.config import (
    COL_GEO,
    COL_LAT,
    COL_LON,
    COL_NDVI,
    COL_TEMP,
    CRS_GEOGRAPHIC,
    CRS_PROJECTED,
    DATASET_FILE,
    GEOJSON_FILE,
)

logger = logging.getLogger("isro_pipeline")


# ── Public API ─────────────────────────────────────────────────────────────────


def load_dataset() -> pd.DataFrame:
    """
    Load the Lucknow Heat Dataset CSV and parse the ``.geo`` JSON column
    into numeric ``lat`` / ``lon`` columns.

    Returns:
        :class:`pandas.DataFrame` with columns:
        ``system:index``, ``NDVI``, ``Temperature``, ``.geo``, ``lat``, ``lon``.

    Raises:
        FileNotFoundError: If the CSV does not exist at the configured path.
    """
    if not DATASET_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found at {DATASET_FILE}. "
            "Ensure data/Lucknow_Heat_Dataset.csv is present."
        )

    logger.debug("Reading CSV from %s", DATASET_FILE)
    df = pd.read_csv(DATASET_FILE)

    # Parse GeoJSON string column → lat / lon floats
    df[COL_LON] = df[COL_GEO].apply(_parse_lon)
    df[COL_LAT] = df[COL_GEO].apply(_parse_lat)

    logger.info(
        "Dataset loaded: %d rows × %d cols  |  lat [%.4f – %.4f]  lon [%.4f – %.4f]",
        len(df),
        len(df.columns),
        df[COL_LAT].min(),
        df[COL_LAT].max(),
        df[COL_LON].min(),
        df[COL_LON].max(),
    )
    return df


def load_building_data() -> gpd.GeoDataFrame:
    """
    Load the OSM building footprints from ``data/export.geojson``,
    reproject to the metric CRS (EPSG:32644 – UTM Zone 44N),
    and compute ``building_area`` (square metres) for each footprint.

    Returns:
        :class:`geopandas.GeoDataFrame` in EPSG:32644 with a
        ``building_area`` column (m²).

    Raises:
        FileNotFoundError: If the GeoJSON file is missing.
    """
    if not GEOJSON_FILE.exists():
        raise FileNotFoundError(
            f"GeoJSON not found at {GEOJSON_FILE}. "
            "Ensure data/export.geojson is present."
        )

    logger.debug("Reading GeoJSON from %s", GEOJSON_FILE)
    buildings: gpd.GeoDataFrame = gpd.read_file(GEOJSON_FILE)

    # Reproject to metric CRS so area calculations are in metres
    buildings = buildings.to_crs(CRS_PROJECTED)
    buildings["building_area"] = buildings.geometry.area

    logger.info(
        "Building data loaded: %d footprints  |  CRS → %s  |  "
        "area range %.1f – %.1f m²",
        len(buildings),
        CRS_PROJECTED,
        buildings["building_area"].min(),
        buildings["building_area"].max(),
    )
    return buildings


def validate_dataset(df: pd.DataFrame) -> bool:
    """
    Run sanity checks on the heat dataset and log warnings for anomalies.

    Checks performed:
    - Required columns are present
    - No null values in critical columns
    - ``NDVI`` in the valid range [−1, 1]
    - ``Temperature`` in a plausible range [10 °C, 60 °C]
    - ``lat`` / ``lon`` within approximate Lucknow bounding box

    Args:
        df: DataFrame returned by :func:`load_dataset`.

    Returns:
        ``True`` if all checks pass, ``False`` if any warning was raised.
    """
    issues: list[str] = []

    # ── Required columns ──────────────────────────────────────────────────────
    required = {COL_NDVI, COL_TEMP, COL_LAT, COL_LON, COL_GEO}
    missing = required - set(df.columns)
    if missing:
        issues.append(f"Missing columns: {missing}")

    if issues:
        for issue in issues:
            logger.error("Validation FAILED: %s", issue)
        return False

    # ── Null checks ───────────────────────────────────────────────────────────
    null_counts = df[[COL_NDVI, COL_TEMP, COL_LAT, COL_LON]].isnull().sum()
    for col, n in null_counts.items():
        if n > 0:
            logger.warning("Column '%s' has %d null value(s).", col, n)
            issues.append(f"Nulls in {col}: {n}")

    # ── Value-range checks ────────────────────────────────────────────────────
    ndvi_out = ((df[COL_NDVI] < -1) | (df[COL_NDVI] > 1)).sum()
    if ndvi_out > 0:
        logger.warning("%d NDVI values outside [−1, 1].", ndvi_out)
        issues.append(f"NDVI out of range: {ndvi_out} rows")

    temp_out = ((df[COL_TEMP] < 10) | (df[COL_TEMP] > 60)).sum()
    if temp_out > 0:
        logger.warning("%d Temperature values outside [10, 60] °C.", temp_out)
        issues.append(f"Temperature out of range: {temp_out} rows")

    # Lucknow bounding box (approximate)
    lat_out = ((df[COL_LAT] < 26.5) | (df[COL_LAT] > 27.3)).sum()
    lon_out = ((df[COL_LON] < 80.5) | (df[COL_LON] > 81.5)).sum()
    if lat_out > 0:
        logger.warning("%d points outside expected latitude range for Lucknow.", lat_out)
    if lon_out > 0:
        logger.warning("%d points outside expected longitude range for Lucknow.", lon_out)

    if not issues:
        logger.info(
            "Dataset validation passed: %d rows  |  NDVI [%.3f – %.3f]  |  "
            "Temperature [%.2f – %.2f] °C",
            len(df),
            df[COL_NDVI].min(),
            df[COL_NDVI].max(),
            df[COL_TEMP].min(),
            df[COL_TEMP].max(),
        )
        return True

    logger.warning("Dataset validation completed with %d warning(s).", len(issues))
    return False


# ── Private helpers ────────────────────────────────────────────────────────────


def _parse_lon(geo_str: str) -> float:
    """Extract longitude from a GeoJSON ``Point`` string."""
    return json.loads(geo_str)["coordinates"][0]


def _parse_lat(geo_str: str) -> float:
    """Extract latitude from a GeoJSON ``Point`` string."""
    return json.loads(geo_str)["coordinates"][1]
