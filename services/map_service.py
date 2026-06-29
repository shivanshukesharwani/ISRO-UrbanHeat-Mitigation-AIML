"""
services/map_service.py
=======================
Service for managing maps, using existing visualization module functions
to render and save Folium maps.
"""

import logging
from pathlib import Path
import geopandas as gpd

from src.config import MAP_DIR
from src.visualization import generate_cooling_map, save_map

logger = logging.getLogger("isro_pipeline")

SIMULATED_MAP_PATH = MAP_DIR / "lucknow_simulated_cooling_map.html"


def generate_and_save_simulated_cooling_map(result_gdf: gpd.GeoDataFrame) -> str:
    """
    Generate and save a cooling map based on simulated cooling predictions.
    
    Args:
        result_gdf: The GeoDataFrame containing simulation results.
        
    Returns:
        The URL path to load in the iframe, which is '/maps/lucknow_simulated_cooling_map.html'.
    """
    logger.info("Generating dynamic cooling map for simulation results...")
    cooling_map = generate_cooling_map(result_gdf)
    save_map(cooling_map, SIMULATED_MAP_PATH)
    logger.info("Saved simulated cooling map to %s", SIMULATED_MAP_PATH)
    return "lucknow_simulated_cooling_map.html"
