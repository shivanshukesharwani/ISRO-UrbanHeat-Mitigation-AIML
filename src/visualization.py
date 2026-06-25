"""
src/visualization.py
====================
Map generation and visualisation for the ISRO Urban Heat Mitigation pipeline.

Extracted from notebooks/01_data_loading.ipynb (cells 21–24).

Generates:
  - Interactive heat map (Folium) with hotspot markers
  - Cooling scenario comparison map
  - Saved to outputs/maps/

Public API
----------
generate_heat_map(heat_gdf)           -> folium.Map
generate_cooling_map(result_gdf)      -> folium.Map
save_map(m, path)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import folium
import geopandas as gpd
import pandas as pd
from folium.plugins import HeatMap

from src.config import (
    COL_BUILDING_COUNT,
    COL_COOLING_TEMP,
    COL_HEAT_LEVEL,
    COL_LAT,
    COL_LON,
    COL_NDVI,
    COL_PREDICTED_TEMP,
    COL_TEMP,
    COOLING_MAP_FILE,
    CRS_GEOGRAPHIC,
    HEAT_MAP_FILE,
    HOTSPOT_QUANTILE,
    MAP_CENTER_LAT,
    MAP_CENTER_LON,
    MAP_ZOOM,
)

logger = logging.getLogger("isro_pipeline")

# Colour palette for heat levels
_HEAT_COLOUR = {
    "Low": "#4CAF50",     # green
    "Medium": "#FF9800",  # orange
    "High": "#F44336",    # red
}

_TILE = "CartoDB dark_matter"


# ── Public API ─────────────────────────────────────────────────────────────────


def generate_heat_map(heat_gdf: gpd.GeoDataFrame) -> folium.Map:
    """
    Create an interactive Folium map of Land Surface Temperature across Lucknow.

    Layers:
    - Heatmap gradient layer (all 10 000 points weighted by Temperature)
    - Red circle markers for hotspot points (top ``HOTSPOT_QUANTILE`` %)
    - Popup with NDVI, Temperature, building count, heat level on click

    Args:
        heat_gdf: Fully-featured GeoDataFrame (must contain ``lat``, ``lon``,
                  ``Temperature``, ``NDVI``, ``building_count``, ``heat_level``).

    Returns:
        Configured :class:`folium.Map` instance.
    """
    # Reproject to geographic CRS for Folium (expects WGS-84 lat/lon)
    gdf = _ensure_latlon(heat_gdf)

    m = folium.Map(
        location=[MAP_CENTER_LAT, MAP_CENTER_LON],
        zoom_start=MAP_ZOOM,
        tiles=_TILE,
    )

    # ── Heatmap layer ──────────────────────────────────────────────────────────
    heat_data = gdf[[COL_LAT, COL_LON, COL_TEMP]].values.tolist()
    HeatMap(
        heat_data,
        name="Temperature Heatmap",
        min_opacity=0.3,
        radius=15,
        blur=12,
        gradient={0.3: "blue", 0.5: "lime", 0.7: "orange", 1.0: "red"},
    ).add_to(m)

    # ── Hotspot markers ────────────────────────────────────────────────────────
    threshold = gdf[COL_TEMP].quantile(HOTSPOT_QUANTILE)
    hotspots = gdf[gdf[COL_TEMP] > threshold]

    hotspot_group = folium.FeatureGroup(name="Hotspots (top 10%)", show=True)
    for _, row in hotspots.iterrows():
        popup_html = _build_popup_html(row)
        folium.CircleMarker(
            location=[row[COL_LAT], row[COL_LON]],
            radius=4,
            color="#FF3300",
            fill=True,
            fill_color="#FF3300",
            fill_opacity=0.7,
            popup=folium.Popup(popup_html, max_width=250),
            tooltip=f"🌡 {row[COL_TEMP]:.2f} °C",
        ).add_to(hotspot_group)
    hotspot_group.add_to(m)

    # ── All-points layer (heat-level coloured, off by default) ────────────────
    if COL_HEAT_LEVEL in gdf.columns:
        all_group = folium.FeatureGroup(name="All Points (heat level)", show=False)
        for _, row in gdf.iterrows():
            colour = _HEAT_COLOUR.get(str(row.get(COL_HEAT_LEVEL, "Low")), "#4CAF50")
            folium.CircleMarker(
                location=[row[COL_LAT], row[COL_LON]],
                radius=2,
                color=colour,
                fill=True,
                fill_color=colour,
                fill_opacity=0.5,
                tooltip=f"{row.get(COL_HEAT_LEVEL, '')} – {row[COL_TEMP]:.2f} °C",
            ).add_to(all_group)
        all_group.add_to(m)

    # Legend + layer control
    _add_legend(m, threshold)
    folium.LayerControl(collapsed=False).add_to(m)

    logger.info(
        "Heat map generated  |  %d hotspots (T > %.2f °C)  |  %d total points",
        len(hotspots),
        threshold,
        len(gdf),
    )
    return m


def generate_cooling_map(result_gdf: gpd.GeoDataFrame) -> folium.Map:
    """
    Create a dual-layer map comparing current and post-greening temperatures.

    Layers:
    - Current temperature heatmap
    - Cooling scenario heatmap (``cooling_temp`` or ``scenario_pred_temp``)
    - Hotspot markers coloured by cooling potential

    Args:
        result_gdf: GeoDataFrame containing prediction + cooling columns.

    Returns:
        Configured :class:`folium.Map` instance.
    """
    gdf = _ensure_latlon(result_gdf)

    m = folium.Map(
        location=[MAP_CENTER_LAT, MAP_CENTER_LON],
        zoom_start=MAP_ZOOM,
        tiles=_TILE,
    )

    # Current temperature heatmap
    HeatMap(
        gdf[[COL_LAT, COL_LON, COL_TEMP]].values.tolist(),
        name="Current Temperature",
        gradient={0.3: "blue", 0.5: "yellow", 1.0: "red"},
        radius=15,
        blur=12,
        min_opacity=0.3,
    ).add_to(m)

    # Cooling scenario layer (prefer model-based over formula-based)
    cooling_col = (
        "scenario_pred_temp"
        if "scenario_pred_temp" in gdf.columns
        else COL_COOLING_TEMP
        if COL_COOLING_TEMP in gdf.columns
        else None
    )

    if cooling_col:
        HeatMap(
            gdf[[COL_LAT, COL_LON, cooling_col]].values.tolist(),
            name="Post-Greening Temperature",
            gradient={0.3: "navy", 0.5: "teal", 1.0: "lime"},
            radius=15,
            blur=12,
            min_opacity=0.3,
            show=False,
        ).add_to(m)

    # Cooling potential markers
    cooling_delta_col = (
        "model_cooling"
        if "model_cooling" in gdf.columns
        else None
    )
    if cooling_delta_col:
        cool_group = folium.FeatureGroup(name="Cooling Potential Markers", show=True)
        top_cool = gdf.nlargest(500, cooling_delta_col)
        for _, row in top_cool.iterrows():
            delta = row[cooling_delta_col]
            colour = "#00BCD4" if delta > 0.5 else "#8BC34A"
            folium.CircleMarker(
                location=[row[COL_LAT], row[COL_LON]],
                radius=4,
                color=colour,
                fill=True,
                fill_color=colour,
                fill_opacity=0.8,
                tooltip=f"Cooling: −{delta:.2f} °C",
            ).add_to(cool_group)
        cool_group.add_to(m)

    folium.LayerControl(collapsed=False).add_to(m)
    logger.info("Cooling scenario map generated.")
    return m


def save_map(m: folium.Map, path: Path) -> None:
    """
    Save a Folium map to an HTML file.

    Args:
        m:    Folium map to save.
        path: Destination path (parent directories created automatically).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    m.save(str(path))
    logger.info("Map saved → %s", path)


# ── Private helpers ────────────────────────────────────────────────────────────


def _ensure_latlon(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Re-project to EPSG:4326 and ensure lat/lon columns exist."""
    out = gdf.copy()
    if out.crs and str(out.crs).upper() != "EPSG:4326":
        out = out.to_crs(CRS_GEOGRAPHIC)
    if COL_LAT not in out.columns or COL_LON not in out.columns:
        out[COL_LON] = out.geometry.x
        out[COL_LAT] = out.geometry.y
    return out


def _build_popup_html(row: pd.Series) -> str:
    """Build a styled HTML popup string for a single map marker."""
    bc = int(row.get(COL_BUILDING_COUNT, 0))
    hl = str(row.get(COL_HEAT_LEVEL, "N/A"))
    return (
        f"<div style='font-family:sans-serif;font-size:13px;'>"
        f"<b>🌡 Temperature</b>: {row[COL_TEMP]:.2f} °C<br>"
        f"<b>🌿 NDVI</b>: {row[COL_NDVI]:.4f}<br>"
        f"<b>🏢 Buildings (100 m)</b>: {bc}<br>"
        f"<b>📊 Heat Level</b>: {hl}"
        f"</div>"
    )


def _add_legend(m: folium.Map, threshold: float) -> None:
    """Inject a simple HTML legend into the map."""
    legend_html = f"""
    <div style="
        position: fixed; bottom: 40px; left: 40px; z-index: 1000;
        background: rgba(0,0,0,0.75); padding: 14px 18px;
        border-radius: 8px; color: #fff; font-family: sans-serif;
        font-size: 13px; line-height: 1.8;
    ">
    <b>🔥 Lucknow Heat Map</b><br>
    <span style="color:#F44336;">●</span> Hotspot (T &gt; {threshold:.1f} °C)<br>
    <span style="color:#FF9800;">●</span> Medium heat<br>
    <span style="color:#4CAF50;">●</span> Low heat<br>
    <small>Data: ISRO / GEE | Model: RandomForest</small>
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))
