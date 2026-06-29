"""
routes/dashboard.py
===================
Route for the main dashboard page, providing metrics and histogram data for Chart.js.
"""

import json
import logging
import numpy as np
from flask import render_template
from routes import dashboard_bp
from services.model_service import get_geo_dataset
from src.config import COL_TEMP, COL_NDVI, COL_HEAT_LEVEL, EVAL_REPORT_FILE

logger = logging.getLogger("isro_pipeline")


@dashboard_bp.route("/dashboard")
def dashboard():
    """Render the dashboard containing KPI cards and analytics charts."""
    try:
        gdf = get_geo_dataset()
        
        # Calculate KPI statistics
        total_points = len(gdf)
        avg_temp = float(gdf[COL_TEMP].mean())
        max_temp = float(gdf[COL_TEMP].max())
        avg_ndvi = float(gdf[COL_NDVI].mean())
        
        # Calculate hotspot counts (top 10% temperature)
        threshold = gdf[COL_TEMP].quantile(0.90)
        hotspot_count = int((gdf[COL_TEMP] > threshold).sum())
        
        # Building statistics
        avg_building_count = float(gdf["building_count"].mean())
        total_buildings = int(gdf["building_count"].sum())
        
        # Cooling potential (mean reduction from evaluation report)
        cooling_potential = 0.9852  # default fallback
        if EVAL_REPORT_FILE.exists():
            try:
                with open(EVAL_REPORT_FILE, "r") as f:
                    eval_data = json.load(f)
                    cooling_potential = eval_data.get("dataset_summary", {}).get("cooling_reduction", {}).get("mean_reduction_celsius", cooling_potential)
            except Exception:
                pass
                
        # 1. Temperature Histogram data
        temp_counts, temp_edges = np.histogram(gdf[COL_TEMP].dropna(), bins=15)
        temp_labels = [f"{temp_edges[i]:.1f}°C - {temp_edges[i+1]:.1f}°C" for i in range(len(temp_counts))]
        
        # 2. NDVI Histogram data
        ndvi_counts, ndvi_edges = np.histogram(gdf[COL_NDVI].dropna(), bins=15)
        ndvi_labels = [f"{ndvi_edges[i]:.2f} - {ndvi_edges[i+1]:.2f}" for i in range(len(ndvi_counts))]
        
        # 3. Heat Level counts
        heat_level_counts = gdf[COL_HEAT_LEVEL].value_counts().to_dict()
        # Sort by standard ordering: Low, Medium, High
        pie_labels = ["Low", "Medium", "High"]
        pie_data = [int(heat_level_counts.get(lvl, 0)) for lvl in pie_labels]
        
        metrics = {
            "total_points": total_points,
            "avg_temp": round(avg_temp, 2),
            "max_temp": round(max_temp, 2),
            "avg_ndvi": round(avg_ndvi, 3),
            "hotspot_count": hotspot_count,
            "avg_building_count": round(avg_building_count, 1),
            "total_buildings": total_buildings,
            "cooling_potential": round(cooling_potential, 3),
        }
        
        chart_data = {
            "temp_labels": temp_labels,
            "temp_data": [int(x) for x in temp_counts],
            "ndvi_labels": ndvi_labels,
            "ndvi_data": [int(x) for x in ndvi_counts],
            "pie_labels": pie_labels,
            "pie_data": pie_data,
        }
        
        return render_template("dashboard.html", metrics=metrics, chart_data=chart_data)
        
    except Exception as e:
        logger.exception("Error loading dashboard data:")
        return f"Error loading dashboard: {str(e)}", 500
