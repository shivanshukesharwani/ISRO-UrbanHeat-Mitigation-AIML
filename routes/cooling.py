"""
routes/cooling.py
=================
Route for the cooling simulation page and the AJAX API endpoint for running scenarios.
"""

import logging
import time
import numpy as np
from flask import render_template, request, jsonify
from routes import cooling_bp
from services.model_service import run_cooling_simulation
from services.map_service import generate_and_save_simulated_cooling_map
from src.config import COL_PREDICTED_TEMP

logger = logging.getLogger("isro_pipeline")


@cooling_bp.route("/cooling")
def cooling_page():
    """Render the cooling simulation page with default values."""
    return render_template("cooling.html")


@cooling_bp.route("/cooling/simulate", methods=["POST"])
def simulate():
    """
    Run the cooling simulation based on AJAX parameters,
    regenerate the Folium map, and return stats & chart data.
    """
    try:
        data = request.get_json() or {}
        
        # Extract inputs (defaults match baseline)
        ndvi_increase = float(data.get("ndvi_increase", 0.0))
        tree_plantation = float(data.get("tree_plantation", 0.0))
        green_roof = float(data.get("green_roof", 0.0))
        cool_roof = float(data.get("cool_roof", 0.0))
        reflective_surface = float(data.get("reflective_surface", 0.0))
        water_body = float(data.get("water_body", 0.0))
        
        # Run model simulation
        result_gdf, summary = run_cooling_simulation(
            ndvi_increase=ndvi_increase,
            tree_plantation=tree_plantation,
            green_roof=green_roof,
            cool_roof=cool_roof,
            reflective_surface=reflective_surface,
            water_body=water_body
        )
        
        # Regenerate Folium map and get its filename
        map_filename = generate_and_save_simulated_cooling_map(result_gdf)
        
        # Prepare charts data
        # 1. Cooling magnitude distribution
        cooling_effect = result_gdf["model_cooling"].values
        cool_counts, cool_edges = np.histogram(cooling_effect, bins=15)
        cool_labels = [f"{cool_edges[i]:.2f}°C - {cool_edges[i+1]:.2f}°C" for i in range(len(cool_counts))]
        
        # 2. Before vs After comparison histogram
        pred_orig = result_gdf[COL_PREDICTED_TEMP].values
        pred_sim = result_gdf["scenario_pred_temp"].values
        
        # Define common bins to align the overlay chart
        min_temp = min(pred_orig.min(), pred_sim.min())
        max_temp = max(pred_orig.max(), pred_sim.max())
        bins = np.linspace(min_temp, max_temp, 20)
        
        orig_counts, _ = np.histogram(pred_orig, bins=bins)
        sim_counts, _ = np.histogram(pred_sim, bins=bins)
        comp_labels = [f"{bins[i]:.1f}°C - {bins[i+1]:.1f}°C" for i in range(len(orig_counts))]
        
        # Add map URL cache buster
        map_url = f"/maps/{map_filename}?t={int(time.time())}"
        
        response = {
            "success": True,
            "summary": {
                "original_avg_temp": round(summary["original_avg_temp"], 2),
                "predicted_avg_temp": round(summary["predicted_avg_temp"], 2),
                "simulated_avg_temp": round(summary["simulated_avg_temp"], 2),
                "avg_cooling": round(summary["avg_cooling"], 2),
                "max_cooling": round(summary["max_cooling"], 2),
                "delta_ndvi": round(summary["delta_ndvi"], 3),
                "direct_cooling_offset": round(summary["direct_cooling_offset"], 2),
            },
            "charts": {
                "cool_labels": cool_labels,
                "cool_data": [int(x) for x in cool_counts],
                "comp_labels": comp_labels,
                "orig_data": [int(x) for x in orig_counts],
                "sim_data": [int(x) for x in sim_counts],
            },
            "map_url": map_url
        }
        return jsonify(response)
        
    except Exception as e:
        logger.exception("Error running cooling simulation API:")
        return jsonify({
            "success": False,
            "message": f"Simulation failed: {str(e)}"
        }), 500
