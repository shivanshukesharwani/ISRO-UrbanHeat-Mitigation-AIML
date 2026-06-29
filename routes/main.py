"""
routes/main.py
==============
Routes for home page, map loading, file downloads, and run-analysis trigger.
"""

import logging
import time
from pathlib import Path
from flask import render_template, send_from_directory, jsonify, current_app
from routes import main_bp
from services.model_service import get_model, get_geo_dataset
from src.prediction import batch_prediction, export_predictions
from src.visualization import generate_heat_map, save_map
from src.config import (
    PROJECT_ROOT,
    OUTPUT_DIR,
    REPORT_DIR,
    MODEL_DIR,
    MAP_DIR,
    PREDICTIONS_FILE,
    HEAT_MAP_FILE,
)

logger = logging.getLogger("isro_pipeline")


@main_bp.route("/")
def home():
    """Render the landing page."""
    return render_template("home.html")


@main_bp.route("/heatmap")
def heatmap():
    """Render the interactive heatmap page."""
    return render_template("heatmap.html")


@main_bp.route("/reports")
def reports():
    """Render the downloads and reports page."""
    return render_template("reports.html")


@main_bp.route("/about")
def about():
    """Render the Project About/Info page."""
    return render_template("about.html")


@main_bp.route("/run-analysis", methods=["POST"])
def run_analysis():
    """
    Trigger the prediction and mapping stage of the pipeline.
    Uses the cached dataset and model to perform batch prediction and map generation.
    Returns the execution logs and status.
    """
    start_time = time.time()
    try:
        model = get_model()
        gdf = get_geo_dataset()
        
        # 1. Batch Prediction
        logger.info("Web App: Triggering batch prediction...")
        result_gdf = batch_prediction(model, gdf)
        
        # 2. Export predictions
        logger.info("Web App: Exporting predictions...")
        export_predictions(result_gdf, PREDICTIONS_FILE)
        
        # 3. Generate and save the heatmap
        logger.info("Web App: Generating heat map...")
        m = generate_heat_map(result_gdf)
        save_map(m, HEAT_MAP_FILE)
        
        duration = time.time() - start_time
        
        logs = [
            "Initializing pipeline execution from Web API...",
            f"Successfully loaded Best Model (Random Forest) in memory.",
            f"Retrieved cached geolocated dataset: {len(gdf)} points.",
            "Executed batch temperature predictions on all spatial zones.",
            f"Exported prediction records to {PREDICTIONS_FILE.name}.",
            f"Regenerated interactive Lucknow Heat Map at {HEAT_MAP_FILE.name}.",
            f"Pipeline step executed successfully in {duration:.2f} seconds."
        ]
        
        return jsonify({
            "success": True,
            "message": "Analysis pipeline executed successfully.",
            "logs": logs,
            "duration": f"{duration:.2f}s"
        })
    except Exception as e:
        logger.exception("Error during web analysis run:")
        return jsonify({
            "success": False,
            "message": f"Pipeline failure: {str(e)}",
            "logs": [f"Error: {str(e)}"]
        }), 500


@main_bp.route("/maps/<path:filename>")
def serve_maps(filename):
    """Serve the Folium HTML maps directly from the outputs/maps directory."""
    return send_from_directory(str(MAP_DIR), filename)


@main_bp.route("/download/<string:file_type>")
def download_file(file_type):
    """
    Download pipeline reports, predictions, geojson datasets, or models.
    """
    file_mapping = {
        "evaluation": (REPORT_DIR, "evaluation_report.json"),
        "predictions_csv": (REPORT_DIR, "predictions.csv"),
        "predictions_geojson": (REPORT_DIR, "predictions.geojson"),
        "dataset": (REPORT_DIR, "engineered_dataset.csv"),
        "model": (MODEL_DIR, "best_model.pkl"),
        "heatmap": (MAP_DIR, "lucknow_heat_map.html"),
        "cooling_map": (MAP_DIR, "lucknow_cooling_map.html"),
        "user_predictions": (REPORT_DIR, "user_predictions.csv"),
    }
    
    if file_type not in file_mapping:
        return "Requested file not found", 404
        
    directory, filename = file_mapping[file_type]
    file_path = directory / filename
    
    if not file_path.exists():
        return f"File {filename} does not exist. Please run the analysis first.", 404
        
    return send_from_directory(str(directory), filename, as_attachment=True)
