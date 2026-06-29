"""
routes/predict.py
=================
Route for the prediction page, supporting CSV uploads, batch model predictions,
and exporting prediction results.
"""

import logging
from pathlib import Path
import pandas as pd
from flask import render_template, request, jsonify, send_from_directory
from routes import predict_bp
from services.model_service import run_prediction_on_csv
from src.config import REPORT_DIR

logger = logging.getLogger("isro_pipeline")

USER_PREDS_FILE = REPORT_DIR / "user_predictions.csv"


@predict_bp.route("/predict")
def predict_page():
    """Render the upload and prediction panel."""
    return render_template("predict.html")


@predict_bp.route("/predict/upload", methods=["POST"])
def upload_csv():
    """
    Handle CSV upload, validate inputs, run predictions,
    save results to user_predictions.csv, and return JSON preview.
    """
    if "file" not in request.files:
        return jsonify({"success": False, "message": "No file uploaded."}), 400
        
    file = request.files["file"]
    if file.filename == "":
        return jsonify({"success": False, "message": "No file selected."}), 400
        
    if not file.filename.endswith(".csv"):
        return jsonify({"success": False, "message": "Only CSV files are supported."}), 400
        
    try:
        df = pd.read_csv(file)
        
        # Run prediction service
        result_df, success, msg = run_prediction_on_csv(df)
        
        if not success:
            return jsonify({"success": False, "message": msg}), 400
            
        # Ensure report dir exists and save predictions
        REPORT_DIR.mkdir(parents=True, exist_ok=True)
        result_df.to_csv(USER_PREDS_FILE, index=False)
        logger.info("Saved user prediction results to %s", USER_PREDS_FILE)
        
        # Convert preview data (first 50 rows) to dictionary
        preview_df = result_df.head(50)
        # Convert nan/inf to None for JSON compliance
        preview_df = preview_df.replace({float('nan'): None, float('inf'): None, float('-inf'): None})
        
        columns = preview_df.columns.tolist()
        records = preview_df.to_dict(orient="records")
        
        return jsonify({
            "success": True,
            "message": f"Successfully predicted temperatures for {len(result_df)} points.",
            "total_points": len(result_df),
            "columns": columns,
            "preview": records
        })
        
    except Exception as e:
        logger.exception("Error processing uploaded CSV:")
        return jsonify({"success": False, "message": f"Error parsing CSV: {str(e)}"}), 500
