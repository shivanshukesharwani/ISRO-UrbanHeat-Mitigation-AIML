"""
routes/explainability.py
========================
Route for explainable AI (SHAP) page, parsing feature importances
and serving generated SHAP visualization figures.
"""

import logging
import pandas as pd
from flask import render_template, send_from_directory, abort
from routes import explainability_bp
from src.config import FEATURE_IMPORTANCE_FILE, EXPLAINABILITY_DIR

logger = logging.getLogger("isro_pipeline")


@explainability_bp.route("/explainability")
def explainability():
    """Render the Explainable AI (XAI) page showing feature importance and SHAP analysis."""
    importances = []
    
    # Load Feature Importance
    if FEATURE_IMPORTANCE_FILE.exists():
        try:
            df = pd.read_csv(FEATURE_IMPORTANCE_FILE)
            # Sort descending and round values
            df = df.sort_values(by="importance", ascending=False)
            df["importance"] = df["importance"].round(4)
            importances = df.to_dict(orient="records")
        except Exception:
            logger.exception("Error loading feature importance in explainability:")
            
    # Chart.js data
    chart_data = {
        "features": [imp["feature"] for imp in importances],
        "values": [imp["importance"] for imp in importances]
    }
            
    return render_template(
        "explainability.html",
        importances=importances,
        chart_data=chart_data
    )


@explainability_bp.route("/explainability/image/<string:filename>")
def serve_shap_image(filename):
    """Serve the static PNG SHAP plots directly from outputs/explainability/."""
    # Prevent directory traversal attacks
    if "/" in filename or "\\" in filename:
        abort(404)
        
    image_path = EXPLAINABILITY_DIR / filename
    if not image_path.exists():
        abort(404)
        
    return send_from_directory(str(EXPLAINABILITY_DIR), filename)
