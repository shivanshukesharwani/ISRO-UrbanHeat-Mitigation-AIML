"""
routes/analytics.py
===================
Route for the analytics page, displaying evaluation reports, model comparisons,
and spatial cross-validation statistics.
"""

import json
import logging
import pandas as pd
from flask import render_template
from routes import analytics_bp
from src.config import EVAL_REPORT_FILE, MODEL_COMPARISON_FILE, SPATIAL_CV_SUMMARY_FILE

logger = logging.getLogger("isro_pipeline")


@analytics_bp.route("/analytics")
def analytics():
    """Render the detailed model validation and benchmarking analytics page."""
    metrics = {}
    dataset_summary = {}
    comparisons = []
    spatial_cv = {}
    
    # 1. Load Evaluation Report
    if EVAL_REPORT_FILE.exists():
        try:
            with open(EVAL_REPORT_FILE, "r") as f:
                eval_data = json.load(f)
                metrics = eval_data.get("metrics", {})
                dataset_summary = eval_data.get("dataset_summary", {})
                # Format model type
                metrics["model_type"] = eval_data.get("model_type", "RandomForestRegressor")
        except Exception:
            logger.exception("Error loading evaluation report in analytics:")
            
    # 2. Load Model Benchmark Comparison Table
    if MODEL_COMPARISON_FILE.exists():
        try:
            df_comp = pd.read_csv(MODEL_COMPARISON_FILE)
            # Format numbers
            for col in ["r2", "mae", "rmse", "train_time_s", "predict_time_s"]:
                if col in df_comp.columns:
                    df_comp[col] = df_comp[col].round(4)
            comparisons = df_comp.to_dict(orient="records")
        except Exception:
            logger.exception("Error loading model comparison CSV in analytics:")

    # 3. Load Spatial Cross-Validation Summary
    if SPATIAL_CV_SUMMARY_FILE.exists():
        try:
            with open(SPATIAL_CV_SUMMARY_FILE, "r") as f:
                spatial_cv = json.load(f)
                # Format fields
                for k in ["mean_r2", "std_r2", "mean_mae", "std_mae", "mean_rmse", "std_rmse"]:
                    if k in spatial_cv:
                        spatial_cv[k] = round(spatial_cv[k], 4)
        except Exception:
            logger.exception("Error loading spatial CV summary in analytics:")

    # Define chart data for comparison chart
    comp_chart = {
        "models": [c["model"] for c in comparisons],
        "r2": [c["r2"] for c in comparisons],
        "rmse": [c["rmse"] for c in comparisons],
        "mae": [c["mae"] for c in comparisons],
    }

    return render_template(
        "analytics.html",
        metrics=metrics,
        dataset_summary=dataset_summary,
        comparisons=comparisons,
        spatial_cv=spatial_cv,
        comp_chart=comp_chart
    )
