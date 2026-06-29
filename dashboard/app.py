import streamlit as st
import json
import pandas as pd
from pathlib import Path

# Set page config
st.set_page_config(
    page_title="ISRO Urban Heat Mitigation App",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Paths
ROOT_DIR = Path(__file__).resolve().parent.parent
EVAL_REPORT_PATH = ROOT_DIR / "outputs" / "reports" / "evaluation_report.json"
SPATIAL_CV_SUMMARY_PATH = ROOT_DIR / "outputs" / "reports" / "spatial_cv_summary.json"

# Load data dynamically
best_model = "RandomForestRegressor"
benchmark_r2 = 0.3758
spatial_r2 = 0.3586
mae = 0.9988
rmse = 1.2999
dataset_size = 10000
num_features = 8

if EVAL_REPORT_PATH.exists():
    try:
        with open(EVAL_REPORT_PATH, "r", encoding="utf-8") as f:
            eval_data = json.load(f)
            best_model = eval_data.get("model_type", best_model)
            # Find RandomForest metrics in comparison_results
            for res in eval_data.get("comparison_results", []):
                if res.get("model") == "RandomForest":
                    benchmark_r2 = res.get("r2", benchmark_r2)
                    mae = res.get("mae", mae)
                    rmse = res.get("rmse", rmse)
            dataset_size = eval_data.get("dataset_summary", {}).get("total_points", dataset_size)
    except Exception:
        pass

if SPATIAL_CV_SUMMARY_PATH.exists():
    try:
        with open(SPATIAL_CV_SUMMARY_PATH, "r", encoding="utf-8") as f:
            cv_data = json.load(f)
            spatial_r2 = cv_data.get("mean_r2", spatial_r2)
            num_features = len(cv_data.get("features", []))
    except Exception:
        pass

# Sidebar
st.sidebar.markdown("""
<div style='text-align: center; margin-bottom: 20px;'>
    <h2 style='color: #ff7f0e; margin: 0;'>🛰️ ISRO UHI</h2>
    <p style='font-size: 0.9rem; color: #a0aec0; margin: 5px 0 0 0;'>Urban Heat Mitigation Project</p>
</div>
""", unsafe_allow_html=True)

st.sidebar.header("Navigation")

st.sidebar.subheader("Project Info")
st.sidebar.info("""
** Lucknow LST Analysis **
This project builds a machine learning pipeline to analyze and mitigate the Urban Heat Island (UHI) effect in Lucknow using NDVI and building proximity parameters.
""")

st.sidebar.subheader("Dataset Statistics")
st.sidebar.write(f"- **Total Points:** {dataset_size:,}")
st.sidebar.write("- **Area Covered:** Lucknow Municipal Area")
st.sidebar.write(f"- **Features:** {num_features} numeric indicators")

st.sidebar.subheader("Model Information")
st.sidebar.write(f"- **Winning Estimator:** `{best_model}`")
st.sidebar.write("- **Framework:** scikit-learn & SHAP")

# App Header
st.title("🛰️ ISRO Urban Heat Mitigation using AI & GIS")
st.markdown("### Lucknow Land Surface Temperature (LST) Analysis & Cooling Simulator")

st.markdown("---")

# KPI Cards using Streamlit columns
st.markdown("<h3 style='color: #ff7f0e;'>Core Model Performance Metrics</h3>", unsafe_allow_html=True)

kpi_cols = st.columns(5)

with kpi_cols[0]:
    st.metric(
        label="Best Performing Model",
        value=best_model.replace("Regressor", ""),
        help="Model selected based on multi-model benchmark comparison."
    )

with kpi_cols[1]:
    st.metric(
        label="Benchmark R²",
        value=f"{benchmark_r2:.4f}",
        help="Coefficient of determination on the random-split validation set."
    )

with kpi_cols[2]:
    st.metric(
        label="Spatial CV Mean R²",
        value=f"{spatial_r2:.4f}",
        help="Research-grade Spatial CV evaluation (GroupKFold) representing real-world generalization."
    )

with kpi_cols[3]:
    st.metric(
        label="MAE (Mean Absolute Error)",
        value=f"{mae:.4f} °C",
        help="Average magnitude of predictions deviation from ground truth LST."
    )

with kpi_cols[4]:
    st.metric(
        label="RMSE (Root Mean Squared Error)",
        value=f"{rmse:.4f} °C",
        help="Standard deviation of residuals, penalizing larger errors."
    )

# Second row of KPIs
st.markdown("<h3 style='color: #ff7f0e;'>Dataset & Feature Configuration</h3>", unsafe_allow_html=True)

feat_cols = st.columns(2)

with feat_cols[0]:
    st.metric(
        label="Total Dataset Size",
        value=f"{dataset_size:,} locations",
        help="Total geolocated temperature and built-up samples analyzed."
    )

with feat_cols[1]:
    st.metric(
        label="Number of Features",
        value=f"{num_features} columns",
        help="Input parameters (NDVI + 7 building proximity metrics)."
    )

st.markdown("---")

# Main content description
st.markdown("""
### Welcome to the ISRO Urban Heat Island (UHI) Mitigation Dashboard
Use the navigation sidebar to explore different pipeline modules:
- **1. Model Comparison**: Benchmarking of RandomForest, ExtraTrees, GBT, and XGBoost models.
- **2. Heat Map**: GIS visualization of hot spots and Lucknow's spatial temperature gradients.
- **3. Cooling Simulation**: Scenario simulator to increase vegetation coverage (NDVI) and predict the cooling impact.
- **4. SHAP Analysis**: Detailed Explainable AI (XAI) feature contribution graphs.
- **5. Reports**: Download pipeline datasets, validation reports, and explainability summaries.
""")
