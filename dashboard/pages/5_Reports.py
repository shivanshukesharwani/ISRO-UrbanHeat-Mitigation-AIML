import streamlit as st
from pathlib import Path

st.set_page_config(
    page_title="Reports & Downloads - ISRO UHI",
    page_icon="📥",
    layout="wide"
)

# Paths
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
REPORTS_DIR = ROOT_DIR / "outputs" / "reports"

# Files dictionary
reports = {
    "Model Evaluation JSON (Metrics & Feature Importances)": {
        "path": REPORTS_DIR / "evaluation_report.json",
        "mime": "application/json",
        "filename": "evaluation_report.json"
    },
    "Model Comparison CSV (Benchmark Results)": {
        "path": REPORTS_DIR / "model_comparison.csv",
        "mime": "text/csv",
        "filename": "model_comparison.csv"
    },
    "Batch Predictions CSV (Predictions & Cooling Scenarios)": {
        "path": REPORTS_DIR / "predictions.csv",
        "mime": "text/csv",
        "filename": "predictions.csv"
    },
    "Spatial CV Results CSV (Per-Fold Statistics)": {
        "path": REPORTS_DIR / "spatial_cv_results.csv",
        "mime": "text/csv",
        "filename": "spatial_cv_results.csv"
    },
    "Spatial CV Summary JSON": {
        "path": REPORTS_DIR / "spatial_cv_summary.json",
        "mime": "application/json",
        "filename": "spatial_cv_summary.json"
    },
    "SHAP Analysis Markdown Report": {
        "path": ROOT_DIR / "SHAP_REPORT.md",
        "mime": "text/markdown",
        "filename": "SHAP_REPORT.md"
    },
    "Spatial CV Evaluation Markdown Report": {
        "path": ROOT_DIR / "SPATIAL_CV_REPORT.md",
        "mime": "text/markdown",
        "filename": "SPATIAL_CV_REPORT.md"
    }
}

st.title("📥 Reports & Dataset Downloads")
st.markdown("Download raw datasets, predictions, cross-validation runs, and scientific markdown reports directly from the pipeline outputs.")

st.markdown("---")

# Render download buttons in a professional layout
for title, info in reports.items():
    path = info["path"]
    
    col_text, col_btn = st.columns([3, 1])
    
    with col_text:
        st.markdown(f"##### 📄 {title}")
        if path.exists():
            # Get file size in KB
            size_kb = path.stat().st_size / 1024
            st.write(f"Filename: `{info['filename']}` | Size: `{size_kb:.2f} KB` | Status: ✅ **Ready for download**")
        else:
            st.write(f"Filename: `{info['filename']}` | Status: ❌ **File not generated on disk**")
            
    with col_btn:
        if path.exists():
            try:
                with open(path, "rb") as f:
                    file_data = f.read()
                st.download_button(
                    label="Download File ⬇️",
                    data=file_data,
                    file_name=info["filename"],
                    mime=info["mime"],
                    key=info["filename"]
                )
            except Exception as e:
                st.error(f"Error reading file: {e}")
        else:
            st.button("File Not Found", disabled=True, key=info["filename"] + "_disabled")
            
    st.markdown("<hr style='margin: 10px 0; border: none; border-top: 1px solid #1c2541;' />", unsafe_allow_html=True)
