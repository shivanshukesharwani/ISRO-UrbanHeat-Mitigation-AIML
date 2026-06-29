import streamlit as st
from pathlib import Path

st.set_page_config(
    page_title="Explainable AI - ISRO UHI",
    page_icon="🧠",
    layout="wide"
)

# Paths
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
EXPLAIN_DIR = ROOT_DIR / "outputs" / "explainability"

st.title("🧠 Explainable AI (SHAP) Interpretation")
st.markdown("Interpret the machine learning model predictions using SHapley Additive exPlanations (SHAP). SHAP quantifies the exact contribution of each feature to predictions.")

# Check files exist
images = {
    "summary": EXPLAIN_DIR / "shap_summary.png",
    "bar": EXPLAIN_DIR / "shap_bar.png",
    "dep_ndvi": EXPLAIN_DIR / "dependence_ndvi.png",
    "dep_bldg": EXPLAIN_DIR / "dependence_nearest_building_distance.png",
    "waterfall": EXPLAIN_DIR / "shap_waterfall.png"
}

missing = [k for k, v in images.items() if not v.exists()]

if missing:
    st.error(f"Missing required SHAP images: {missing}. Please run the explainability pipeline first.")
else:
    # Use st.tabs to organize the plots professionally
    tab_summary, tab_bar, tab_dep, tab_waterfall = st.tabs([
        "🔍 Summary Beeswarm Plot",
        "📊 Global Feature Importance (Bar)",
        "📈 Feature Dependence Plots",
        "💧 Individual Waterfall Plot"
    ])
    
    with tab_summary:
        st.subheader("SHAP Beeswarm Summary Plot")
        st.image(str(images["summary"]), use_container_width=True)
        st.markdown("""
        **Scientific Interpretation**:
        - **Feature Position**: Features are ordered from top to bottom by global importance. `NDVI` has the highest impact, followed by `nearest_building_distance`.
        - **Color Coding**: High feature values are shown in red, and low feature values are in blue.
        - **Attribution (X-axis)**:
          - High **NDVI** (red points) has strongly negative SHAP values, showing that healthy dense vegetation decreases the temperature.
          - Low **nearest_building_distance** (blue points, indicating proximity to built-up areas) yields positive SHAP values, contributing to higher temperatures.
          - High building density and area ratios (red points) shift predictions to the right, raising temperatures.
        """)
        
    with tab_bar:
        st.subheader("Global Mean Absolute SHAP Importance")
        st.image(str(images["bar"]), use_container_width=True)
        st.markdown("""
        **Scientific Interpretation**:
        - This bar chart represents the average magnitude of a feature's impact on LST predictions.
        - `NDVI` dominates the model with a **~72.8%** global feature contribution.
        - `nearest_building_distance` contributes **~14.1%** to LST variations.
        - Built-up area metrics (building count, ratio, area) comprise the remaining **~13%** impact, representing secondary microclimatic factors.
        """)
        
    with tab_dep:
        st.subheader("Non-linear Dependence and Interaction Plots")
        
        col1, col2 = st.columns(2)
        with col1:
            st.write("**NDVI Dependence**")
            st.image(str(images["dep_ndvi"]), use_container_width=True)
            st.markdown("""
            **Interpretation**:
            - As `NDVI` increases from 0.0 to 0.2, SHAP values drop sharply from +1.0 °C to -0.5 °C, illustrating a powerful initial cooling impact.
            - Above 0.3 NDVI, the cooling effect stabilizes, suggesting that even moderate vegetation insertion provides maximum marginal cooling.
            """)
            
        with col2:
            st.write("**Nearest Building Distance Dependence**")
            st.image(str(images["dep_bldg"]), use_container_width=True)
            st.markdown("""
            **Interpretation**:
            - When buildings are within 100 meters, they exert a strong positive heating effect (+0.2 °C to +0.8 °C SHAP values).
            - As the distance increases past 200–300 meters, this heating effect drops to zero or becomes negative, suggesting built-up proximity is a highly localized heating factor.
            """)
            
    with tab_waterfall:
        st.subheader("Local Prediction Explanation: Waterfall Plot")
        st.image(str(images["waterfall"]), use_container_width=True)
        st.markdown("""
        **Scientific Interpretation**:
        - The waterfall plot shows how the model predicted the temperature of a **representative median location** step-by-step.
        - **$E[f(X)]$**: Represents the baseline average predicted temperature over the city.
        - **Red arrows** (+): Feature values that increase the predicted LST at this specific location.
        - **Blue arrows** (-): Feature values that decrease the predicted LST.
        - **$f(x)$**: The final predicted temperature for this coordinate after summing all Shapley contributions.
        """)
