import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde

# Set page config
st.set_page_config(
    page_title="Cooling Simulation - ISRO UHI",
    page_icon="❄️",
    layout="wide"
)

# Set matplotlib style for dark theme integration
plt.style.use("dark_background")
FACECOLOR = "#1c2541"
TEXTCOLOR = "#ffffff"

# Paths
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
MODEL_PATH = ROOT_DIR / "outputs" / "models" / "best_model.pkl"
DATASET_PATH = ROOT_DIR / "outputs" / "reports" / "engineered_dataset.csv"

# Feature Columns from src.config
FEATURE_COLUMNS = [
    "NDVI",
    "building_count",
    "building_density",
    "total_building_area",
    "mean_building_area",
    "max_building_area",
    "nearest_building_distance",
    "building_area_ratio"
]

st.title("❄️ Urban Greening & Cooling Scenario Simulator")
st.markdown("Use this interactive simulator to model the temperature mitigation effect of increasing vegetation (NDVI) across Lucknow. This leverages the benchmarked RandomForestRegressor model.")

if not MODEL_PATH.exists() or not DATASET_PATH.exists():
    st.error("Missing required best model pkl or engineered dataset CSV. Please run the training pipeline first.")
else:
    # Load model and dataset
    @st.cache_resource
    def load_model():
        return joblib.load(MODEL_PATH)
        
    @st.cache_data
    def load_data():
        return pd.read_csv(DATASET_PATH)
        
    model = load_model()
    df = load_data()
    
    # Check that all features are in the dataframe
    missing_cols = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing_cols:
        st.error(f"Missing required columns in dataset: {missing_cols}")
    else:
        # Simulator Settings
        st.subheader("Scenario Parameters")
        
        col_slider, col_info = st.columns([2, 1])
        
        with col_slider:
            ndvi_increase = st.slider(
                "Select NDVI Increase delta (Greening intensity):",
                min_value=0.00,
                max_value=0.50,
                value=0.10,
                step=0.01,
                help="A value of 0.10 represents a 10% absolute increase in greenness index across all geolocated points."
            )
            
        with col_info:
            st.info(f"💡 **Cooling Coefficient**: A +{ndvi_increase:.2f} NDVI increase corresponds to adding vegetation canopy, cool roofs, or parkland cover to built-up areas.")
            
        # Run Simulation
        with st.spinner("Calculating cooling predictions..."):
            # Original predictions
            X_orig = df[FEATURE_COLUMNS]
            pred_orig = model.predict(X_orig)
            
            # Scenario predictions
            X_scenario = X_orig.copy()
            X_scenario["NDVI"] = (X_scenario["NDVI"] + ndvi_increase).clip(upper=1.0)
            pred_scenario = model.predict(X_scenario)
            
            # Compute cooling delta
            cooling_effect = pred_orig - pred_scenario
            avg_cooling = cooling_effect.mean()
            max_cooling = cooling_effect.max()
            
        st.markdown("---")
        
        # Display Simulation Results
        st.subheader("Simulation Performance Results")
        
        res_col1, res_col2, res_col3 = st.columns(3)
        with res_col1:
            st.metric(
                label="Average Simulated Cooling",
                value=f"{avg_cooling:.4f} °C",
                delta=f"-{avg_cooling:.4f} °C" if avg_cooling > 0 else "0.0000 °C",
                delta_color="inverse"
            )
        with res_col2:
            st.metric(
                label="Maximum cooling at single point",
                value=f"{max_cooling:.4f} °C"
            )
        with res_col3:
            st.metric(
                label="Greened Dataset Size",
                value=f"{len(df):,} locations"
            )
            
        # Plotting
        st.markdown("---")
        plot_col1, plot_col2 = st.columns(2)
        
        with plot_col1:
            st.subheader("Cooling Effect Distribution (Mitigation Magnitude)")
            fig, ax = plt.subplots(figsize=(8, 5))
            fig.patch.set_facecolor(FACECOLOR)
            ax.set_facecolor(FACECOLOR)
            
            # Matplotlib histogram
            counts, bins, patches = ax.hist(
                cooling_effect,
                bins=30,
                color="#ff7f0e",
                alpha=0.6,
                edgecolor="none"
            )
            
            # Fit KDE to overlay
            if len(np.unique(cooling_effect)) > 1:
                try:
                    kde = gaussian_kde(cooling_effect)
                    x_grid = np.linspace(cooling_effect.min(), cooling_effect.max(), 200)
                    bin_width = bins[1] - bins[0]
                    # Scale KDE to match histogram frequency
                    scaled_kde = kde(x_grid) * len(cooling_effect) * bin_width
                    ax.plot(x_grid, scaled_kde, color="#ff7f0e", linewidth=2)
                except Exception:
                    pass
            
            ax.set_title("Distribution of Temperature Reductions", color=TEXTCOLOR)
            ax.set_xlabel("Cooling Effect (°C)", color=TEXTCOLOR)
            ax.set_ylabel("Frequency", color=TEXTCOLOR)
            ax.grid(True, linestyle="--", alpha=0.3)
            
            # Adjust tick colors
            ax.tick_params(colors=TEXTCOLOR)
            
            st.pyplot(fig)
            plt.close(fig)
            
        with plot_col2:
            st.subheader("Temperature Distribution: Before vs After Greening")
            fig, ax = plt.subplots(figsize=(8, 5))
            fig.patch.set_facecolor(FACECOLOR)
            ax.set_facecolor(FACECOLOR)
            
            # Fit KDEs for Before vs After LST
            x_min = min(pred_orig.min(), pred_scenario.min())
            x_max = max(pred_orig.max(), pred_scenario.max())
            x_grid = np.linspace(x_min, x_max, 200)
            
            try:
                kde_orig = gaussian_kde(pred_orig)
                kde_scenario = gaussian_kde(pred_scenario)
                
                ax.plot(x_grid, kde_orig(x_grid), label="Original Predicted LST", color="#e03e3e", linewidth=2)
                ax.fill_between(x_grid, 0, kde_orig(x_grid), color="#e03e3e", alpha=0.3)
                
                ax.plot(x_grid, kde_scenario(x_grid), label="Greened Scenario LST", color="#2ca02c", linewidth=2)
                ax.fill_between(x_grid, 0, kde_scenario(x_grid), color="#2ca02c", alpha=0.3)
            except Exception:
                # Fallback to histograms if KDE fitting fails
                ax.hist(pred_orig, bins=30, alpha=0.4, label="Original Predicted LST", color="#e03e3e")
                ax.hist(pred_scenario, bins=30, alpha=0.4, label="Greened Scenario LST", color="#2ca02c")
            
            ax.set_title("LST Density Distribution Curve", color=TEXTCOLOR)
            ax.set_xlabel("Predicted Land Surface Temperature (°C)", color=TEXTCOLOR)
            ax.set_ylabel("Density", color=TEXTCOLOR)
            ax.grid(True, linestyle="--", alpha=0.3)
            ax.legend(facecolor=FACECOLOR, edgecolor=TEXTCOLOR, loc="upper right")
            
            # Adjust tick colors
            ax.tick_params(colors=TEXTCOLOR)
            
            st.pyplot(fig)
            plt.close(fig)
            
        # Scientific Insight Box
        st.markdown("""
        > ℹ️ **Scientific Insight**: Notice how the temperature distribution curves shift leftward (colder) after greening. 
        > The model predicts a non-linear cooling impact, which highlights how urban forestry interventions can successfully flatten LST peaks, directly reducing heat exposure risk in dense urban zones.
        """)
