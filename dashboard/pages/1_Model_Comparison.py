import streamlit as st
import pandas as pd
from pathlib import Path

st.set_page_config(
    page_title="Model Comparison - ISRO UHI",
    page_icon="📊",
    layout="wide"
)

# Paths
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
CSV_PATH = ROOT_DIR / "outputs" / "reports" / "model_comparison.csv"

st.title("📊 Model Benchmarking & Comparison")
st.markdown("Compare the training time, inference speed, and evaluation metrics ($R^2$, MAE, RMSE) across the benchmarked models.")

if not CSV_PATH.exists():
    st.error(f"Model comparison file not found at `{CSV_PATH}`. Please run the benchmarking pipeline first.")
else:
    # Read the data
    df = pd.read_csv(CSV_PATH)
    
    # Sort descending by r2 just in case
    df = df.sort_values(by="r2", ascending=False).reset_index(drop=True)
    
    # Highlight the winner
    winner = df.iloc[0]
    
    st.success(f"🏆 **Pipeline Winner:** The best-performing model is **{winner['model']}** with an $R^2$ of **{winner['r2']:.4f}**.")
    
    # Showcase key cards for winner
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Winner Model R²", f"{winner['r2']:.4f}")
    with col2:
        st.metric("Winner Model MAE", f"{winner['mae']:.4f} °C")
    with col3:
        st.metric("Winner Model RMSE", f"{winner['rmse']:.4f} °C")
        
    st.markdown("---")
    
    # Display columns for table and chart
    t_col, c_col = st.columns([1, 1])
    
    with t_col:
        st.subheader("Benchmark Comparison Dataset")
        # Format df for better visual presentation
        formatted_df = df.copy()
        formatted_df.columns = [
            "Model Name", "R² Score", "MAE (°C)", "RMSE (°C)", "Train Time (s)", "Inference Time (s)"
        ]
        st.dataframe(formatted_df, use_container_width=True)
        
    with c_col:
        st.subheader("R² Comparison Plot")
        # Altair bar chart through Streamlit
        st.bar_chart(
            df,
            x="model",
            y="r2",
            color="model",
            use_container_width=True
        )

    # Inference speed comparison
    st.markdown("### Efficiency & Execution Metrics")
    speed_col1, speed_col2 = st.columns(2)
    with speed_col1:
        st.subheader("Training Duration (seconds)")
        st.bar_chart(df, x="model", y="train_time_s", use_container_width=True)
    with speed_col2:
        st.subheader("Prediction Speed (seconds)")
        st.bar_chart(df, x="model", y="predict_time_s", use_container_width=True)
