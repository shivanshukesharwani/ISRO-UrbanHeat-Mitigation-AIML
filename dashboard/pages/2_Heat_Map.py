import streamlit as st
import streamlit.components.v1 as components
import base64
from pathlib import Path

st.set_page_config(
    page_title="Heat Map - ISRO UHI",
    page_icon="🗺️",
    layout="wide"
)

# Paths
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
MAP_PATH = ROOT_DIR / "outputs" / "maps" / "lucknow_heat_map.html"

st.title("🗺️ Lucknow Urban Heat Hotspot Map")
st.markdown("Explore the interactive geolocated map showing the land surface temperature hotspots in Lucknow. Hotspots represent points in the top 10% of LST.")

if not MAP_PATH.exists():
    st.error(f"Lucknow Heat Map file not found at `{MAP_PATH}`. Please run the training pipeline first.")
else:
    # Read HTML content
    with open(MAP_PATH, "r", encoding="utf-8") as f:
        html_content = f.read()
        
    # Fullscreen link using Data URI
    b64_map = base64.b64encode(html_content.encode('utf-8')).decode('utf-8')
    button_html = f"""
    <div style="margin-bottom: 20px;">
        <a href="data:text/html;base64,{b64_map}" target="_blank" style="text-decoration: none;">
            <button style="
                background-color: #ff7f0e;
                border: none;
                color: white;
                padding: 10px 24px;
                text-align: center;
                text-decoration: none;
                display: inline-block;
                font-size: 16px;
                font-weight: bold;
                border-radius: 4px;
                cursor: pointer;
                box-shadow: 0 4px 6px rgba(0,0,0,0.1);
                transition: background-color 0.2s;
            "
            onmouseover="this.style.backgroundColor='#e06f0d'"
            onmouseout="this.style.backgroundColor='#ff7f0e'"
            >
                Open Fullscreen Map in New Tab ↗
            </button>
        </a>
    </div>
    """
    st.markdown(button_html, unsafe_allow_html=True)
    
    # Embed the Folium map
    st.subheader("Interactive GIS Viewer")
    components.html(html_content, height=700, scrolling=True)
    
    st.info("💡 **Navigation Tip**: You can zoom in, pan, and hover over specific markers to view coordinates, original temperatures, and building counts in the 500-meter buffer radius.")
