# ISRO Urban Heat Mitigation – ML Pipeline

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://python.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange?logo=scikit-learn)](https://scikit-learn.org)
[![Folium](https://img.shields.io/badge/Folium-0.15%2B-green)](https://python-visualization.github.io/folium/)
[![GeoPandas](https://img.shields.io/badge/GeoPandas-0.14%2B-teal)](https://geopandas.org)

---

## Project Overview

This project analyses **Urban Heat Island (UHI)** patterns in **Lucknow, India** using:

- **Land Surface Temperature (LST)** derived from Google Earth Engine
- **NDVI (Normalised Difference Vegetation Index)** as a greenness indicator
- **OpenStreetMap building footprints** for urban morphology features
- **Random Forest regression** to model the LST ↔ NDVI ↔ building density relationship
- **Interactive Folium maps** for spatial visualisation of hotspots and cooling scenarios

---

## Problem Statement

Rapid urbanisation in Indian cities creates **Urban Heat Islands** — zones of elevated surface temperature caused by dense construction, reduced vegetation, and heat-absorbing materials. This project quantifies:

1. Where are Lucknow's heat hotspots?
2. How does vegetation (NDVI) and building density relate to surface temperature?
3. What cooling effect could targeted greening interventions achieve?

---

## Architecture

```
data/ ──────────────────────────────────────────────────────────
  Lucknow_Heat_Dataset.csv   10 000-point GEE export (LST, NDVI)
  export.geojson             OSM building footprints for Lucknow

src/ ────────────────────────────────────────────────────────────
  config.py                  All paths, CRS, model parameters
  utils.py                   Logging, directory setup, helpers
  data_loader.py             load_dataset / load_building_data
  feature_engineering.py     Spatial join → building_count, heat_level
  train_model.py             get_model / train / evaluate / save / load
  evaluation.py              Metrics, feature importance, dataset summary
  prediction.py              Batch predict + cooling scenario + export
  visualization.py           Folium heat map + cooling map

outputs/ ────────────────────────────────────────────────────────
  models/                    Trained model (.pkl)
  maps/                      Interactive HTML maps
  reports/                   Evaluation JSON, feature importance CSV,
                             predictions CSV + GeoJSON

main.py ─────────────────────────────────────────────────────────
  CLI entry-point (--train | --predict | --map | --all)

notebooks/ ──────────────────────────────────────────────────────
  01_data_loading.ipynb
  02_building_density.ipynb
  03_feature_engineering.ipynb
  04_ml_model.ipynb
  05_building_density_feature.ipynb
  07_cooling_scenarios.ipynb
```

---

## Folder Structure

```
ISRO/
├── data/
│   ├── Lucknow_Heat_Dataset.csv
│   └── export.geojson
├── notebooks/
│   ├── 01_data_loading.ipynb
│   ├── 02_building_density.ipynb
│   ├── 03_feature_engineering.ipynb
│   ├── 04_ml_model.ipynb
│   ├── 05_building_density_feature.ipynb
│   └── 07_cooling_scenarios.ipynb
├── outputs/
│   ├── maps/
│   ├── models/
│   └── reports/
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_loader.py
│   ├── evaluation.py
│   ├── feature_engineering.py
│   ├── prediction.py
│   ├── train_model.py
│   ├── utils.py
│   └── visualization.py
├── logs/
│   └── pipeline.log
├── main.py
├── requirements.txt
├── README.md
├── CHANGELOG.md
└── PROJECT_STATUS.md
```

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/ISRO-UrbanHeat-Mitigation-AIML.git
cd ISRO-UrbanHeat-Mitigation-AIML
```

### 2. Create a virtual environment

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate


# macOS / Linux
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Verify data files are present

```
data/Lucknow_Heat_Dataset.csv   (~1.2 MB)
data/export.geojson             (~9.0 MB)
```

---

## Usage

### Run the complete pipeline

```bash
python main.py --all
```

### Individual stages

```bash
python main.py --train      # Feature engineering + model training + evaluation
python main.py --predict    # Load model + batch predictions + cooling scenario
python main.py --map        # Generate interactive HTML maps
```

### Combined flags

```bash
python main.py --train --map   # Train then immediately generate maps
```

### Outputs

| File | Description |
|---|---|
| `outputs/models/random_forest_model.pkl` | Trained RandomForest model |
| `outputs/maps/lucknow_heat_map.html` | Interactive heat island map |
| `outputs/maps/lucknow_cooling_map.html` | Cooling scenario map |
| `outputs/reports/evaluation_report.json` | R², MAE, RMSE, feature importances |
| `outputs/reports/feature_importance.csv` | Feature importance ranking |
| `outputs/reports/predictions.csv` | Per-point predictions |
| `outputs/reports/predictions.geojson` | Predictions as GeoJSON |
| `outputs/reports/engineered_dataset.csv` | Full feature-engineered dataset |
| `logs/pipeline.log` | Detailed pipeline log |

---

## Results

| Metric | Value |
|---|---|
| **Model** | RandomForest (200 trees) |
| **Features** | NDVI, building_count (100 m buffer) |
| **Target** | Land Surface Temperature (°C) |
| **R²** | ~0.09 (limited by data constraints) |
| **MAE** | ~1.5 °C |
| **RMSE** | ~1.6 °C |
| **Hotspot threshold** | Top 10% by temperature |
| **Avg cooling (NDVI +0.1)** | Model-based estimate |

> **Note**: The R² score reflects the inherent difficulty of predicting LST
> from only two features (NDVI and building count) and the use of random
> train/test split on spatial data. See `PROJECT_STATUS.md` for technical debt.

---

## Future Scope

1. **Spatial Cross-Validation**: Replace random split with block or spatial CV
   to account for spatial autocorrelation.
2. **Additional Features**: Add impervious surface fraction, elevation, distance
   to water bodies, albedo.
3. **Improved Model**: XGBoost, LightGBM, or a spatial regression model.
4. **Remote Sensing Pipeline**: Direct Landsat/Sentinel-2 band processing for
   LST and NDVI rather than using pre-computed GEE exports.
5. **Streamlit Dashboard**: Interactive web app for scenario analysis.
6. **Docker Deployment**: Containerised pipeline for reproducibility.
7. **Multi-city Analysis**: Extend to other Indian cities (Kanpur, Varanasi).

---

## Author

**Shivanshu Kesharwani**  
**Mahi Raj**

ISRO Urban Heat Mitigation Research Project  
GitHub: [@shivanshukesharwani](https://github.com/shivanshukesharwani)

---

## License

This project is for research and educational purposes.  
Data: © OpenStreetMap contributors | Google Earth Engine.
