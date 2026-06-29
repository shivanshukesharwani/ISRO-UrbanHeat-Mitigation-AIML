"""
src/config.py
=============
Central configuration for the ISRO Urban Heat Mitigation project.

All project paths are defined here using pathlib.Path.
No absolute paths should ever appear in any other module.
"""

from pathlib import Path

# ── Root ──────────────────────────────────────────────────────────────────────
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

# ── Data ──────────────────────────────────────────────────────────────────────
DATA_DIR: Path = PROJECT_ROOT / "data"
DATASET_FILE: Path = DATA_DIR / "Lucknow_Heat_Dataset.csv"
GEOJSON_FILE: Path = DATA_DIR / "export.geojson"

# ── Outputs ───────────────────────────────────────────────────────────────────
OUTPUT_DIR: Path = PROJECT_ROOT / "outputs"
MODEL_DIR: Path = OUTPUT_DIR / "models"
MAP_DIR: Path = OUTPUT_DIR / "maps"
REPORT_DIR: Path = OUTPUT_DIR / "reports"
LOG_DIR: Path = PROJECT_ROOT / "logs"

# ── Derived file paths ────────────────────────────────────────────────────────
MODEL_FILE: Path = MODEL_DIR / "random_forest_model.pkl"
BEST_MODEL_FILE: Path = MODEL_DIR / "best_model.pkl"
HEAT_MAP_FILE: Path = MAP_DIR / "lucknow_heat_map.html"
COOLING_MAP_FILE: Path = MAP_DIR / "lucknow_cooling_map.html"
EVAL_REPORT_FILE: Path = REPORT_DIR / "evaluation_report.json"
PREDICTIONS_FILE: Path = REPORT_DIR / "predictions.csv"
FEATURE_IMPORTANCE_FILE: Path = REPORT_DIR / "feature_importance.csv"
ENGINEERED_DATASET_FILE: Path = REPORT_DIR / "engineered_dataset.csv"
MODEL_COMPARISON_FILE: Path = REPORT_DIR / "model_comparison.csv"
RF_IMPORTANCE_FILE: Path = REPORT_DIR / "random_forest_importance.csv"
ET_IMPORTANCE_FILE: Path = REPORT_DIR / "extra_trees_importance.csv"
XGB_IMPORTANCE_FILE: Path = REPORT_DIR / "xgboost_importance.csv"
LOG_FILE: Path = LOG_DIR / "pipeline.log"

# ── Model hyper-parameters ────────────────────────────────────────────────────
RF_N_ESTIMATORS: int = 200
RF_RANDOM_STATE: int = 42
TRAIN_TEST_SPLIT: float = 0.2

# ── Feature Engineering ───────────────────────────────────────────────────────
BUILDING_BUFFER_METERS: int = 500      # buffer radius for spatial join
HEAT_LEVEL_BINS: int = 3              # Low / Medium / High
COOLING_NDVI_COEFFICIENT: float = 5.0  # from notebook 07

# ── Spatial reference ─────────────────────────────────────────────────────────
CRS_GEOGRAPHIC: str = "EPSG:4326"      # lon/lat WGS-84
CRS_PROJECTED: str = "EPSG:32644"     # UTM Zone 44N (metres) – for Lucknow

# ── Map display ───────────────────────────────────────────────────────────────
MAP_CENTER_LAT: float = 26.85         # approximate centre of Lucknow
MAP_CENTER_LON: float = 80.95
MAP_ZOOM: int = 11
HOTSPOT_QUANTILE: float = 0.90        # top 10 % = hotspot

# ── Column names ──────────────────────────────────────────────────────────────
COL_INDEX: str = "system:index"
COL_NDVI: str = "NDVI"
COL_TEMP: str = "Temperature"
COL_GEO: str = ".geo"
COL_LAT: str = "lat"
COL_LON: str = "lon"
COL_BUILDING_COUNT: str = "building_count"
COL_BUILDING_DENSITY: str = "building_density"
COL_TOTAL_BUILDING_AREA: str = "total_building_area"
COL_MEAN_BUILDING_AREA: str = "mean_building_area"
COL_MAX_BUILDING_AREA: str = "max_building_area"
COL_NEAREST_BUILDING_DIST: str = "nearest_building_distance"
COL_BUILDING_AREA_RATIO: str = "building_area_ratio"
COL_HEAT_LEVEL: str = "heat_level"
COL_COOLING_TEMP: str = "cooling_temp"
COL_PREDICTED_TEMP: str = "predicted_temp"

# Feature columns used for model training.
# All 8 numeric features: NDVI + 7 building-proximity features.
FEATURE_COLUMNS: list = [
    COL_NDVI,
    COL_BUILDING_COUNT,
    COL_BUILDING_DENSITY,
    COL_TOTAL_BUILDING_AREA,
    COL_MEAN_BUILDING_AREA,
    COL_MAX_BUILDING_AREA,
    COL_NEAREST_BUILDING_DIST,
    COL_BUILDING_AREA_RATIO,
]
TARGET_COLUMN: str = COL_TEMP

# ── Spatial Cross Validation ───────────────────────────────────────────────────
# Grid cell size in decimal degrees (≈1 km at Lucknow's latitude).
# Each unique (floor(lon/GRID_SIZE), floor(lat/GRID_SIZE)) pair becomes one
# spatial group; GroupKFold ensures no group straddles train and test.
SPATIAL_GRID_SIZE: float = 0.01
SPATIAL_CV_N_SPLITS: int = 5
SPATIAL_CV_RESULTS_FILE: Path = REPORT_DIR / "spatial_cv_results.csv"
SPATIAL_CV_SUMMARY_FILE: Path = REPORT_DIR / "spatial_cv_summary.json"
SPATIAL_CV_REPORT_FILE: Path = PROJECT_ROOT / "SPATIAL_CV_REPORT.md"

# ── Explainable AI (SHAP) ──────────────────────────────────────────────────────
EXPLAINABILITY_DIR: Path = OUTPUT_DIR / "explainability"
SHAP_SUMMARY_PLOT: Path = EXPLAINABILITY_DIR / "shap_summary.png"
SHAP_BAR_PLOT: Path = EXPLAINABILITY_DIR / "shap_bar.png"
SHAP_DEPENDENCE_NDVI: Path = EXPLAINABILITY_DIR / "dependence_ndvi.png"
SHAP_DEPENDENCE_NEAREST_BUILDING: Path = EXPLAINABILITY_DIR / "dependence_nearest_building_distance.png"
SHAP_WATERFALL_PLOT: Path = EXPLAINABILITY_DIR / "shap_waterfall.png"
SHAP_CONTRIBUTIONS_FILE: Path = REPORT_DIR / "shap_feature_contributions.csv"
SHAP_REPORT_FILE: Path = PROJECT_ROOT / "SHAP_REPORT.md"
