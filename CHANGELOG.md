# Changelog

All notable changes to this project are documented in this file.

Format follows [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).

---

## [1.0.0] – 2026-06-25

### Project Refactoring: Notebooks → Production-Ready Package

This release transforms the project from a collection of disconnected
Jupyter notebooks with hardcoded absolute paths into a fully modular,
production-quality Python package.

---

### Added

#### Infrastructure
- `src/__init__.py` — Makes `src/` a proper Python package
- `src/config.py` — Central configuration: all paths via `pathlib.Path`,
  CRS definitions, model hyperparameters, feature/target column names,
  spatial buffer distance, map display settings
- `src/utils.py` — Shared utilities:
  - `setup_logging()` with ANSI-coloured console + rotating file handler
  - `ensure_dirs()` for automatic output directory creation
  - `save_csv()` / `save_json()` with logging
  - `timer()` context manager for performance measurement
  - `handle_exception()` decorator for consistent error handling

#### Data Layer
- `src/data_loader.py`:
  - `load_dataset()` — reads CSV, parses `.geo` JSON → lat/lon, full logging
  - `load_building_data()` — reads GeoJSON, reprojects to EPSG:32644,
    computes `building_area`
  - `validate_dataset()` — null checks, range validation, spatial bounds
    for NDVI, Temperature, lat, lon

#### Feature Engineering
- `src/feature_engineering.py`:
  - `create_heat_geodataframe()` — wraps tabular data in GeoDataFrame (EPSG:4326)
  - `add_building_count()` — 100 m spatial buffer join with OSM buildings
  - `add_heat_level()` — classifies temperature into Low/Medium/High bins
  - `add_cooling_scenario()` — NDVI-scaling formula from notebook 07
  - `engineer_all_features()` — orchestrates all four steps with step logging

#### Model Layer
- `src/train_model.py`:
  - `get_model()` — factory pattern with `_MODEL_REGISTRY` (RandomForest,
    GradientBoosting); extensible for future models
  - `train_model()` — train/test split + model fitting with full logging
  - `evaluate_model()` — R², MAE, RMSE, feature importances
  - `save_model()` — joblib persistence to `outputs/models/`
  - `load_model()` — joblib loading with existence check

#### Evaluation
- `src/evaluation.py` (new module, separated from training):
  - `compute_metrics()` — R², MAE, RMSE
  - `compute_feature_importance()` — ranked DataFrame
  - `compute_dataset_summary()` — descriptive stats, heat level counts,
    cooling reduction stats
  - `generate_evaluation_report()` — assembles complete report dict
  - `save_evaluation_report()` — JSON + CSV persistence

#### Prediction
- `src/prediction.py`:
  - `predict_temperature()` — validated single/batch inference
  - `predict_cooling()` — **model-based** cooling scenario (NDVI +0.1 delta)
    replacing the original baseless formula
  - `batch_prediction()` — full dataset inference
  - `export_predictions()` — CSV + GeoJSON export to `outputs/reports/`

#### Visualisation
- `src/visualization.py`:
  - `generate_heat_map()` — Folium map with HeatMap layer, hotspot markers,
    heat-level layer, popup tooltips, HTML legend, CartoDB dark tile
  - `generate_cooling_map()` — dual-layer before/after temperature comparison
  - `save_map()` — HTML persistence to `outputs/maps/`

#### Entry Point
- `main.py` — complete rewrite from empty file to full orchestrator:
  - `--train` flag: load → validate → feature engineer → train → evaluate → save
  - `--predict` flag: load model → batch predict → cooling scenario → export
  - `--map` flag: heat map + cooling map generation
  - `--all` flag: complete end-to-end pipeline
  - In-memory object passing between stages (avoids redundant I/O)
  - Professional logging output with timing

#### Documentation
- `README.md` — professional README with overview, problem statement,
  architecture diagram, folder structure, installation, usage, results,
  future scope, and author details
- `requirements.txt` — generated from actual imports (pandas, geopandas,
  scikit-learn, folium, shapely, matplotlib, numpy, joblib, colorama, tqdm)
- `CHANGELOG.md` (this file)
- `PROJECT_STATUS.md` — architecture assessment, readiness score, tech debt

#### Output Directories
- `outputs/models/` — model storage
- `outputs/maps/` — HTML map storage
- `outputs/reports/` — JSON/CSV reports and predictions
- `logs/` — pipeline log files

---

### Changed

- `src/data_loader.py` — replaced empty placeholder with full implementation
- `src/feature_engineering.py` — replaced empty placeholder with full implementation
- `src/train_model.py` — replaced empty placeholder with full implementation
- `src/prediction.py` — replaced empty placeholder with full implementation
- `notebooks/01_data_loading.ipynb` — **not modified** (preserved as-is)
- `notebooks/02_building_density.ipynb` — **not modified**
- `notebooks/03_feature_engineering.ipynb` — **not modified**
- `notebooks/04_ml_model.ipynb` — **not modified**
- `notebooks/05_building_density_feature.ipynb` — **not modified**
- `notebooks/07_cooling_scenarios.ipynb` — **not modified**

---

### Fixed

- **Hardcoded paths** — All `r"C:\Users\shivu\Desktop\ISRO\..."` strings
  removed from every `src/` module. All paths via `src.config` pathlib.
- **Empty modules** — All four `src/` files were empty (0 bytes); now fully
  implemented.
- **Empty `main.py`** — Was a blank file; now a complete CLI orchestrator.
- **Missing `__init__.py`** — `src/` was not a Python package; fixed.
- **No requirements.txt** — Added with pinned minimum versions.
- **No README** — Was only a title line; replaced with full documentation.

---

### Known Limitations (see PROJECT_STATUS.md)

- Random train/test split on spatial data (spatial autocorrelation not addressed)
- Low R² (~0.09) due to limited features
- Cooling scenario is heuristic, not physics-based
- No raw remote sensing pipeline (uses pre-computed GEE export)
