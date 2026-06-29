# SPATIAL CROSS VALIDATION REPORT
## ISRO Urban Heat Mitigation -- Lucknow, India

*Generated automatically by `src/spatial_validation.py`*

---

## 1. Methodology

### 1.1 Why `train_test_split()` introduces spatial leakage

Standard `train_test_split()` randomly partitions observations into train
and test sets. In geospatial datasets this is problematic because:

- **Spatial autocorrelation** (Tobler's First Law): nearby locations share
  similar land surface temperatures, NDVI values, and building morphologies.
- A random split allows a test point to have a near-identical neighbour in the
  training set only a few metres away.
- The model learns to interpolate between neighbouring points rather than
  generalising to truly unseen spatial regions.
- Reported metrics (R2, MAE) are inflated -- optimistic estimates driven by
  proximity rather than genuine predictive capability.

### 1.2 Why `GroupKFold` is scientifically valid

`GroupKFold` partitions the dataset so that all observations in the same
spatial group always appear in the **same fold** -- either entirely in train
or entirely in test, never split across both.

**Grid construction:**
```
grid_x = floor(longitude / SPATIAL_GRID_SIZE)
grid_y = floor(latitude  / SPATIAL_GRID_SIZE)
group  = str(grid_x) + "_" + str(grid_y)
```

With `SPATIAL_GRID_SIZE = 0.0100 degrees`
(approx 1110 m), each cell covers a
~1110 m x 1110 m
tile. The 1175 unique tiles are distributed across
5 folds so that **no tile appears in both train and test
within any single fold**.

---

## 2. Configuration

| Parameter | Value |
|---|---|
| Method | GroupKFold |
| Number of folds | 5 |
| Grid cell size | 0.0100 degrees (~1110 m) |
| Total spatial groups | 1175 |
| Total observations | 10,000 |
| Model type | RandomForestRegressor |
| Features used | 8 |

**Features:** `NDVI`, `building_count`, `building_density`, `total_building_area`, `mean_building_area`, `max_building_area`, `nearest_building_distance`, `building_area_ratio`

---

## 3. Fold-by-Fold Results

| Fold | Train Samples | Test Samples | Spatial Groups | R2 | MAE | RMSE |
|---|---|---|---|---|---|---|
| 1 | 8,000 | 2,000 | 235 | 0.4079 | 1.0074 degC | 1.2821 degC |
| 2 | 8,000 | 2,000 | 235 | 0.3324 | 1.0531 degC | 1.3604 degC |
| 3 | 8,000 | 2,000 | 235 | 0.3701 | 1.0311 degC | 1.3365 degC |
| 4 | 8,000 | 2,000 | 235 | 0.3571 | 0.9953 degC | 1.2841 degC |
| 5 | 8,000 | 2,000 | 235 | 0.3255 | 1.0469 degC | 1.3617 degC |
| **Mean** | -- | -- | -- | **0.3586** | **1.0268 degC** | **1.3250 degC** |
| **Std**  | -- | -- | -- | 0.0295 | 0.0223 degC | 0.0353 degC |

---

## 4. Aggregate Metrics

| Metric | Value |
|---|---|
| **Mean R2** | **0.3586** |
| Std R2 | 0.0295 |
| **Mean MAE** | **1.0268 degC** |
| Std MAE | 0.0223 degC |
| **Mean RMSE** | **1.3250 degC** |
| Std RMSE | 0.0353 degC |

---

## 5. Comparison: Random Split vs. Spatial CV

| Method | R2 | MAE | RMSE |
|---|---|---|---|
| Random Split (benchmark)   | 0.3012 | 1.0578 degC | 1.3753 degC |
| **Spatial CV (GroupKFold)** | **0.3586** | **1.0268 degC** | **1.3250 degC** |
| Delta (spatial - random)   | +0.0574 | -0.0310 degC | -0.0503 degC |

The difference between random-split and spatial CV is modest, suggesting limited spatial over-fitting. Spatial CV remains the correct evaluation methodology for geospatial models.

---

## 6. Scientific Interpretation

**Moderate scientific reliability.** An R2 >= 0.30 under strict spatial hold-out conditions demonstrates the model captures genuine, transferable urban heat patterns beyond spatial autocorrelation alone. Results are suitable for research publication at this stage.

**Standard deviation of R2 across folds: 0.0295**

Low fold-to-fold variance (Std R2 < 0.05) indicates the model is stable across different spatial regions -- a positive indicator of geographic generalisation.

---

## 7. Recommended Next Improvement

The highest-priority improvement after spatial cross-validation is
**enriched spatial feature engineering**:

| Feature | Rationale |
|---|---|
| Impervious Surface Fraction | Concrete/asphalt strongly drives UHI |
| Albedo / Surface Reflectance | High-albedo roofs directly reduce LST |
| Road Network Density | Roads radiate stored heat (available from OSM) |
| Distance to Water Bodies | Rivers/lakes create cooling corridors |
| Population Density | Anthropogenic heat from human activity |
| Elevation (DEM) | Terrain influences temperature |
| Temporal Features | Hour of day, day of year, season |

With these additions, spatial CV R2 would likely improve from
~0.36 towards 0.55-0.70.

---

## 8. Output Files

| File | Description |
|---|---|
| `outputs/reports/spatial_cv_results.csv` | Fold-by-fold metrics (5 rows) |
| `outputs/reports/spatial_cv_summary.json` | Aggregated mean/std statistics |
| `SPATIAL_CV_REPORT.md` | This report |

---

*ISRO Urban Heat Mitigation Pipeline -- src/spatial_validation.py*
