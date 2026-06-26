# Buffer Radius Experiment Report

**Generated**: 2026-06-26 19:11:11  
**Previous radius**: 100 m  
**Best radius found**: 500 m  

---

## Results Table (sorted by R²)

| Radius (m) | Coverage (%) | Mean Building Count | Mean Total Area (m²) | R² | MAE (°C) | RMSE (°C) | Runtime (s) |
|---|---|---|---|---|---|---|---|
| **500 m** 🏆 | 27.1% | 6.114 | 4868.3 | **0.3012** | 1.0578 | 1.3753 | 7.5 |
| **250 m**  | 16.1% | 1.673 | 1427.3 | **0.2868** | 1.0689 | 1.3894 | 6.5 |
| **100 m**  | 7.1% | 0.323 | 353.1 | **0.2799** | 1.0752 | 1.3961 | 6.0 |
| **50 m**  | 3.5% | 0.096 | 161.4 | **0.2739** | 1.0807 | 1.4019 | 5.3 |

---

## Analysis: Why Does One Radius Perform Better?

### Winner: 500 m buffer

**Coverage trend** (how radius affects data density):

- **50 m**: 3.5% of points have ≥1 building in buffer  
- **100 m**: 7.1% of points have ≥1 building in buffer  
- **250 m**: 16.1% of points have ≥1 building in buffer  
- **500 m**: 27.1% of points have ≥1 building in buffer  ← best R²

The **500 m** radius achieves the highest R² = 0.3012 (27.1% coverage). 
Increasing the buffer from 100 m to 500 m captures more buildings per heat point, enriching the spatial features (building_count, total_building_area, etc.) for a larger fraction of the dataset. When only 7.1% of points have buildings in the 100 m buffer, most rows have zero-valued building features, providing little signal.

The worst performer is **50 m** (R²=0.2739). 
Very small buffers capture too few buildings (extreme sparsity), making the features uninformative.

---

## Coverage Analysis

| Radius (m) | Points with Buildings | % Coverage | Avg Building Count |
|---|---|---|---|
| 50 m | 353 / 10,000 | 3.5% | 0.096 |
| 100 m | 712 / 10,000 | 7.1% | 0.323 |
| 250 m | 1612 / 10,000 | 16.1% | 1.673 |
| 500 m | 2714 / 10,000 | 27.1% | 6.114 |

---

## Recommendation

**Update `BUILDING_BUFFER_METERS` in `src/config.py` to `500`.**

This change improves R² from 0.2799 (radius=100 m) → **0.3012** (radius=500 m).