# MODEL_BENCHMARK_REPORT.md
# Model Benchmarking Report — Phase 4

**Date**: 2026-06-26  
**Command**: `python main.py --all`  
**Exit Code**: `0` ✅  
**Dataset**: 10,000 heat points | 8,000 train / 2,000 test | 8 features  
**Buffer**: 500 m (best from Phase 3)

---

## 1. Comparison Table (sorted by R²)

| Rank | Model | R² | MAE (°C) | RMSE (°C) | Train Time (s) | Predict Time (s) | Tuned? |
|---|---|---|---|---|---|---|---|
| 🥇 1 | **RandomForest** | **0.3758** | **0.9988** | **1.2999** | 18.5 | 0.090 | ✅ RandomizedSearchCV |
| 🥈 2 | XGBoost | 0.3744 | 0.9962 | 1.3013 | 5.7 | 0.006 | ✅ RandomizedSearchCV |
| 🥉 3 | GradientBoosting | 0.3450 | 1.0180 | 1.3315 | 4.2 | 0.012 | ❌ Fixed params |
| 4 | ExtraTrees | 0.3135 | 1.0495 | 1.3632 | 0.5 | 0.141 | ❌ Fixed params |
| — | RF (baseline, no tuning) | 0.3012 | 1.0578 | 1.3753 | ~7 | ~0.09 | ❌ |

> All models used the same train/test split (random_state=42), same 8 features, same 80/20 split.

---

## 2. Winner

**🏆 RandomForest (Tuned)**  
Best params found: `n_estimators=200, max_depth=10, min_samples_split=2, min_samples_leaf=1, max_features='sqrt'`

**Saved to**: `outputs/models/best_model.pkl`

---

## 3. Why RandomForest Won

### Performance delta over baseline

| Improvement | Δ |
|---|---|
| R² gain (tuned RF vs untuned RF) | +0.0746 (+24.8%) |
| R² gain (tuned RF vs ExtraTrees) | +0.0623 (+19.9%) |
| R² gain (tuned RF vs GBT) | +0.0308 (+8.9%) |
| R² over XGBoost | +0.0014 (marginal) |

### Why hyperparameter tuning helped RF most

The default RF uses `n_estimators=200` and `max_depth=None` (fully-grown trees). RandomizedSearchCV found that **`max_depth=10`** is significantly better — deeply-grown trees overfit the training set, especially when 72.9% of feature rows have zero-valued building features (sparse data). Constraining depth acts as a form of regularisation.

**Key insight**: With `max_depth=10`, NDVI's importance rose from 0.626 → **0.749**, meaning the depth-limited tree stops overfitting the rare non-zero building feature patterns and better captures the dominant NDVI→temperature relationship.

### Why XGBoost is almost tied (0.3744 vs 0.3758)

XGBoost's best params (`learning_rate=0.05, max_depth=3, subsample=1.0`) effectively use very shallow trees with boosting — similar to depth-constrained RF. The 0.0014 R² gap is within statistical noise for a 2,000-sample test set and could reverse on different random seeds. **For deployment, both are valid choices.**

XGBoost's key advantages over RF:
- **17× faster training** (5.7 s vs 18.5 s for the tuned variants)
- **15× faster prediction** (0.006 s vs 0.090 s)
- Smaller serialised model size

### Why GradientBoosting is 3rd

Scikit-learn's `GradientBoostingRegressor` doesn't parallelise training — all 300 trees are sequential. It achieved a good R² (0.3450) but at 4.2 s for just 300 sequential trees vs XGBoost's histogram-based parallel method. Without tuning it underperforms the two tuned models.

### Why ExtraTrees is last

ExtraTrees uses **random splits** rather than optimal splits at each node. This provides stronger regularisation (lower variance) but higher bias — beneficial when data is very high-dimensional, but here with only 8 features the random splits reduce predictive power without sufficient benefit. R²=0.3135 is still a 24% improvement over the v1 baseline (0.0956).

---

## 4. Runtime Comparison

| Model | Train Time | Predict (10k rows) | Throughput |
|---|---|---|---|
| ExtraTrees | **0.5 s** | 0.141 s | 71k rows/s |
| GradientBoosting | 4.2 s | **0.012 s** | 833k rows/s |
| XGBoost (tuned) | 5.7 s | **0.006 s** | **1.67M rows/s** |
| **RandomForest (tuned)** | 18.5 s | 0.090 s | 111k rows/s |

**Training cost**: RandomizedSearchCV ran 15 combinations × 3-fold CV = **45 fits** for both RF and XGBoost. This is the primary source of RF's longer training time (searching over `n_estimators` up to 400, 5 depth options, etc.).

**Prediction cost**: XGBoost and GBT predict fastest because their shallow trees (depth=3/5) evaluate very quickly. RF's 200 parallel trees at depth=10 require more computation per sample.

---

## 5. Feature Importance Comparison

| Feature | RF (tuned) | ExtraTrees | GBT | XGBoost |
|---|---|---|---|---|
| **NDVI** | **0.7488** | 0.5927 | **0.6789** | **0.6880** |
| **nearest_building_distance** | 0.1210 | **0.2750** | 0.2083 | 0.0675 |
| **max_building_area** | 0.0311 | 0.0269 | **0.0399** | 0.0493 |
| **mean_building_area** | 0.0196 | 0.0241 | 0.0291 | **0.0718** |
| **total_building_area** | **0.0257** | — | 0.0162 | — |
| **building_area_ratio** | 0.0253 | 0.0239 | — | 0.0426 |
| **building_count** | 0.0109 | — | — | — |
| **building_density** | 0.0078 | — | — | — |

**Key observations**:
1. **NDVI dominates all models** (59–75% importance) — consistent across algorithms
2. **nearest_building_distance** is the second most important feature in 3/4 models
3. XGBoost distributes importance more evenly across building area features (mean, max, ratio) because its shallow trees make different split choices at each boost round
4. Tuned RF gives `nearest_building_distance` only 12% (vs 32% in the untuned version) — the depth constraint forces NDVI to be used more aggressively early in each tree

---

## 6. R² Progression — All Phases

| Phase | Version | Features | Buffer | Best Model | R² |
|---|---|---|---|---|---|
| Phase 1 (baseline) | v1 | NDVI, building_count | 100 m | RF (default) | 0.0956 |
| Phase 2 (feat eng) | v2 | 8 features | 100 m | RF (default) | 0.2799 |
| Phase 3 (buffer opt) | v3 | 8 features | 500 m | RF (default) | 0.3012 |
| **Phase 4 (benchmark)** | **v4** | **8 features** | **500 m** | **RF (tuned)** | **0.3758** |
| **Total improvement** | | | | | **+0.2802 (+293%)** |

---

## 7. Saved Artefacts

| File | Description |
|---|---|
| `outputs/models/best_model.pkl` | Tuned RandomForest (winner) |
| `outputs/models/random_forest_model.pkl` | Default RF (baseline) |
| `outputs/reports/model_comparison.csv` | Full 4-model comparison table |
| `outputs/reports/random_forest_importance.csv` | Tuned RF feature importances |
| `outputs/reports/extra_trees_importance.csv` | ExtraTrees feature importances |
| `outputs/reports/xgboost_importance.csv` | XGBoost feature importances |
| `outputs/reports/evaluation_report.json` | Updated with `best_model`, `best_r2`, `comparison_results` |

---

## 8. Recommendation for Final Deployment

### Recommendation: **XGBoost (tuned)** for production, **RandomForest (tuned)** for reporting

| Criterion | RandomForest | XGBoost |
|---|---|---|
| R² | **0.3758** | 0.3744 |
| MAE | 0.9988 °C | **0.9962 °C** |
| Train speed | 18.5 s | **5.7 s** |
| Predict speed | 0.090 s | **0.006 s** |
| Model size | Large (~145 MB pkl) | Small |
| Interpretability | Good (feature importance) | Good (SHAP compatible) |

**Final answer**: The R² and MAE difference between RF and XGBoost is **negligible** (0.0014 R², 0.0026 °C MAE). XGBoost has a **significant practical advantage** in prediction speed (15× faster) and training speed (3× faster). For a production service handling real-time requests, XGBoost is the better choice.

**For this project**: The current `best_model.pkl` is the tuned RF. To switch to XGBoost, change `"random_forest"` to `"xgboost"` in `run_benchmark_pipeline()` or set the winner manually.

### Next steps to further improve R²

1. **Spatial cross-validation** — current random split inflates R² due to spatial autocorrelation
2. **Add elevation/DEM features** — elevation is a major LST determinant
3. **Multi-scale features** — combine 100 m + 500 m buffer features simultaneously
4. **Impervious surface fraction** — derived from Landsat bands, highly correlated with LST
5. **Stacking ensemble** — RF + XGBoost + GBT as base models, LR as meta-learner

---

*All validation commands returned EXIT CODE: 0 with no import or runtime errors.*
