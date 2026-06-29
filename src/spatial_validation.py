"""
src/spatial_validation.py
=========================
Research-grade spatial cross-validation for the ISRO Urban Heat Mitigation pipeline.

Why spatial CV?
---------------
Standard train_test_split() randomly assigns rows to train/test sets.  Because
neighbouring geographic points share similar microclimates and building
morphologies, a random split leaks spatial information -- the model appears to
generalise well but is actually memorising local patterns.

GroupKFold assigns every observation to a discrete spatial grid cell (group).
Each fold keeps complete grid cells in either train or test -- never both.  This
gives a pessimistic, scientifically honest estimate of how well the model would
perform in a new, unseen part of the city.

Public API
----------
create_spatial_groups(gdf, grid_size)           -> np.ndarray of group labels
spatial_cross_validate(model, heat_gdf, ...)    -> (fold_results, summary)
save_spatial_results(fold_results, summary)     -> None
generate_spatial_validation_report(...)         -> None
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold

from src.config import (
    COL_LAT,
    COL_LON,
    FEATURE_COLUMNS,
    SPATIAL_CV_N_SPLITS,
    SPATIAL_CV_REPORT_FILE,
    SPATIAL_CV_RESULTS_FILE,
    SPATIAL_CV_SUMMARY_FILE,
    SPATIAL_GRID_SIZE,
    TARGET_COLUMN,
)
from src.utils import save_csv, save_json

logger = logging.getLogger("isro_pipeline")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def create_spatial_groups(
    gdf: Any,
    grid_size: float = SPATIAL_GRID_SIZE,
    lat_col: str = COL_LAT,
    lon_col: str = COL_LON,
) -> np.ndarray:
    """
    Assign every observation to a discrete spatial grid cell.

    Cell identifier: ``"<grid_x>_<grid_y>"`` where
        grid_x = floor(lon / grid_size)
        grid_y = floor(lat / grid_size)

    Args:
        gdf:       GeoDataFrame with lat/lon columns.
        grid_size: Cell side in decimal degrees.
        lat_col:   Latitude column name.
        lon_col:   Longitude column name.

    Returns:
        1-D numpy array of string group labels.
    """
    lat = gdf[lat_col].to_numpy()
    lon = gdf[lon_col].to_numpy()

    grid_x = np.floor(lon / grid_size).astype(int)
    grid_y = np.floor(lat / grid_size).astype(int)

    groups = np.array([f"{x}_{y}" for x, y in zip(grid_x, grid_y)])
    n_groups = len(np.unique(groups))
    logger.info(
        "Spatial groups  |  grid_size=%.4f deg  |  %d unique groups  |  %d observations",
        grid_size, n_groups, len(groups),
    )
    return groups


def spatial_cross_validate(
    best_model: Any,
    heat_gdf: Any,
    feature_cols: list = FEATURE_COLUMNS,
    target_col: str = TARGET_COLUMN,
    n_splits: int = SPATIAL_CV_N_SPLITS,
    grid_size: float = SPATIAL_GRID_SIZE,
) -> tuple:
    """
    Run GroupKFold spatial cross-validation using the best-performing model.

    A fresh clone of ``best_model`` is fitted in every fold so no information
    leaks between folds.

    Returns:
        (fold_results, summary) where fold_results is a list of per-fold dicts
        and summary contains mean/std aggregates.
    """
    available = [c for c in feature_cols if c in heat_gdf.columns]
    skipped   = [c for c in feature_cols if c not in heat_gdf.columns]
    if skipped:
        logger.warning("Spatial CV: skipping missing columns: %s", skipped)
    if not available:
        raise ValueError("No valid feature columns for spatial cross-validation.")

    X = heat_gdf[available].copy()
    y = heat_gdf[target_col].copy()

    groups = create_spatial_groups(heat_gdf, grid_size=grid_size)
    n_total_groups = len(np.unique(groups))

    logger.info("=" * 53)
    logger.info("  Spatial Cross Validation")
    logger.info("=" * 53)
    logger.info("  Strategy     : GroupKFold  |  n_splits=%d", n_splits)
    logger.info(
        "  Grid size    : %.4f deg  (~%.0f m)",
        grid_size, grid_size * 111_000,
    )
    logger.info(
        "  Total groups : %d  |  Observations : %d  |  Features : %d",
        n_total_groups, len(X), len(available),
    )
    logger.info("-" * 53)

    gkf = GroupKFold(n_splits=n_splits)
    fold_results: list = []

    for fold_idx, (train_idx, test_idx) in enumerate(
        gkf.split(X, y, groups=groups), start=1
    ):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        train_groups  = np.unique(groups[train_idx])
        test_groups   = np.unique(groups[test_idx])
        n_test_groups = len(test_groups)

        fold_model = clone(best_model)

        t0 = time.perf_counter()
        fold_model.fit(X_train, y_train)
        train_sec = time.perf_counter() - t0

        preds = fold_model.predict(X_test)
        r2    = float(r2_score(y_test, preds))
        mae   = float(mean_absolute_error(y_test, preds))
        rmse  = float(np.sqrt(mean_squared_error(y_test, preds)))

        logger.info("Fold %d / %d", fold_idx, n_splits)
        logger.info("  Train Groups : %d  |  Train Samples : %d",
                    len(train_groups), len(X_train))
        logger.info("  Test Groups  : %d  |  Test Samples  : %d",
                    n_test_groups, len(X_test))
        logger.info("  R2   = %.4f", r2)
        logger.info("  MAE  = %.4f C", mae)
        logger.info("  RMSE = %.4f C", rmse)
        logger.info("  Train time   : %.1f s", train_sec)
        logger.info("-" * 53)

        fold_results.append({
            "fold":           fold_idx,
            "train_samples":  len(X_train),
            "test_samples":   len(X_test),
            "spatial_groups": n_test_groups,
            "r2":             round(r2, 6),
            "mae":            round(mae, 6),
            "rmse":           round(rmse, 6),
            "train_time_s":   round(train_sec, 2),
        })

    r2s   = [f["r2"]   for f in fold_results]
    maes  = [f["mae"]  for f in fold_results]
    rmses = [f["rmse"] for f in fold_results]

    summary = {
        "method":        "GroupKFold",
        "n_splits":      n_splits,
        "grid_size_deg": grid_size,
        "total_groups":  int(n_total_groups),
        "total_samples": int(len(X)),
        "features":      available,
        "model_type":    type(best_model).__name__,
        "mean_r2":       round(float(np.mean(r2s)),   6),
        "std_r2":        round(float(np.std(r2s)),    6),
        "mean_mae":      round(float(np.mean(maes)),  6),
        "std_mae":       round(float(np.std(maes)),   6),
        "mean_rmse":     round(float(np.mean(rmses)), 6),
        "std_rmse":      round(float(np.std(rmses)),  6),
    }

    logger.info("=" * 53)
    logger.info("  SPATIAL CV SUMMARY")
    logger.info("=" * 53)
    logger.info("  Mean R2   = %.4f  +/-  %.4f", summary["mean_r2"],  summary["std_r2"])
    logger.info("  Mean MAE  = %.4f C  +/-  %.4f", summary["mean_mae"],  summary["std_mae"])
    logger.info("  Mean RMSE = %.4f C  +/-  %.4f", summary["mean_rmse"], summary["std_rmse"])
    logger.info("=" * 53)

    return fold_results, summary


def save_spatial_results(
    fold_results: list,
    summary: dict,
    results_path: Path = SPATIAL_CV_RESULTS_FILE,
    summary_path: Path = SPATIAL_CV_SUMMARY_FILE,
) -> None:
    """
    Persist fold-level CSV and aggregate JSON summary.

    Args:
        fold_results:  Per-fold metric dicts.
        summary:       Aggregate summary dict.
        results_path:  Destination CSV path.
        summary_path:  Destination JSON path.
    """
    rows = [
        {
            "Fold":           r["fold"],
            "Train Samples":  r["train_samples"],
            "Test Samples":   r["test_samples"],
            "Spatial Groups": r["spatial_groups"],
            "R2":             r["r2"],
            "MAE":            r["mae"],
            "RMSE":           r["rmse"],
        }
        for r in fold_results
    ]
    df = pd.DataFrame(rows)
    save_csv(df, results_path, logger=logger)
    save_json(summary, summary_path, logger=logger)


def generate_spatial_validation_report(
    fold_results: list,
    summary: dict,
    random_split_metrics: dict | None = None,
    report_path: Path = SPATIAL_CV_REPORT_FILE,
) -> None:
    """
    Write a comprehensive Markdown report documenting the spatial CV results.

    Args:
        fold_results:          Per-fold metrics.
        summary:               Aggregate summary.
        random_split_metrics:  Optional dict with r2/mae/rmse from random split.
        report_path:           Output Markdown path.
    """
    rs      = random_split_metrics or {}
    rs_r2   = rs.get("r2",   None)
    rs_mae  = rs.get("mae",  None)
    rs_rmse = rs.get("rmse", None)

    mean_r2   = summary["mean_r2"]
    std_r2    = summary["std_r2"]
    mean_mae  = summary["mean_mae"]
    mean_rmse = summary["mean_rmse"]

    if rs_r2 is not None:
        diff_r2   = mean_r2   - rs_r2
        diff_mae  = mean_mae  - rs_mae
        diff_rmse = mean_rmse - rs_rmse
        comparison_block = (
            f"| Random Split (benchmark)   | {rs_r2:.4f} | {rs_mae:.4f} degC | {rs_rmse:.4f} degC |\n"
            f"| **Spatial CV (GroupKFold)** | **{mean_r2:.4f}** | **{mean_mae:.4f} degC** | **{mean_rmse:.4f} degC** |\n"
            f"| Delta (spatial - random)   | {diff_r2:+.4f} | {diff_mae:+.4f} degC | {diff_rmse:+.4f} degC |"
        )
        leakage_detected = diff_r2 < -0.02
        if leakage_detected:
            leakage_text = (
                "**Spatial leakage confirmed.** The R2 drop when moving from random to spatial "
                "cross-validation shows the model was exploiting geographic proximity between "
                "train and test points under the random split. The spatial CV result is the "
                "scientifically honest estimate."
            )
        else:
            leakage_text = (
                "The difference between random-split and spatial CV is modest, suggesting "
                "limited spatial over-fitting. Spatial CV remains the correct evaluation "
                "methodology for geospatial models."
            )
    else:
        comparison_block = "_Random-split metrics not available._"
        leakage_text     = "_Random-split metrics not provided -- comparison skipped._"

    fold_rows = "\n".join(
        f"| {r['fold']} | {r['train_samples']:,} | {r['test_samples']:,} | "
        f"{r['spatial_groups']} | {r['r2']:.4f} | {r['mae']:.4f} degC | {r['rmse']:.4f} degC |"
        for r in fold_results
    )

    if mean_r2 >= 0.30:
        reliability = (
            "**Moderate scientific reliability.** An R2 >= 0.30 under strict spatial "
            "hold-out conditions demonstrates the model captures genuine, transferable "
            "urban heat patterns beyond spatial autocorrelation alone. Results are "
            "suitable for research publication at this stage."
        )
    elif mean_r2 >= 0.15:
        reliability = (
            "**Limited scientific reliability.** R2 in the 0.15-0.30 range under "
            "spatial hold-out indicates the model captures some urban heat patterns "
            "but unexplained variance remains high. Feature enrichment is recommended."
        )
    else:
        reliability = (
            "**Low scientific reliability.** R2 < 0.15 under spatial hold-out suggests "
            "the model primarily fits spatial autocorrelation rather than true urban "
            "heat drivers. Significant feature engineering is required."
        )

    report_md = f"""# SPATIAL CROSS VALIDATION REPORT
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

With `SPATIAL_GRID_SIZE = {summary["grid_size_deg"]:.4f} degrees`
(approx {summary["grid_size_deg"] * 111_000:.0f} m), each cell covers a
~{summary["grid_size_deg"] * 111_000:.0f} m x {summary["grid_size_deg"] * 111_000:.0f} m
tile. The {summary["total_groups"]} unique tiles are distributed across
{summary["n_splits"]} folds so that **no tile appears in both train and test
within any single fold**.

---

## 2. Configuration

| Parameter | Value |
|---|---|
| Method | GroupKFold |
| Number of folds | {summary["n_splits"]} |
| Grid cell size | {summary["grid_size_deg"]:.4f} degrees (~{summary["grid_size_deg"] * 111_000:.0f} m) |
| Total spatial groups | {summary["total_groups"]} |
| Total observations | {summary["total_samples"]:,} |
| Model type | {summary["model_type"]} |
| Features used | {len(summary["features"])} |

**Features:** {", ".join(f"`{f}`" for f in summary["features"])}

---

## 3. Fold-by-Fold Results

| Fold | Train Samples | Test Samples | Spatial Groups | R2 | MAE | RMSE |
|---|---|---|---|---|---|---|
{fold_rows}
| **Mean** | -- | -- | -- | **{mean_r2:.4f}** | **{mean_mae:.4f} degC** | **{mean_rmse:.4f} degC** |
| **Std**  | -- | -- | -- | {std_r2:.4f} | {summary["std_mae"]:.4f} degC | {summary["std_rmse"]:.4f} degC |

---

## 4. Aggregate Metrics

| Metric | Value |
|---|---|
| **Mean R2** | **{mean_r2:.4f}** |
| Std R2 | {std_r2:.4f} |
| **Mean MAE** | **{mean_mae:.4f} degC** |
| Std MAE | {summary["std_mae"]:.4f} degC |
| **Mean RMSE** | **{mean_rmse:.4f} degC** |
| Std RMSE | {summary["std_rmse"]:.4f} degC |

---

## 5. Comparison: Random Split vs. Spatial CV

| Method | R2 | MAE | RMSE |
|---|---|---|---|
{comparison_block}

{leakage_text}

---

## 6. Scientific Interpretation

{reliability}

**Standard deviation of R2 across folds: {std_r2:.4f}**

{"High fold-to-fold variance (Std R2 > 0.05) suggests spatially heterogeneous urban patterns across Lucknow. Additional spatial features (road density, elevation, population density) could reduce this variance." if std_r2 > 0.05 else "Low fold-to-fold variance (Std R2 < 0.05) indicates the model is stable across different spatial regions -- a positive indicator of geographic generalisation."}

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
~{mean_r2:.2f} towards 0.55-0.70.

---

## 8. Output Files

| File | Description |
|---|---|
| `outputs/reports/spatial_cv_results.csv` | Fold-by-fold metrics (5 rows) |
| `outputs/reports/spatial_cv_summary.json` | Aggregated mean/std statistics |
| `SPATIAL_CV_REPORT.md` | This report |

---

*ISRO Urban Heat Mitigation Pipeline -- src/spatial_validation.py*
"""

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report_md, encoding="utf-8")
    logger.info("Spatial CV report written -> %s", report_path)
