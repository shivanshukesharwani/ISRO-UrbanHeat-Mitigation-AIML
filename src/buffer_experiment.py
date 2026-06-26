"""
src/buffer_experiment.py
========================
Multi-scale buffer radius optimization experiment.

Tests building feature extraction at 4 buffer radii (50 m, 100 m, 250 m, 500 m)
using the existing spatial join pipeline.  Trains the same RandomForest model
for each radius, compares metrics, and automatically updates config.py with
the best-performing radius.

Efficiency design
-----------------
- Heat GeoDataFrame is created ONCE.
- nearest_building_distance is computed ONCE (independent of buffer).
- Each radius requires exactly ONE new spatial join — unavoidable.
- heat_level and cooling_temp are derived features (no spatial cost).

Public API
----------
run_buffer_experiment(df, buildings_gdf, radii)  -> pd.DataFrame
auto_update_config(best_radius)
"""

from __future__ import annotations

import logging
import math
import re
import time
from pathlib import Path
from typing import Any

import geopandas as gpd
import pandas as pd

from src.config import (
    BUILDING_BUFFER_METERS,
    COL_BUILDING_COUNT,
    COL_BUILDING_DENSITY,
    COL_BUILDING_AREA_RATIO,
    COL_MAX_BUILDING_AREA,
    COL_MEAN_BUILDING_AREA,
    COL_NEAREST_BUILDING_DIST,
    COL_NDVI,
    COL_TEMP,
    COL_TOTAL_BUILDING_AREA,
    FEATURE_COLUMNS,
    PROJECT_ROOT,
    REPORT_DIR,
    RF_N_ESTIMATORS,
    RF_RANDOM_STATE,
    TARGET_COLUMN,
    TRAIN_TEST_SPLIT,
)
from src.feature_engineering import (
    add_building_features,
    add_cooling_scenario,
    add_heat_level,
    add_nearest_building_distance,
    create_heat_geodataframe,
)
from src.train_model import get_model, train_model
from src.evaluation import compute_metrics, compute_feature_importance
from src.utils import save_csv, save_json, timer

logger = logging.getLogger("isro_pipeline")

# ── Constants ──────────────────────────────────────────────────────────────────
DEFAULT_RADII: list[int] = [50, 100, 250, 500]
BUFFER_CSV_FILE: Path = REPORT_DIR / "buffer_radius_comparison.csv"
BUFFER_MD_FILE: Path = REPORT_DIR / "buffer_radius_report.md"


# ── Public API ─────────────────────────────────────────────────────────────────


def run_buffer_experiment(
    df: pd.DataFrame,
    buildings_gdf: gpd.GeoDataFrame,
    radii: list[int] = DEFAULT_RADII,
) -> pd.DataFrame:
    """
    Evaluate building-feature quality and model performance at multiple buffer radii.

    For each radius in *radii*:
    1. Compute buffer-based building features (one spatial join per radius).
    2. Attach the pre-computed nearest-building distance (computed once).
    3. Train a RandomForest model with the same FEATURE_COLUMNS from config.
    4. Collect R², MAE, RMSE, and spatial coverage statistics.

    Args:
        df:            Heat dataset from :func:`~src.data_loader.load_dataset`.
        buildings_gdf: Building footprints (EPSG:32644 with building_area).
        radii:         List of buffer radii in metres to evaluate.

    Returns:
        DataFrame sorted by R² descending with one row per radius.
    """
    logger.info(
        "=" * 60 + "\n  BUFFER RADIUS EXPERIMENT – radii: %s m\n" + "=" * 60,
        radii,
    )

    # ── Shared setup: compute once ─────────────────────────────────────────────
    logger.info("Pre-computing heat GeoDataFrame (shared across all radii) …")
    heat_base: gpd.GeoDataFrame = create_heat_geodataframe(df)

    logger.info("Pre-computing nearest_building_distance (shared across all radii) …")
    with timer("nearest_building_distance", logger):
        heat_base = add_nearest_building_distance(heat_base, buildings_gdf)

    # ── Per-radius experiment ──────────────────────────────────────────────────
    rows: list[dict] = []

    for radius in radii:
        t0 = time.perf_counter()
        logger.info("-" * 50)
        logger.info("Radius = %d m …", radius)

        # One spatial join per radius
        with timer(f"Buffer join ({radius} m)", logger):
            heat_r = add_building_features(heat_base, buildings_gdf, buffer_m=radius)

        # Add non-spatial derived features
        heat_r = add_heat_level(heat_r)
        heat_r = add_cooling_scenario(heat_r)

        # Coverage statistics
        n_with = int((heat_r[COL_BUILDING_COUNT] > 0).sum())
        pct_with = round(n_with / len(heat_r) * 100, 2)
        mean_count = round(float(heat_r[COL_BUILDING_COUNT].mean()), 4)
        mean_area = round(float(heat_r[COL_TOTAL_BUILDING_AREA].mean()), 2)
        mean_ratio = round(float(heat_r[COL_BUILDING_AREA_RATIO].mean()), 6)

        logger.info(
            "  Coverage: %d / %d points (%.1f %%)  mean_count=%.2f  mean_area=%.1f m²",
            n_with, len(heat_r), pct_with, mean_count, mean_area,
        )

        # Train model (uses FEATURE_COLUMNS auto-detect from config)
        model = get_model("random_forest")
        with timer(f"Model training ({radius} m)", logger):
            model, X_train, X_test, y_train, y_test = train_model(
                model, heat_r, FEATURE_COLUMNS, TARGET_COLUMN
            )

        # Evaluate
        metrics = compute_metrics(model, X_test, y_test)

        # Feature importances
        try:
            imp_df = compute_feature_importance(model, X_test.columns.tolist())
            top_feature = imp_df.iloc[0]["feature"] if len(imp_df) else "N/A"
            top_importance = float(imp_df.iloc[0]["importance"]) if len(imp_df) else 0.0
        except Exception:
            top_feature, top_importance = "N/A", 0.0

        elapsed = time.perf_counter() - t0
        logger.info(
            "  R²=%.4f  MAE=%.4f °C  RMSE=%.4f °C  (%.1f s)",
            metrics["r2"], metrics["mae"], metrics["rmse"], elapsed,
        )

        rows.append(
            {
                "radius_m": radius,
                "buffer_area_m2": round(math.pi * radius**2, 1),
                "points_with_buildings": n_with,
                "pct_with_buildings": pct_with,
                "mean_building_count": mean_count,
                "mean_total_area_m2": mean_area,
                "mean_area_ratio": mean_ratio,
                "r2": metrics["r2"],
                "mae": metrics["mae"],
                "rmse": metrics["rmse"],
                "top_feature": top_feature,
                "top_feature_importance": round(top_importance, 4),
                "runtime_s": round(elapsed, 1),
            }
        )

    # Sort by R² descending
    results_df = pd.DataFrame(rows).sort_values("r2", ascending=False).reset_index(drop=True)

    logger.info("=" * 60)
    logger.info("EXPERIMENT COMPLETE – Results (sorted by R²):")
    logger.info("=" * 60)
    for _, row in results_df.iterrows():
        logger.info(
            "  %4d m | R²=%.4f | MAE=%.4f | RMSE=%.4f | coverage=%.1f%%",
            int(row["radius_m"]),
            row["r2"],
            row["mae"],
            row["rmse"],
            row["pct_with_buildings"],
        )

    return results_df


def save_experiment_results(
    results_df: pd.DataFrame,
    current_radius: int = BUILDING_BUFFER_METERS,
) -> None:
    """
    Persist experiment results to CSV and generate a Markdown report.

    Args:
        results_df:      DataFrame from :func:`run_buffer_experiment`.
        current_radius:  Buffer radius used before the experiment (for comparison).
    """
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    # ── CSV ───────────────────────────────────────────────────────────────────
    save_csv(results_df, BUFFER_CSV_FILE, logger=logger)

    # ── Markdown report ────────────────────────────────────────────────────────
    best = results_df.iloc[0]  # already sorted by R² desc
    baseline = results_df[results_df["radius_m"] == current_radius]

    md_lines: list[str] = [
        "# Buffer Radius Experiment Report",
        "",
        f"**Generated**: {time.strftime('%Y-%m-%d %H:%M:%S')}  ",
        f"**Previous radius**: {current_radius} m  ",
        f"**Best radius found**: {int(best['radius_m'])} m  ",
        "",
        "---",
        "",
        "## Results Table (sorted by R²)",
        "",
        "| Radius (m) | Coverage (%) | Mean Building Count | Mean Total Area (m²) | R² | MAE (°C) | RMSE (°C) | Runtime (s) |",
        "|---|---|---|---|---|---|---|---|",
    ]

    for _, row in results_df.iterrows():
        md_lines.append(
            f"| **{int(row['radius_m'])} m** "
            f"{'🏆' if row['radius_m'] == best['radius_m'] else ''}"
            f" | {row['pct_with_buildings']:.1f}% "
            f"| {row['mean_building_count']:.3f} "
            f"| {row['mean_total_area_m2']:.1f} "
            f"| **{row['r2']:.4f}** "
            f"| {row['mae']:.4f} "
            f"| {row['rmse']:.4f} "
            f"| {row['runtime_s']:.1f} |"
        )

    md_lines += [
        "",
        "---",
        "",
        "## Analysis: Why Does One Radius Perform Better?",
        "",
        f"### Winner: {int(best['radius_m'])} m buffer",
        "",
        _generate_analysis(results_df, current_radius),
        "",
        "---",
        "",
        "## Coverage Analysis",
        "",
        "| Radius (m) | Points with Buildings | % Coverage | Avg Building Count |",
        "|---|---|---|---|",
    ]

    for _, row in results_df.sort_values("radius_m").iterrows():
        md_lines.append(
            f"| {int(row['radius_m'])} m "
            f"| {int(row['points_with_buildings'])} / 10,000 "
            f"| {row['pct_with_buildings']:.1f}% "
            f"| {row['mean_building_count']:.3f} |"
        )

    md_lines += [
        "",
        "---",
        "",
        "## Recommendation",
        "",
        f"**Update `BUILDING_BUFFER_METERS` in `src/config.py` to `{int(best['radius_m'])}`.**",
        "",
        f"This change improves R² from "
        f"{float(baseline['r2'].values[0]) if len(baseline) else 0:.4f} "
        f"(radius={current_radius} m) → "
        f"**{float(best['r2']):.4f}** (radius={int(best['radius_m'])} m).",
    ]

    BUFFER_MD_FILE.write_text("\n".join(md_lines), encoding="utf-8")
    logger.info("Buffer radius report saved → %s", BUFFER_MD_FILE)


def auto_update_config(best_radius: int) -> None:
    """
    Automatically rewrite the ``BUILDING_BUFFER_METERS`` value in
    ``src/config.py`` to *best_radius*.

    Uses a regex substitution so no other lines are touched.

    Args:
        best_radius: The winning buffer radius in metres.
    """
    config_path: Path = PROJECT_ROOT / "src" / "config.py"
    original = config_path.read_text(encoding="utf-8")

    # Match the line: BUILDING_BUFFER_METERS: int = <any number>
    pattern = r"(BUILDING_BUFFER_METERS\s*:\s*int\s*=\s*)\d+"
    replacement = rf"\g<1>{best_radius}"
    updated = re.sub(pattern, replacement, original)

    if updated == original:
        logger.warning(
            "Could not find BUILDING_BUFFER_METERS in config.py – skipping auto-update."
        )
        return

    config_path.write_text(updated, encoding="utf-8")
    logger.info(
        "config.py updated: BUILDING_BUFFER_METERS = %d m  ← %s",
        best_radius,
        config_path,
    )


# ── Private helpers ────────────────────────────────────────────────────────────


def _generate_analysis(results_df: pd.DataFrame, current_radius: int) -> str:
    """Generate a human-readable analysis paragraph for the Markdown report."""
    best = results_df.iloc[0]
    worst = results_df.iloc[-1]
    radii_sorted = results_df.sort_values("radius_m")

    lines = []

    # Coverage trend
    lines.append("**Coverage trend** (how radius affects data density):")
    lines.append("")
    for _, row in radii_sorted.iterrows():
        marker = "← best R²" if row["radius_m"] == best["radius_m"] else ""
        lines.append(
            f"- **{int(row['radius_m'])} m**: {row['pct_with_buildings']:.1f}% of points "
            f"have ≥1 building in buffer  {marker}"
        )
    lines.append("")

    # Why best radius wins
    lines.append(
        f"The **{int(best['radius_m'])} m** radius achieves the highest R² = {best['r2']:.4f} "
        f"({best['pct_with_buildings']:.1f}% coverage). "
    )
    if best["radius_m"] > current_radius:
        lines.append(
            f"Increasing the buffer from {current_radius} m to {int(best['radius_m'])} m "
            f"captures more buildings per heat point, enriching the spatial features "
            f"(building_count, total_building_area, etc.) for a larger fraction of the dataset. "
            f"When only {results_df[results_df['radius_m'] == current_radius]['pct_with_buildings'].values[0]:.1f}% "
            f"of points have buildings in the {current_radius} m buffer, "
            f"most rows have zero-valued building features, providing little signal."
        )
    elif best["radius_m"] < current_radius:
        lines.append(
            f"Smaller buffers keep building features local and precise, "
            f"reducing noise from distant buildings that may not thermally influence the point."
        )
    else:
        lines.append(
            f"The current {current_radius} m radius is already optimal."
        )

    lines.append("")
    lines.append(
        f"The worst performer is **{int(worst['radius_m'])} m** (R²={worst['r2']:.4f}). "
    )
    if worst["radius_m"] == min(results_df["radius_m"]):
        lines.append(
            "Very small buffers capture too few buildings (extreme sparsity), "
            "making the features uninformative."
        )
    else:
        lines.append(
            "Very large buffers average over too wide an area, diluting the local "
            "thermal signal and introducing buildings that are too far away to influence "
            "the measurement point."
        )

    return "\n".join(lines)
