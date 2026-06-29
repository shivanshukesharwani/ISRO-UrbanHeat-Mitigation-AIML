"""
main.py
=======
Single entry-point for the ISRO Urban Heat Mitigation pipeline.

Usage
-----
    python main.py --train        # Load data → engineer features → train & evaluate model
    python main.py --predict      # Load saved model → batch predict → export CSV + GeoJSON
    python main.py --map          # Generate interactive heat + cooling maps
    python main.py --all          # Run the complete pipeline end-to-end
    python main.py --experiment   # Run multi-scale buffer radius optimisation

Each flag can be combined:
    python main.py --train --map
"""

from __future__ import annotations

import argparse
import sys
import time
from typing import Any

# ── Bootstrap: ensure src is importable from project root ─────────────────────
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

# ── Internal modules ───────────────────────────────────────────────────────────
from src.utils import setup_logging, ensure_dirs, save_csv, save_json, timer
from src.config import (
    BEST_MODEL_FILE,
    ENGINEERED_DATASET_FILE,
    EVAL_REPORT_FILE,
    FEATURE_IMPORTANCE_FILE,
    FEATURE_COLUMNS,
    HEAT_MAP_FILE,
    COOLING_MAP_FILE,
    MODEL_COMPARISON_FILE,
    MODEL_FILE,
    PREDICTIONS_FILE,
    SPATIAL_CV_RESULTS_FILE,
    SPATIAL_CV_SUMMARY_FILE,
    SPATIAL_CV_REPORT_FILE,
    TARGET_COLUMN,
    SHAP_REPORT_FILE,
    SHAP_CONTRIBUTIONS_FILE,
)

# ── Logger (initialised before any import that logs) ──────────────────────────
logger = setup_logging("isro_pipeline")


def run_train(args: argparse.Namespace) -> dict:
    """
    Execute the training sub-pipeline:
    1. Load dataset
    2. Validate dataset
    3. Load building GeoJSON
    4. Engineer all features
    5. Train RandomForest model
    6. Evaluate model
    7. Save model + reports

    Returns:
        Dictionary with keys ``model``, ``heat_gdf``, ``eval_report``,
        ``X_test``, ``y_test``.
    """
    from src.data_loader import load_dataset, load_building_data, validate_dataset
    from src.feature_engineering import engineer_all_features
    from src.train_model import get_model, train_model, evaluate_model, save_model
    from src.evaluation import generate_evaluation_report, save_evaluation_report

    logger.info("=" * 60)
    logger.info("  ISRO Urban Heat Mitigation – TRAINING PIPELINE")
    logger.info("=" * 60)

    # Step 1 – Load dataset
    logger.info("[1/7] Loading dataset …")
    with timer("Load dataset", logger):
        df = load_dataset()

    # Step 2 – Validate
    logger.info("[2/7] Validating dataset …")
    valid = validate_dataset(df)
    if not valid:
        logger.warning("Dataset validation raised warnings – continuing with caution.")

    # Step 3 – Load building data
    logger.info("[3/7] Loading building GeoJSON …")
    with timer("Load buildings", logger):
        buildings_gdf = load_building_data()

    # Step 4 – Feature engineering
    logger.info("[4/7] Engineering features …")
    with timer("Feature engineering", logger):
        heat_gdf = engineer_all_features(df, buildings_gdf)

    # Persist the engineered dataset
    save_csv(
        heat_gdf.drop(columns=["geometry"], errors="ignore"),
        ENGINEERED_DATASET_FILE,
        logger=logger,
    )

    # Step 5 – Train model
    logger.info("[5/7] Training RandomForest model …")
    model = get_model("random_forest")
    with timer("Model training", logger):
        model, X_train, X_test, y_train, y_test = train_model(
            model, heat_gdf, FEATURE_COLUMNS, TARGET_COLUMN
        )

    # Step 6 – Evaluate
    logger.info("[6/7] Evaluating model …")
    eval_report = generate_evaluation_report(model, X_test, y_test, heat_gdf)
    save_evaluation_report(eval_report, EVAL_REPORT_FILE, FEATURE_IMPORTANCE_FILE)

    # Step 7 – Save model
    logger.info("[7/7] Saving model …")
    save_model(model, MODEL_FILE)

    logger.info("✅ Training pipeline complete.")
    return {
        "model": model,
        "heat_gdf": heat_gdf,
        "eval_report": eval_report,
        "X_test": X_test,
        "y_test": y_test,
    }


def run_predict(
    model=None,
    heat_gdf=None,
) -> dict:
    """
    Execute the prediction sub-pipeline:
    1. Load model (if not provided)
    2. Load + engineer features (if heat_gdf not provided)
    3. Batch prediction
    4. Model-based cooling scenario
    5. Export CSV + GeoJSON

    Args:
        model:    Pre-loaded model (from ``run_train``).  If ``None``,
                  loaded from disk.
        heat_gdf: Pre-engineered GeoDataFrame.  If ``None``, built from
                  scratch.

    Returns:
        Dictionary with ``result_gdf``.
    """
    from src.train_model import load_model
    from src.prediction import batch_prediction, predict_cooling, export_predictions

    logger.info("=" * 60)
    logger.info("  ISRO Urban Heat Mitigation – PREDICTION PIPELINE")
    logger.info("=" * 60)

    # Load model if not passed
    if model is None:
        logger.info("[1/3] Loading saved model …")
        model = load_model(MODEL_FILE)
    else:
        logger.info("[1/3] Using in-memory model …")

    # Build feature data if not passed
    if heat_gdf is None:
        logger.info("[1/3] Rebuilding feature dataset …")
        from src.data_loader import load_dataset, load_building_data
        from src.feature_engineering import engineer_all_features
        df = load_dataset()
        buildings_gdf = load_building_data()
        heat_gdf = engineer_all_features(df, buildings_gdf)

    # Batch prediction
    logger.info("[2/3] Running batch prediction …")
    with timer("Batch prediction", logger):
        result_gdf = batch_prediction(model, heat_gdf)

    # Cooling scenario
    logger.info("[2/3] Computing model-based cooling scenario …")
    with timer("Cooling scenario", logger):
        result_gdf = predict_cooling(model, result_gdf)

    # Export
    logger.info("[3/3] Exporting predictions …")
    export_predictions(result_gdf, PREDICTIONS_FILE)

    logger.info("✅ Prediction pipeline complete.")
    return {"result_gdf": result_gdf}


def run_map(heat_gdf=None, result_gdf=None) -> None:
    """
    Generate and save interactive Folium maps.

    Args:
        heat_gdf:   Featured GeoDataFrame for the heat map.
        result_gdf: GeoDataFrame with predictions for the cooling map.
    """
    from src.visualization import generate_heat_map, generate_cooling_map, save_map

    logger.info("=" * 60)
    logger.info("  ISRO Urban Heat Mitigation – MAP GENERATION")
    logger.info("=" * 60)

    # Build data if not supplied
    if heat_gdf is None:
        from src.data_loader import load_dataset, load_building_data
        from src.feature_engineering import engineer_all_features
        df = load_dataset()
        buildings_gdf = load_building_data()
        heat_gdf = engineer_all_features(df, buildings_gdf)

    if result_gdf is None and MODEL_FILE.exists():
        from src.train_model import load_model
        from src.prediction import batch_prediction, predict_cooling
        model = load_model(MODEL_FILE)
        result_gdf = batch_prediction(model, heat_gdf)
        result_gdf = predict_cooling(model, result_gdf)

    # Heat map
    logger.info("[1/2] Generating heat map …")
    with timer("Heat map generation", logger):
        heat_map = generate_heat_map(heat_gdf)
    save_map(heat_map, HEAT_MAP_FILE)

    # Cooling map
    if result_gdf is not None:
        logger.info("[2/2] Generating cooling scenario map …")
        with timer("Cooling map generation", logger):
            cooling_map = generate_cooling_map(result_gdf)
        save_map(cooling_map, COOLING_MAP_FILE)
    else:
        logger.warning(
            "No trained model found at %s – skipping cooling map. "
            "Run --train first.", MODEL_FILE
        )

    logger.info("✅ Map generation complete.")


def run_all() -> None:
    """Run the complete end-to-end pipeline: train → benchmark → spatial CV → predict → map."""
    start = time.perf_counter()

    logger.info("=" * 60)
    logger.info("  ISRO Urban Heat Mitigation – FULL PIPELINE")
    logger.info("=" * 60)

    # ── Phase 1: Training ───────────────────────────────────────────────
    train_result = run_train(args=argparse.Namespace())

    # ── Phase 2: Model Benchmarking ──────────────────────────────────────
    updated_report = run_benchmark_pipeline(
        heat_gdf=train_result["heat_gdf"],
        train_eval_report=train_result["eval_report"],
    )
    train_result["eval_report"] = updated_report

    # ── Phase 3: Spatial Cross Validation ────────────────────────────────
    from src.train_model import load_model as _load_model
    best_model = _load_model(BEST_MODEL_FILE)
    spatial_summary = run_spatial_cv_pipeline(
        heat_gdf=train_result["heat_gdf"],
        best_model=best_model,
        random_split_metrics=train_result["eval_report"].get("metrics"),
    )

    # ── Phase 3.5: Explainable AI (SHAP) ─────────────────────────────────
    run_explainability_pipeline(
        heat_gdf=train_result["heat_gdf"],
        best_model=best_model,
    )

    # ── Phase 4: Prediction (reuse already-loaded best model) ────────────
    pred_result = run_predict(
        model=best_model,
        heat_gdf=train_result["heat_gdf"],
    )

    # ── Phase 5: Maps ─────────────────────────────────────────────────────
    run_map(
        heat_gdf=train_result["heat_gdf"],
        result_gdf=pred_result["result_gdf"],
    )

    elapsed = time.perf_counter() - start

    # ── Final summary ─────────────────────────────────────────────
    report  = train_result["eval_report"]
    metrics = report.get("metrics", {})

    logger.info("")
    logger.info("=" * 60)
    logger.info("  ✅ Project Completed Successfully")
    logger.info("=" * 60)
    logger.info("  Random-split R²   = %.4f", metrics.get("r2", 0))
    logger.info("  Random-split MAE  = %.4f °C", metrics.get("mae", 0))
    logger.info("  Random-split RMSE = %.4f °C", metrics.get("rmse", 0))
    logger.info("  Spatial CV Mean R² = %.4f  (+/- %.4f)",
                spatial_summary.get("mean_r2", 0),
                spatial_summary.get("std_r2", 0))
    logger.info("  Total runtime: %.1f s", elapsed)
    logger.info("")
    logger.info("  Outputs written to:")
    logger.info("    Model        → %s", MODEL_FILE)
    logger.info("    Heat map     → %s", HEAT_MAP_FILE)
    logger.info("    Cooling      → %s", COOLING_MAP_FILE)
    logger.info("    Report       → %s", EVAL_REPORT_FILE)
    logger.info("    Predictions  → %s", PREDICTIONS_FILE)
    logger.info("    Best model   → %s", BEST_MODEL_FILE)
    logger.info("    Comparison   → %s", MODEL_COMPARISON_FILE)
    logger.info("    Spatial CV   → %s", SPATIAL_CV_RESULTS_FILE)
    logger.info("    Spatial rpt  → %s", SPATIAL_CV_REPORT_FILE)
    logger.info("    SHAP report  → %s", SHAP_REPORT_FILE)
    logger.info("    SHAP CSV     → %s", SHAP_CONTRIBUTIONS_FILE)
    logger.info("=" * 60)

def run_benchmark_pipeline(
    heat_gdf: "gpd.GeoDataFrame",  # noqa: F821
    train_eval_report: dict,
) -> dict:
    """
    Run the model benchmarking pipeline.

    Trains and evaluates 4 regressors (RF tuned, ExtraTrees, GBT, XGBoost tuned)
    on the same feature data, selects the best, saves ``best_model.pkl``,
    updates the evaluation report, and saves comparison artefacts.

    Args:
        heat_gdf:         Engineered GeoDataFrame from ``run_train``.
        train_eval_report: Evaluation report dict from ``run_train``.

    Returns:
        Updated evaluation report dict with benchmark results added.
    """
    from src.model_benchmark import (
        run_benchmark,
        save_benchmark_outputs,
        save_best_model,
        update_eval_report_with_benchmark,
    )
    from src.evaluation import save_evaluation_report

    logger.info("=" * 60)
    logger.info("  ISRO Urban Heat Mitigation – MODEL BENCHMARKING")
    logger.info("=" * 60)

    with timer("Model benchmark (4 models)", logger):
        results_df, best_model, results_list = run_benchmark(heat_gdf)

    # Save comparison CSV + per-model importance CSVs
    save_benchmark_outputs(results_df, results_list)

    # Save best model
    save_best_model(best_model, BEST_MODEL_FILE)

    # Update evaluation report
    best_name = results_df.iloc[0]["model"]
    updated_report = update_eval_report_with_benchmark(
        train_eval_report, results_df, best_name
    )
    save_evaluation_report(updated_report, EVAL_REPORT_FILE, FEATURE_IMPORTANCE_FILE)

    logger.info("")
    logger.info("=" * 60)
    logger.info("  ✅ Benchmark complete")
    logger.info("=" * 60)
    logger.info("  Winner: %s", best_name)
    logger.info("  Best R²: %.4f", float(results_df.iloc[0]["r2"]))
    logger.info("  Comparison CSV → %s", MODEL_COMPARISON_FILE)
    logger.info("  Best model pkl → %s", BEST_MODEL_FILE)
    logger.info("=" * 60)

    return updated_report


def run_spatial_cv_pipeline(
    heat_gdf: Any,
    best_model: Any,
    random_split_metrics: dict | None = None,
) -> dict:
    """
    Run the spatial cross-validation pipeline.

    Executes GroupKFold spatial CV using the winning benchmark model,
    saves ``spatial_cv_results.csv``, ``spatial_cv_summary.json``, and
    ``SPATIAL_CV_REPORT.md``.

    Args:
        heat_gdf:              Engineered GeoDataFrame from ``run_train``.
        best_model:            Best fitted estimator from the benchmark.
        random_split_metrics:  Metrics from the random-split evaluation for
                               leakage comparison (optional).

    Returns:
        Spatial CV summary dict (mean_r2, std_r2, mean_mae, mean_rmse, ...).
    """
    from src.spatial_validation import (
        spatial_cross_validate,
        save_spatial_results,
        generate_spatial_validation_report,
    )

    logger.info("=" * 60)
    logger.info("  ISRO Urban Heat Mitigation – SPATIAL CROSS VALIDATION")
    logger.info("=" * 60)

    with timer("Spatial cross-validation (GroupKFold)", logger):
        fold_results, summary = spatial_cross_validate(
            best_model=best_model,
            heat_gdf=heat_gdf,
        )

    save_spatial_results(fold_results, summary,
                         results_path=SPATIAL_CV_RESULTS_FILE,
                         summary_path=SPATIAL_CV_SUMMARY_FILE)

    generate_spatial_validation_report(
        fold_results=fold_results,
        summary=summary,
        random_split_metrics=random_split_metrics,
        report_path=SPATIAL_CV_REPORT_FILE,
    )

    logger.info("")
    logger.info("=" * 60)
    logger.info("  ✅ Spatial CV complete")
    logger.info("=" * 60)
    logger.info("  Mean R2   : %.4f  (+/- %.4f)", summary["mean_r2"],  summary["std_r2"])
    logger.info("  Mean MAE  : %.4f C  (+/- %.4f)", summary["mean_mae"],  summary["std_mae"])
    logger.info("  Mean RMSE : %.4f C  (+/- %.4f)", summary["mean_rmse"], summary["std_rmse"])
    logger.info("  Results CSV  → %s", SPATIAL_CV_RESULTS_FILE)
    logger.info("  Summary JSON → %s", SPATIAL_CV_SUMMARY_FILE)
    logger.info("  Report MD    → %s", SPATIAL_CV_REPORT_FILE)
    logger.info("=" * 60)

    return summary


def run_explainability_pipeline(
    heat_gdf: Any,
    best_model: Any,
) -> None:
    """
    Run the SHAP Explainable AI pipeline.

    Computes SHAP values, generates summary, bar, dependence, and waterfall plots,
    exports feature contributions to CSV, and generates SHAP_REPORT.md.

    Args:
        heat_gdf:   Engineered GeoDataFrame.
        best_model: Trained estimator (from the benchmark/best model file).
    """
    from src.explainability import (
        compute_shap_values,
        generate_summary_plot,
        generate_bar_plot,
        generate_dependence_plots,
        generate_waterfall_plot,
        export_feature_contributions,
        generate_shap_report,
    )
    from src.config import (
        SHAP_SUMMARY_PLOT,
        SHAP_BAR_PLOT,
        EXPLAINABILITY_DIR,
        SHAP_WATERFALL_PLOT,
        SHAP_CONTRIBUTIONS_FILE,
        SHAP_REPORT_FILE,
    )

    logger.info("")
    logger.info("[INFO] ===========================================")
    logger.info("Explainable AI (SHAP)")
    logger.info("===========================================")

    logger.info("Loading best model...")
    # best_model is already loaded in calling environment, so we proceed directly
    
    # Compute SHAP values
    X = heat_gdf[FEATURE_COLUMNS]
    _, shap_values = compute_shap_values(best_model, X)

    # Generate Summary Plot
    generate_summary_plot(shap_values, X, SHAP_SUMMARY_PLOT)

    # Generate Bar Plot
    generate_bar_plot(shap_values, X, SHAP_BAR_PLOT)

    # Generate Dependence Plot
    generate_dependence_plots(shap_values, X, EXPLAINABILITY_DIR)

    # Generate Waterfall Plot
    generate_waterfall_plot(shap_values, X, SHAP_WATERFALL_PLOT)

    # Saving CSV
    export_feature_contributions(shap_values, X, SHAP_CONTRIBUTIONS_FILE)

    # Generating SHAP Report
    generate_shap_report(shap_values, X, SHAP_REPORT_FILE)

    logger.info("Explainability Complete.")


def run_experiment() -> None:
    """
    Run the multi-scale buffer radius optimisation experiment.


    Evaluates buffer radii [50, 100, 250, 500] m, trains the same
    RandomForest model for each, saves a comparison CSV + Markdown report,
    auto-updates ``config.py`` with the best radius, then re-runs the
    complete training pipeline with the winning radius.
    """
    from src.data_loader import load_dataset, load_building_data
    from src.buffer_experiment import (
        run_buffer_experiment,
        save_experiment_results,
        auto_update_config,
        DEFAULT_RADII,
        BUFFER_CSV_FILE,
        BUFFER_MD_FILE,
    )
    import importlib
    import src.config as _cfg

    logger.info("=" * 60)
    logger.info("  BUFFER RADIUS EXPERIMENT")
    logger.info("=" * 60)

    # Load shared data
    logger.info("Loading dataset and building data …")
    df = load_dataset()
    buildings_gdf = load_building_data()

    current_radius = _cfg.BUILDING_BUFFER_METERS

    # Run experiment
    results_df = run_buffer_experiment(df, buildings_gdf, radii=DEFAULT_RADII)

    # Save comparison CSV + MD report
    save_experiment_results(results_df, current_radius=current_radius)

    # Determine best radius
    best_radius = int(results_df.iloc[0]["radius_m"])
    best_r2 = float(results_df.iloc[0]["r2"])
    old_r2 = float(
        results_df[results_df["radius_m"] == current_radius]["r2"].values[0]
        if len(results_df[results_df["radius_m"] == current_radius]) > 0
        else 0
    )

    logger.info("")
    logger.info("Best radius: %d m  (R²=%.4f vs previous R²=%.4f at %d m)",
                best_radius, best_r2, old_r2, current_radius)

    # Auto-update config.py
    if best_radius != current_radius:
        auto_update_config(best_radius)
        logger.info("config.py updated → BUILDING_BUFFER_METERS = %d m", best_radius)
    else:
        logger.info("Current radius (%d m) is already optimal — config.py unchanged.",
                    current_radius)

    logger.info("")
    logger.info("Outputs:")
    logger.info("  Comparison CSV → %s", BUFFER_CSV_FILE)
    logger.info("  Markdown report → %s", BUFFER_MD_FILE)
    logger.info("")
    logger.info("✅ Buffer experiment complete.  Running full pipeline with best radius (%d m) …",
                best_radius)
    logger.info("")

    # Re-run full pipeline in a fresh subprocess so the updated config.py
    # (with the new BUILDING_BUFFER_METERS) is loaded fresh — avoids module cache.
    import subprocess
    result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--all"],
        cwd=str(Path(__file__).resolve().parent),
        check=False,
    )
    if result.returncode != 0:
        logger.error("Final --all run exited with code %d", result.returncode)
    else:
        logger.info("✅ Final --all pipeline with %d m buffer completed successfully.", best_radius)


# ── CLI ────────────────────────────────────────────────────────────────────────


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python main.py",
        description=(
            "ISRO Urban Heat Mitigation – ML Pipeline\n\n"
            "Analyse Land Surface Temperature in Lucknow using NDVI\n"
            "and building density features."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python main.py --all          # full pipeline\n"
            "  python main.py --train        # train & evaluate model\n"
            "  python main.py --predict      # generate predictions\n"
            "  python main.py --map          # generate maps\n"
            "  python main.py --train --map  # train then map\n"
        ),
    )
    parser.add_argument(
        "--train",
        action="store_true",
        help="Run the training pipeline (load → features → train → evaluate → save).",
    )
    parser.add_argument(
        "--predict",
        action="store_true",
        help="Run batch prediction using the saved model.",
    )
    parser.add_argument(
        "--map",
        action="store_true",
        help="Generate interactive heat and cooling scenario maps.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run the complete pipeline: --train + --predict + --map.",
    )
    parser.add_argument(
        "--experiment",
        action="store_true",
        help=(
            "Run multi-scale buffer radius optimisation (50, 100, 250, 500 m), "
            "save comparison report, update config.py with best radius, "
            "then run --all with the winning radius."
        ),
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help=(
            "Run model benchmarking only (RF, ExtraTrees, GBT, XGBoost). "
            "Requires --train to have been run first (or run --all which includes benchmarking)."
        ),
    )
    parser.add_argument(
        "--spatial-cv",
        action="store_true",
        dest="spatial_cv",
        help=(
            "Run spatial cross-validation (GroupKFold) on the best model. "
            "Requires --train and --benchmark to have been run first "
            "(or run --all which includes spatial CV)."
        ),
    )
    parser.add_argument(
        "--explain",
        action="store_true",
        dest="explain",
        help=(
            "Run SHAP explainability on the best model. "
            "Requires model benchmarking to have been run first."
        ),
    )
    return parser


def main() -> None:
    """Parse CLI arguments and dispatch to the appropriate pipeline stage(s)."""
    ensure_dirs()
    parser = _build_parser()
    args = parser.parse_args()

    # Default to --all if no flag given
    if not any([args.train, args.predict, args.map, args.all,
                args.experiment, args.benchmark, args.spatial_cv, args.explain]):
        logger.info("No flag specified – running full pipeline (--all).")
        args.all = True

    if args.experiment:
        run_experiment()
        return

    if args.benchmark:
        # Standalone benchmark: needs pre-engineered data
        from src.data_loader import load_dataset, load_building_data
        from src.feature_engineering import engineer_all_features
        df = load_dataset()
        bldgs = load_building_data()
        heat_gdf = engineer_all_features(df, bldgs)
        # Load existing RF report if available
        import json
        report = {}
        if EVAL_REPORT_FILE.exists():
            report = json.loads(EVAL_REPORT_FILE.read_text(encoding="utf-8"))
        run_benchmark_pipeline(heat_gdf, report)
        return

    if args.spatial_cv:
        # Standalone spatial CV: needs pre-engineered data + best model
        from src.data_loader import load_dataset, load_building_data
        from src.feature_engineering import engineer_all_features
        from src.train_model import load_model as _lm
        import json
        df = load_dataset()
        bldgs = load_building_data()
        heat_gdf = engineer_all_features(df, bldgs)
        best_model = _lm(BEST_MODEL_FILE)
        rs_metrics = None
        if EVAL_REPORT_FILE.exists():
            rpt = json.loads(EVAL_REPORT_FILE.read_text(encoding="utf-8"))
            rs_metrics = rpt.get("metrics")
        run_spatial_cv_pipeline(heat_gdf, best_model, random_split_metrics=rs_metrics)
        return

    if args.explain:
        # Standalone explainability: needs pre-engineered data + best model
        from src.data_loader import load_dataset, load_building_data
        from src.feature_engineering import engineer_all_features
        from src.train_model import load_model as _lm
        df = load_dataset()
        bldgs = load_building_data()
        heat_gdf = engineer_all_features(df, bldgs)
        best_model = _lm(BEST_MODEL_FILE)
        run_explainability_pipeline(heat_gdf, best_model)
        return

    if args.all:
        run_all()
        return

    # Individual stages (can be combined)
    model = None
    heat_gdf = None
    result_gdf = None

    if args.train:
        result = run_train(args)
        model = result["model"]
        heat_gdf = result["heat_gdf"]

    if args.predict:
        result = run_predict(model=model, heat_gdf=heat_gdf)
        result_gdf = result["result_gdf"]
        if heat_gdf is None:
            heat_gdf = result_gdf  # fallback for map stage

    if args.map:
        run_map(heat_gdf=heat_gdf, result_gdf=result_gdf)


if __name__ == "__main__":
    main()
