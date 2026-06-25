"""
main.py
=======
Single entry-point for the ISRO Urban Heat Mitigation pipeline.

Usage
-----
    python main.py --train      # Load data → engineer features → train & evaluate model
    python main.py --predict    # Load saved model → batch predict → export CSV + GeoJSON
    python main.py --map        # Generate interactive heat + cooling maps
    python main.py --all        # Run the complete pipeline end-to-end

Each flag can be combined:
    python main.py --train --map
"""

from __future__ import annotations

import argparse
import sys
import time

# ── Bootstrap: ensure src is importable from project root ─────────────────────
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

# ── Internal modules ───────────────────────────────────────────────────────────
from src.utils import setup_logging, ensure_dirs, save_csv, save_json, timer
from src.config import (
    ENGINEERED_DATASET_FILE,
    EVAL_REPORT_FILE,
    FEATURE_IMPORTANCE_FILE,
    FEATURE_COLUMNS,
    HEAT_MAP_FILE,
    COOLING_MAP_FILE,
    MODEL_FILE,
    PREDICTIONS_FILE,
    TARGET_COLUMN,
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
    """Run the complete end-to-end pipeline: train → predict → map."""
    start = time.perf_counter()

    logger.info("=" * 60)
    logger.info("  ISRO Urban Heat Mitigation – FULL PIPELINE")
    logger.info("=" * 60)

    # ── Phase 1: Training ──────────────────────────────────────────────────────
    train_result = run_train(args=argparse.Namespace())

    # ── Phase 2: Prediction ────────────────────────────────────────────────────
    pred_result = run_predict(
        model=train_result["model"],
        heat_gdf=train_result["heat_gdf"],
    )

    # ── Phase 3: Maps ──────────────────────────────────────────────────────────
    run_map(
        heat_gdf=train_result["heat_gdf"],
        result_gdf=pred_result["result_gdf"],
    )

    elapsed = time.perf_counter() - start

    # ── Final summary ──────────────────────────────────────────────────────────
    report = train_result["eval_report"]
    metrics = report.get("metrics", {})

    logger.info("")
    logger.info("=" * 60)
    logger.info("  ✅ Project Completed Successfully")
    logger.info("=" * 60)
    logger.info("  R²   = %.4f", metrics.get("r2", 0))
    logger.info("  MAE  = %.4f °C", metrics.get("mae", 0))
    logger.info("  RMSE = %.4f °C", metrics.get("rmse", 0))
    logger.info("  Total runtime: %.1f s", elapsed)
    logger.info("")
    logger.info("  Outputs written to:")
    logger.info("    Model   → %s", MODEL_FILE)
    logger.info("    Heat map → %s", HEAT_MAP_FILE)
    logger.info("    Cooling  → %s", COOLING_MAP_FILE)
    logger.info("    Report   → %s", EVAL_REPORT_FILE)
    logger.info("    Predictions → %s", PREDICTIONS_FILE)
    logger.info("=" * 60)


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
    return parser


def main() -> None:
    """Parse CLI arguments and dispatch to the appropriate pipeline stage(s)."""
    ensure_dirs()
    parser = _build_parser()
    args = parser.parse_args()

    # Default to --all if no flag given
    if not any([args.train, args.predict, args.map, args.all]):
        logger.info("No flag specified – running full pipeline (--all).")
        args.all = True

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
