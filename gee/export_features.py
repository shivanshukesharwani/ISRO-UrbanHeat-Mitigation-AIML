"""
gee/export_features.py
======================
Python utility to post-process Google Earth Engine exported pixel samples
and format them to serve as a drop-in replacement for the ML pipeline training dataset.
"""

import argparse
import json
import logging
import shutil
from pathlib import Path
import pandas as pd

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger("gee_export_postprocess")


def setup_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert Google Earth Engine export CSV to ML-ready Lucknow Heat Dataset."
    )
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Path to the GEE exported CSV. If not specified, scans data/generated/."
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path to save the formatted CSV. Defaults to data/Lucknow_Heat_Dataset.csv."
    )
    parser.add_argument(
        "--no-backup",
        action="store_true",
        help="Disable backing up the existing ML dataset file before overwrite."
    )
    return parser


def format_gee_export(input_path: Path, output_path: Path, make_backup: bool = True) -> None:
    """
    Format GEE exported features:
    - Map 'LST' to 'Temperature'
    - Map 'longitude' & 'latitude' to '.geo' GeoJSON point string
    - Create 'system:index'
    - Save to target location
    """
    logger.info("Reading GEE exported CSV from %s...", input_path)
    df_raw = pd.read_csv(input_path)

    # Check required columns
    required_cols = ["latitude", "longitude", "NDVI", "LST"]
    missing = [c for c in required_cols if c not in df_raw.columns]
    if missing:
        raise KeyError(
            f"Missing required GEE exported columns: {missing}. "
            f"Required: {required_cols}"
        )

    logger.info("Found %d samples in raw GEE export.", len(df_raw))

    # Format dataframe
    df_formatted = pd.DataFrame()

    # 1. system:index
    df_formatted["system:index"] = df_raw.index

    # 2. NDVI (keep as-is)
    df_formatted["NDVI"] = df_raw["NDVI"]

    # 3. Temperature (mapped from LST)
    df_formatted["Temperature"] = df_raw["LST"]

    # 4. .geo (constructed as GeoJSON Point string: {"type":"Point","coordinates":[longitude,latitude]})
    logger.info("Constructing GeoJSON Point strings for '.geo' column...")
    df_formatted[".geo"] = df_raw.apply(
        lambda r: json.dumps({
            "type": "Point",
            "coordinates": [float(r["longitude"]), float(r["latitude"])]
        }),
        axis=1
    )

    # Validate output features
    logger.info("Running sanity validation on formatted dataset...")
    null_counts = df_formatted.isnull().sum()
    for col, n in null_counts.items():
        if n > 0:
            logger.warning("Column '%s' contains %d null value(s) after formatting.", col, n)

    logger.info("Formatted stats: Temp range [%.2f – %.2f] °C, NDVI range [%.3f – %.3f]",
                df_formatted["Temperature"].min(), df_formatted["Temperature"].max(),
                df_formatted["NDVI"].min(), df_formatted["NDVI"].max())

    # Backup logic
    if make_backup and output_path.exists():
        backup_path = output_path.with_name(output_path.stem + "_backup.csv")
        logger.info("Creating backup of existing dataset: %s", backup_path)
        shutil.copy2(output_path, backup_path)

    # Save formatted dataset
    logger.info("Writing formatted dataset to %s...", output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_formatted.to_csv(output_path, index=False, encoding="utf-8")
    logger.info("Dataset formatting complete! Successfully generated drop-in dataset (%d rows).", len(df_formatted))


def main() -> None:
    parser = setup_parser()
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    data_dir = project_root / "data"
    generated_dir = data_dir / "generated"

    # Resolve input path
    if args.input:
        input_path = Path(args.input)
    else:
        # Scan data/generated/ for any CSV
        csv_files = list(generated_dir.glob("*.csv"))
        if not csv_files:
            # Check default path
            default_path = generated_dir / "lucknow_gee_features_export.csv"
            if default_path.exists():
                input_path = default_path
            else:
                st_err = (
                    f"No GEE CSV exports found in {generated_dir}. "
                    "Please download the exported CSV from Google Drive and place it there, "
                    "or specify the path explicitly using --input."
                )
                logger.error(st_err)
                raise FileNotFoundError(st_err)
        else:
            # Use the first CSV found
            input_path = csv_files[0]
            logger.info("Autodetected input file in data/generated/: %s", input_path.name)

    # Resolve output path
    output_path = Path(args.output) if args.output else (data_dir / "Lucknow_Heat_Dataset.csv")

    try:
        format_gee_export(input_path, output_path, make_backup=not args.no_backup)
    except Exception as e:
        logger.exception("An error occurred during formatting: %s", e)
        exit(1)


if __name__ == "__main__":
    main()
