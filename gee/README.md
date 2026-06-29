# Google Earth Engine (GEE) Remote Sensing Pipeline

This subdirectory contains the remote sensing pipeline to extract raw Landsat 8/9 imagery, compute indices (NDVI, NDBI, NDWI, SAVI, EVI, LST), sample geolocated pixels for Lucknow District, and prepare the dataset for model training.

## Folder Contents
- `gee_pipeline.js`: The JavaScript code designed for the [Google Earth Engine Code Editor](https://code.earthengine.google.com/).
- `export_features.py`: Preprocessing python utility to convert the raw GEE output CSV into the format expected by the ML pipeline.

---

## 1. Google Earth Engine JavaScript Pipeline

### Prerequisites
1. Sign up for a free GEE Developer account at [earthengine.google.com](https://earthengine.google.com/).
2. Open the [GEE Code Editor UI](https://code.earthengine.google.com/).

### Instructions
1. Copy the entire contents of [`gee_pipeline.js`](gee_pipeline.js).
2. Paste the code into the main editor window of the GEE Code Editor.
3. Click the **Run** button at the top of the Code Editor.
4. Go to the **Tasks** tab in the top-right panel.
5. You will see a task named `lucknow_gee_features_export`. Click the **Run** button next to it.
6. A dialog box will appear. Keep the default settings (export to Google Drive as CSV) and click **Run**.
7. Once the task finishes running (turns from blue to green, takes about 1-3 minutes), locate the exported CSV file in your Google Drive.
8. Download the CSV file and place it in the `data/generated/` folder of this project (create the folder if it does not exist).
   - Expected path: `data/generated/lucknow_gee_features_export.csv`

---

## 2. Python Preprocessing Script (`export_features.py`)

This utility converts the GEE exported CSV into the format expected by our training pipeline:
- Renames `LST` (Land Surface Temperature) to `Temperature`.
- Keeps the `NDVI` vegetation index.
- Packs the `longitude` and `latitude` columns into a valid GeoJSON string inside the `.geo` column, mapping `system:index` values sequentially.
- Backs up the original `data/Lucknow_Heat_Dataset.csv` and replaces it with the newly extracted satellite features.

### Authentication & Environment Setup (Optional)
If you wish to use the GEE Python API directly on your machine in the future:
1. Initialize Earth Engine credentials:
   ```bash
   python -c "import ee; ee.Authenticate()"
   ```
   Follow the instructions in the browser window to authenticate with your GEE account.

### How to Run the Preprocessor
Navigate to the project root directory and run the following command using your virtual environment:

```bash
python gee/export_features.py
```

#### CLI Options:
- `--input`: Explicitly specify the path to your GEE CSV file. (By default, it automatically scans `data/generated/`).
- `--output`: Explicitly specify the destination path for the formatted output CSV. (Defaults to overwriting `data/Lucknow_Heat_Dataset.csv`).
- `--no-backup`: Skips making a backup copy (`data/Lucknow_Heat_Dataset_backup.csv`) before overwriting.

---

## 3. Expected Outputs & Schemas

### GEE Export Columns (Raw GEE output):
- `latitude` (degrees)
- `longitude` (degrees)
- `NDVI` (Normalized Difference Vegetation Index)
- `NDBI` (Normalized Difference Built-Up Index)
- `NDWI` (Normalized Difference Water Index)
- `SAVI` (Soil Adjusted Vegetation Index)
- `EVI` (Enhanced Vegetation Index)
- `LST` (Land Surface Temperature in Celsius, scaled from ST_B10)
- `Date` (aggregate median date string)
- `CloudCover` (aggregate mean cloud cover)

### ML Pipeline Columns (Formatted output in `data/Lucknow_Heat_Dataset.csv`):
- `system:index` (integer row ID)
- `NDVI` (vegetation index float)
- `Temperature` (LST temperature in Celsius float)
- `.geo` (GeoJSON Point geometry string, e.g. `{"type":"Point","coordinates":[80.9,26.8]}`)
