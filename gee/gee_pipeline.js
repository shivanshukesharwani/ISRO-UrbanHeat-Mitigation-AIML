/**
 * Google Earth Engine Remote Sensing Pipeline
 * ===========================================
 * 
 * Script: gee_pipeline.js
 * Location: Run this script inside the Google Earth Engine JavaScript Code Editor (https://code.earthengine.google.com/)
 * 
 * Objectives:
 * 1. Filter Area of Interest (AOI) to Lucknow District.
 * 2. Load Landsat 8/9 Level 2 Collection 2 imagery.
 * 3. Mask clouds and shadows using the QA_PIXEL band.
 * 4. Generate a median composite for summer months (high UHI variation).
 * 5. Compute remote sensing indices: NDVI, NDBI, NDWI, SAVI, EVI, and LST.
 * 6. Load MS/USGS global building footprints for Lucknow if needed.
 * 7. Sample 10,000 pixels inside Lucknow ADM2 district.
 * 8. Export the sampled dataset as a CSV file to Google Drive.
 */

// 1. AREA OF INTEREST (Lucknow District, India)
var lucknow = ee.FeatureCollection("FAO/GAUL/2015/level2")
  .filter(ee.Filter.and(
    ee.Filter.eq('ADM1_NAME', 'Uttar Pradesh'),
    ee.Filter.eq('ADM2_NAME', 'Lucknow')
  ));

Map.centerObject(lucknow, 10);
Map.addLayer(lucknow, {color: 'blue'}, 'Lucknow District AOI', false);

// 2. LANDSAT 8 & 9 COLLECTION 2 TIER 1 LEVEL 2 IMAGERY
var l8 = ee.ImageCollection("LANDSAT/LC08/C02/T1_L2");
var l9 = ee.ImageCollection("LANDSAT/LC09/C02/T1_L2");
var collection = l8.merge(l9);

// 3. CLOUD MASKING FUNCTION
function maskL89SR(image) {
  // Bit 3 = Cloud, Bit 4 = Cloud Shadow in QA_PIXEL
  var qa = image.select('QA_PIXEL');
  var cloudBitMask = 1 << 3;
  var shadowBitMask = 1 << 4;
  var mask = qa.bitwiseAnd(cloudBitMask).eq(0)
               .and(qa.bitwiseAnd(shadowBitMask).eq(0));
  return image.updateMask(mask);
}

// 4. SUMMER DATE FILTERING (March to June 2023)
var startDate = '2023-03-01';
var endDate = '2023-06-30';

var filtered = collection
  .filterBounds(lucknow)
  .filterDate(startDate, endDate)
  .map(maskL89SR);

// Compute aggregate metrics
var meanCloud = filtered.reduceColumns(ee.Reducer.mean(), ['CLOUD_COVER']).get('mean');
var medianDateVal = filtered.reduceColumns(ee.Reducer.median(), ['system:time_start']).get('median');
var dateStr = ee.Date(medianDateVal).format('yyyy-MM-dd');

// 5. MEDIAN COMPOSITE & CALIBRATION
var median = filtered.median().clip(lucknow);

// Scale reflectance bands to physical range [0, 1]
var B2 = median.select('SR_B2').multiply(0.0000275).add(-0.2);
var B3 = median.select('SR_B3').multiply(0.0000275).add(-0.2);
var B4 = median.select('SR_B4').multiply(0.0000275).add(-0.2);
var B5 = median.select('SR_B5').multiply(0.0000275).add(-0.2);
var B6 = median.select('SR_B6').multiply(0.0000275).add(-0.2);
var B7 = median.select('SR_B7').multiply(0.0000275).add(-0.2);

// 6. COMPUTE INDICES
// NDVI
var ndvi = B5.subtract(B4).divide(B5.add(B4)).rename('NDVI');

// NDBI
var ndbi = B6.subtract(B5).divide(B6.add(B5)).rename('NDBI');

// NDWI
var ndwi = B3.subtract(B5).divide(B3.add(B5)).rename('NDWI');

// SAVI (Soil Adjusted Vegetation Index, L = 0.5)
var savi = B5.subtract(B4).multiply(1.5).divide(B5.add(B4).add(0.5)).rename('SAVI');

// EVI (Enhanced Vegetation Index)
var evi = B5.subtract(B4).multiply(2.5)
  .divide(B5.add(B4.multiply(6)).subtract(B2.multiply(7.5)).add(1))
  .rename('EVI');

// LST (Kelvin to Celsius)
var lst = median.select('ST_B10')
  .multiply(0.00341802).add(149.0) // Convert DN to Kelvin
  .subtract(273.15)               // Kelvin to Celsius
  .rename('LST');

// Create final multiband image
var finalImage = ndvi
  .addBands(ndbi)
  .addBands(ndwi)
  .addBands(savi)
  .addBands(evi)
  .addBands(lst)
  .addBands(ee.Image.constant(meanCloud).rename('CloudCover'))
  .addBands(ee.Image.constant(medianDateVal).rename('Date'));

// Add layers to GEE map
Map.addLayer(ndvi, {min: -0.1, max: 0.5, palette: ['blue', 'white', 'green']}, 'NDVI');
Map.addLayer(lst, {min: 20, max: 45, palette: ['blue', 'yellow', 'red']}, 'LST (Celsius)');

// 7. OSM BUILDING LAYER / MS BUILDINGS FOOTPRINTS
var buildings = ee.FeatureCollection("MS/USGS/Buildings");
var lucknowBuildings = buildings.filterBounds(lucknow);
Map.addLayer(lucknowBuildings, {color: 'orange'}, 'Microsoft/OSM Buildings Footprints', false);

// 8. SAMPLE PIXELS
var samples = finalImage.sample({
  region: lucknow,
  scale: 100, // 100m scale translates roughly to ~10,000 spatial pixels
  numPixels: 10000,
  geometries: true // Includes lat/lon coordinates
});

// Map coordinates to explicit table columns
var processedSamples = samples.map(function(feature) {
  var coords = feature.geometry().coordinates();
  return feature.set({
    'longitude': coords.get(0),
    'latitude': coords.get(1),
    'Date': dateStr // Use formatted date string
  });
});

// 9. EXPORT TO DRIVE
Export.table.toDrive({
  collection: processedSamples,
  description: 'lucknow_gee_features_export',
  fileFormat: 'CSV',
  selectors: ['latitude', 'longitude', 'NDVI', 'NDBI', 'NDWI', 'SAVI', 'EVI', 'LST', 'Date', 'CloudCover']
});

print("GEE Setup Complete. Please click 'Run' in the tasks tab to export the CSV to Google Drive.");
