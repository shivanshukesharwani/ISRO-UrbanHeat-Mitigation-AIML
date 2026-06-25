const fs = require('fs');
const path = require('path');

const root = process.cwd();
const csvPath = path.join(root, 'data', 'Lucknow_Heat_Dataset.csv');
const geoPath = path.join(root, 'data', 'export.geojson');
const outDir = path.join(root, 'visualizations');
fs.mkdirSync(outDir, { recursive: true });

function parseCSV(text) {
  const rows = [];
  let row = [];
  let field = '';
  let inQuotes = false;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    const n = text[i + 1];
    if (inQuotes) {
      if (c === '"' && n === '"') {
        field += '"';
        i++;
      } else if (c === '"') {
        inQuotes = false;
      } else {
        field += c;
      }
    } else if (c === '"') {
      inQuotes = true;
    } else if (c === ',') {
      row.push(field);
      field = '';
    } else if (c === '\n') {
      row.push(field.replace(/\r$/, ''));
      rows.push(row);
      row = [];
      field = '';
    } else {
      field += c;
    }
  }
  if (field.length || row.length) {
    row.push(field.replace(/\r$/, ''));
    rows.push(row);
  }
  return rows;
}

function quantile(vals, q) {
  const a = vals.filter(Number.isFinite).slice().sort((x, y) => x - y);
  if (!a.length) return NaN;
  const pos = (a.length - 1) * q;
  const base = Math.floor(pos);
  const rest = pos - base;
  return a[base + 1] !== undefined ? a[base] + rest * (a[base + 1] - a[base]) : a[base];
}

function stats(vals) {
  const a = vals.filter(Number.isFinite);
  const n = a.length;
  const min = Math.min(...a);
  const max = Math.max(...a);
  const mean = a.reduce((s, v) => s + v, 0) / n;
  const sd = Math.sqrt(a.reduce((s, v) => s + (v - mean) ** 2, 0) / Math.max(1, n - 1));
  const q1 = quantile(a, 0.25);
  const med = quantile(a, 0.5);
  const q3 = quantile(a, 0.75);
  const iqr = q3 - q1;
  const lo = q1 - 1.5 * iqr;
  const hi = q3 + 1.5 * iqr;
  const outliers = a.filter(v => v < lo || v > hi).length;
  return { n, missing: vals.length - n, min, q1, med, mean, q3, max, sd, iqrLow: lo, iqrHigh: hi, outliers };
}

function fmt(v, d = 4) {
  return Number.isFinite(v) ? Number(v).toFixed(d) : 'NA';
}

function escapeXml(s) {
  return String(s).replace(/[&<>]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' })[c]);
}

function histogramSVG(vals, title, xLabel, color, file, bins = 32) {
  const a = vals.filter(Number.isFinite);
  const min = Math.min(...a);
  const max = Math.max(...a);
  const width = 900;
  const height = 520;
  const margin = { l: 72, r: 28, t: 64, b: 72 };
  const innerW = width - margin.l - margin.r;
  const innerH = height - margin.t - margin.b;
  const counts = Array(bins).fill(0);
  for (const v of a) {
    let idx = Math.floor(((v - min) / (max - min || 1)) * bins);
    if (idx === bins) idx = bins - 1;
    counts[idx]++;
  }
  const maxC = Math.max(...counts);
  let svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}">`;
  svg += '<rect width="100%" height="100%" fill="#ffffff"/>';
  svg += `<text x="${width / 2}" y="34" text-anchor="middle" font-family="Arial" font-size="24" font-weight="700">${escapeXml(title)}</text>`;
  svg += `<line x1="${margin.l}" y1="${height - margin.b}" x2="${width - margin.r}" y2="${height - margin.b}" stroke="#222"/>`;
  svg += `<line x1="${margin.l}" y1="${margin.t}" x2="${margin.l}" y2="${height - margin.b}" stroke="#222"/>`;
  counts.forEach((c, i) => {
    const x = margin.l + (i * innerW) / bins + 1;
    const bw = innerW / bins - 2;
    const bh = (c / maxC) * innerH;
    const y = margin.t + innerH - bh;
    svg += `<rect x="${x.toFixed(2)}" y="${y.toFixed(2)}" width="${bw.toFixed(2)}" height="${bh.toFixed(2)}" fill="${color}" opacity="0.85"/>`;
  });
  for (let i = 0; i <= 5; i++) {
    const xVal = min + ((max - min) * i) / 5;
    const x = margin.l + (innerW * i) / 5;
    const yVal = (maxC * i) / 5;
    const y = margin.t + innerH - (innerH * i) / 5;
    svg += `<line x1="${x}" y1="${height - margin.b}" x2="${x}" y2="${height - margin.b + 6}" stroke="#222"/>`;
    svg += `<text x="${x}" y="${height - margin.b + 25}" text-anchor="middle" font-family="Arial" font-size="12">${fmt(xVal, 2)}</text>`;
    svg += `<line x1="${margin.l - 6}" y1="${y}" x2="${margin.l}" y2="${y}" stroke="#222"/>`;
    svg += `<text x="${margin.l - 10}" y="${y + 4}" text-anchor="end" font-family="Arial" font-size="12">${Math.round(yVal)}</text>`;
  }
  svg += `<text x="${width / 2}" y="${height - 22}" text-anchor="middle" font-family="Arial" font-size="15">${escapeXml(xLabel)}</text>`;
  svg += `<text transform="translate(22 ${height / 2}) rotate(-90)" text-anchor="middle" font-family="Arial" font-size="15">Feature / row count</text>`;
  svg += '</svg>';
  fs.writeFileSync(path.join(outDir, file), svg);
}

function collectCoords(coords, out = []) {
  if (Array.isArray(coords) && coords.length >= 2 && typeof coords[0] === 'number' && typeof coords[1] === 'number') {
    out.push(coords);
  } else if (Array.isArray(coords)) {
    for (const c of coords) collectCoords(c, out);
  }
  return out;
}

function ringAreaM2(ring) {
  if (!ring || ring.length < 4) return 0;
  const lat0 = (ring.reduce((s, p) => s + p[1], 0) / ring.length) * Math.PI / 180;
  const R = 6371008.8;
  const pts = ring.map(p => [R * p[0] * Math.PI / 180 * Math.cos(lat0), R * p[1] * Math.PI / 180]);
  let sum = 0;
  for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) {
    sum += pts[j][0] * pts[i][1] - pts[i][0] * pts[j][1];
  }
  return Math.abs(sum) / 2;
}

function polygonAreaM2(geom) {
  if (!geom || geom.type !== 'Polygon' || !Array.isArray(geom.coordinates) || !geom.coordinates.length) return NaN;
  let area = ringAreaM2(geom.coordinates[0]);
  for (let i = 1; i < geom.coordinates.length; i++) area -= ringAreaM2(geom.coordinates[i]);
  return Math.max(0, area);
}

function table(rows) {
  return rows.map(r => `| ${r.join(' | ')} |`).join('\n');
}

function objTop(o, n = 12) {
  return Object.entries(o).sort((a, b) => b[1] - a[1]).slice(0, n);
}

function statRows(name, s) {
  return [name, s.n, fmt(s.min), fmt(s.q1), fmt(s.med), fmt(s.mean), fmt(s.q3), fmt(s.max), fmt(s.sd), `${fmt(s.iqrLow)} to ${fmt(s.iqrHigh)}`, s.outliers];
}

const csvRows = parseCSV(fs.readFileSync(csvPath, 'utf8'));
const header = csvRows[0];
const dataRows = csvRows.slice(1).filter(r => r.length === header.length);
const csvRecords = dataRows.map(r => Object.fromEntries(header.map((h, i) => [h, r[i]])));

for (const r of csvRecords) {
  r.NDVI_num = Number(r.NDVI);
  r.Temperature_num = Number(r.Temperature);
  try {
    const g = JSON.parse(r['.geo']);
    r.lon = Number(g.coordinates[0]);
    r.lat = Number(g.coordinates[1]);
    r.geoType = g.type;
  } catch {
    r.lon = NaN;
    r.lat = NaN;
    r.geoType = null;
  }
}

const fullDupCsv = csvRecords.length - new Set(dataRows.map(r => r.join('\u001f'))).size;
const coordDupCsv = csvRecords.length - new Set(csvRecords.map(r => `${r.lon},${r.lat}`)).size;
const csvTypes = {
  'system:index': 'integer-like string in CSV; sequential identifier',
  NDVI: 'numeric floating point',
  Temperature: 'numeric floating point',
  '.geo': 'stringified GeoJSON Point'
};
const csvMissing = Object.fromEntries(header.map(h => [h, csvRecords.filter(r => r[h] == null || String(r[h]).trim() === '').length]));
const ndviStats = stats(csvRecords.map(r => r.NDVI_num));
const tempStats = stats(csvRecords.map(r => r.Temperature_num));
const lonStats = stats(csvRecords.map(r => r.lon));
const latStats = stats(csvRecords.map(r => r.lat));

const geo = JSON.parse(fs.readFileSync(geoPath, 'utf8'));
const features = geo.features || [];
const geomCounts = {};
const propCounts = {};
const buildingCounts = {};
const ids = [];
let allCoords = [];
for (const f of features) {
  const geomType = f.geometry?.type || 'missing';
  geomCounts[geomType] = (geomCounts[geomType] || 0) + 1;
  ids.push(f.properties?.['@id'] || f.id || '');
  if (f.properties) {
    for (const k of Object.keys(f.properties)) propCounts[k] = (propCounts[k] || 0) + 1;
    const b = f.properties.building || 'missing';
    buildingCounts[b] = (buildingCounts[b] || 0) + 1;
  }
  allCoords = allCoords.concat(collectCoords(f.geometry?.coordinates));
}

const bbox = {
  minLon: Math.min(...allCoords.map(c => c[0])),
  minLat: Math.min(...allCoords.map(c => c[1])),
  maxLon: Math.max(...allCoords.map(c => c[0])),
  maxLat: Math.max(...allCoords.map(c => c[1]))
};
const lucknowBounds = { minLon: 80.50, minLat: 26.40, maxLon: 81.35, maxLat: 27.20 };

function featureBBox(f) {
  const cs = collectCoords(f.geometry?.coordinates);
  return {
    minLon: Math.min(...cs.map(c => c[0])),
    minLat: Math.min(...cs.map(c => c[1])),
    maxLon: Math.max(...cs.map(c => c[0])),
    maxLat: Math.max(...cs.map(c => c[1]))
  };
}

function outsideBounds(b, ref) {
  return b.maxLon < ref.minLon || b.minLon > ref.maxLon || b.maxLat < ref.minLat || b.minLat > ref.maxLat;
}

const outside = [];
const inside = [];
for (const f of features) {
  const b = featureBBox(f);
  const rec = { id: f.properties?.['@id'] || f.id || 'missing', building: f.properties?.building || 'missing', bbox: b, feature: f };
  if (outsideBounds(b, lucknowBounds)) outside.push(rec);
  else inside.push(rec);
}

const duplicateGeoIds = ids.length - new Set(ids).size;
const geoMissingGeometry = features.filter(f => !f.geometry).length;
const geoMissingBuilding = features.filter(f => !f.properties || !f.properties.building).length;
const areasInside = inside.map(o => polygonAreaM2(o.feature.geometry)).filter(Number.isFinite).filter(v => v > 0);
const areaStats = stats(areasInside);
const areaOutliers = areasInside.filter(v => v > areaStats.iqrHigh || v < areaStats.iqrLow).length;

histogramSVG(csvRecords.map(r => r.NDVI_num), 'NDVI Distribution', 'NDVI', '#2f8f46', 'ndvi_distribution.svg');
histogramSVG(csvRecords.map(r => r.Temperature_num), 'Temperature Distribution', 'Temperature', '#c8502f', 'temperature_distribution.svg');
histogramSVG(areasInside.map(v => Math.log10(v)), 'Building Footprint Distribution', 'log10(footprint area in square meters), Lucknow-bounds features only', '#4a78a8', 'building_footprint_distribution.svg');

const outsideRows = outside.slice(0, 25).map(o => [o.id, o.building, fmt(o.bbox.minLon, 6), fmt(o.bbox.minLat, 6), fmt(o.bbox.maxLon, 6), fmt(o.bbox.maxLat, 6)]);
const md = `# Dataset Report

Analysis date: 2026-06-24

This report analyzes the two datasets currently present in the project. No source data in \`data/\` was modified.

## Files Loaded

| Dataset | Format | Records / Features | Notes |
| --- | --- | ---: | --- |
| \`data/Lucknow_Heat_Dataset.csv\` | CSV | ${csvRecords.length} rows | Point samples with NDVI, temperature, and embedded GeoJSON point geometry. |
| \`data/export.geojson\` | GeoJSON | ${features.length} features | OpenStreetMap/Overpass building footprint export. |

## CSV Dataset: Lucknow_Heat_Dataset.csv

### Columns and Data Types

${table([['Column', 'Detected type / interpretation'], ...header.map(h => [h, csvTypes[h] || 'string'])])}

### Missing Values

${table([['Column', 'Missing values'], ...Object.entries(csvMissing).map(([k, v]) => [k, v])])}

### Duplicate Records

| Duplicate check | Count |
| --- | ---: |
| Full duplicate CSV rows | ${fullDupCsv} |
| Duplicate coordinate pairs | ${coordDupCsv} |

### Numeric Summary and Outlier Detection

Outliers are detected using the standard 1.5 x IQR rule for each variable independently.

${table([['Variable', 'Valid count', 'Min', 'Q1', 'Median', 'Mean', 'Q3', 'Max', 'Std dev', 'IQR outlier fence', 'Outlier count'], statRows('NDVI', ndviStats), statRows('Temperature', tempStats), statRows('Longitude', lonStats), statRows('Latitude', latStats)])}

Interpretation:

- NDVI values are complete and fall inside a plausible vegetation-index range.
- Temperature values are complete and range from ${fmt(tempStats.min)} to ${fmt(tempStats.max)}.
- Longitude and latitude are complete and concentrated around Lucknow.
- IQR-based outliers are statistical outliers, not automatically errors. Temperature extremes may represent true urban heat variation.

## GeoJSON Dataset: export.geojson

### Structure

| Item | Value |
| --- | --- |
| Top-level type | ${geo.type || 'unknown'} |
| Generator | ${geo.generator || 'unknown'} |
| Timestamp | ${geo.timestamp || 'unknown'} |
| Feature count | ${features.length} |
| Missing geometry count | ${geoMissingGeometry} |
| Missing building property count | ${geoMissingBuilding} |
| Duplicate OSM identifier count | ${duplicateGeoIds} |

### Geometry Types

${table([['Geometry type', 'Count'], ...Object.entries(geomCounts).sort((a, b) => b[1] - a[1])])}

### Most Frequent Properties

${table([['Property', 'Feature count'], ...objTop(propCounts, 20)])}

### Most Frequent Building Tags

${table([['building value', 'Feature count'], ...objTop(buildingCounts, 20)])}

### GeoJSON Bounding Box

This is the bounding box of all coordinates in the file before cleaning.

| Bound | Value |
| --- | ---: |
| Minimum longitude | ${fmt(bbox.minLon, 6)} |
| Minimum latitude | ${fmt(bbox.minLat, 6)} |
| Maximum longitude | ${fmt(bbox.maxLon, 6)} |
| Maximum latitude | ${fmt(bbox.maxLat, 6)} |

### Lucknow District Bounds Used for Audit

A broad operational bounding box was used to flag features that are definitely outside the Lucknow district/city region. This is a screening boundary, not a replacement for an official district polygon. Lucknow is the district headquarters and the district covers the surrounding Lucknow administrative area; a final production workflow should replace this rectangle with an official district polygon.

| Bound | Value |
| --- | ---: |
| Minimum longitude | ${lucknowBounds.minLon} |
| Minimum latitude | ${lucknowBounds.minLat} |
| Maximum longitude | ${lucknowBounds.maxLon} |
| Maximum latitude | ${lucknowBounds.maxLat} |

### Features Outside Lucknow Bounds

| Check | Count |
| --- | ---: |
| Features inside / intersecting operational Lucknow bounds | ${inside.length} |
| Features outside operational Lucknow bounds | ${outside.length} |

${outsideRows.length ? table([['OSM id', 'building', 'min lon', 'min lat', 'max lon', 'max lat'], ...outsideRows]) : 'No outside features detected.'}

Outlier explanation:

The outside features are not near Lucknow or Uttar Pradesh. The observed coordinate ranges include locations in Australia, such as longitudes around 147-149 and latitudes around -33 to -38. These records likely exist because the Overpass/OSM export was not constrained strictly to a Lucknow boundary, included unrelated OSM ways through an accidental query or relation recursion, or combined results from multiple map extents. They should be treated as spatial contamination until the export query is verified.

### Building Footprint Area Distribution

Building footprint area was approximated from polygon coordinates after excluding features outside the operational Lucknow bounds. Areas are approximate because this audit uses a lightweight local projection per polygon; a production pipeline should reproject to a suitable metric CRS before calculating final areas.

${table([['Metric', 'Value'], ['Valid Lucknow-bounds polygon areas', areaStats.n], ['Minimum area m2', fmt(areaStats.min, 2)], ['Q1 area m2', fmt(areaStats.q1, 2)], ['Median area m2', fmt(areaStats.med, 2)], ['Mean area m2', fmt(areaStats.mean, 2)], ['Q3 area m2', fmt(areaStats.q3, 2)], ['Maximum area m2', fmt(areaStats.max, 2)], ['Std dev area m2', fmt(areaStats.sd, 2)], ['IQR low fence m2', fmt(areaStats.iqrLow, 2)], ['IQR high fence m2', fmt(areaStats.iqrHigh, 2)], ['IQR area outlier count', areaOutliers]])}

Interpretation:

- Building footprints are expected to be right-skewed: many small residential buildings and fewer large institutional, commercial, campus, or industrial polygons.
- Very large footprints should be inspected manually because they may represent campuses, relation geometries, mapped roofs, or geometry artifacts.
- Sparse OSM tags mean building category analysis should use grouped classes rather than relying on detailed tags directly.

## Visualizations

| Visualization | File |
| --- | --- |
| NDVI distribution | \`visualizations/ndvi_distribution.svg\` |
| Temperature distribution | \`visualizations/temperature_distribution.svg\` |
| Building footprint distribution | \`visualizations/building_footprint_distribution.svg\` |

![NDVI distribution](visualizations/ndvi_distribution.svg)

![Temperature distribution](visualizations/temperature_distribution.svg)

![Building footprint distribution](visualizations/building_footprint_distribution.svg)

## Data Quality Findings

| Finding | Severity | Notes |
| --- | --- | --- |
| GeoJSON contains non-Lucknow geometries | High | ${outside.length} feature(s) are outside the broad Lucknow audit bounds, including coordinates in Australia. |
| No missing values in main CSV columns | Low | CSV is complete for NDVI, temperature, and geometry. |
| No duplicate CSV rows | Low | Full-row duplicate count is ${fullDupCsv}. |
| No duplicate CSV coordinate pairs | Low | Coordinate duplicate count is ${coordDupCsv}. |
| Sparse building attributes | Medium | Most OSM semantic fields occur in only a small subset of features. |
| Building footprint areas are skewed | Expected | Large-area outliers should be reviewed before feature engineering. |

## Recommendations Before Modeling

1. Obtain or generate an official Lucknow district boundary polygon.
2. Spatially clip \`export.geojson\` to that boundary.
3. Remove or quarantine the ${outside.length} currently detected non-Lucknow features in a derived working copy, not in the raw data.
4. Reproject building polygons to an appropriate metric CRS before final area/distance calculations.
5. Parse CSV point geometry into explicit longitude and latitude columns in a derived working table.
6. Use IQR and map-based inspection together; do not remove temperature or NDVI outliers automatically.
7. Build spatial validation splits to avoid inflated model accuracy from nearby point autocorrelation.
`;

fs.writeFileSync(path.join(root, 'DATASET_REPORT.md'), md);
console.log(JSON.stringify({
  csvRows: csvRecords.length,
  geoFeatures: features.length,
  outsideFeatures: outside.length,
  bbox,
  report: 'DATASET_REPORT.md',
  visuals: fs.readdirSync(outDir)
}, null, 2));
