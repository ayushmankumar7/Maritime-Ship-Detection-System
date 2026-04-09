# 🛰️ Maritime Ship Detection System

**Satellite-based ship detection using Sentinel-1 SAR imagery**

## Overview

This system processes Synthetic Aperture Radar (SAR) images from the Sentinel-1 satellite to detect ships at sea. It converts pixel-level detections into geographic coordinates and visualizes results on an interactive map.

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Place Sentinel-1 data in data/ directory
#    Supports: .tiff, .SAFE directories, or .zip archives

# 3. Run the pipeline
cd src
python main.py

# Or specify a file directly
python main.py --input ../data/my_image.tif
```

## Pipeline

```
Sentinel-1 TIFF → Preprocessing → Detection → Geo-Referencing → Map + CSV
```

| Stage | Module | Description |
|-------|--------|-------------|
| Ingest | `fetch_data.py` | Locates TIFF from file, .SAFE dir, or ZIP |
| Preprocess | `preprocess.py` | Normalizes SAR, reduces speckle noise |
| Detect | `detect_ships.py` | CFAR-inspired thresholding + contour analysis |
| Geo-reference | `utils.py` | Pixel coords → WGS84 lat/lon |
| Visualize | `visualize.py` | Interactive Folium map with clustered markers |
| Orchestrate | `main.py` | CLI entrypoint, runs full pipeline |

## Getting Sentinel-1 Data

1. Go to [Copernicus Browser](https://browser.dataspace.copernicus.eu/)
2. Draw an AOI over a busy shipping area (e.g., Strait of Malacca, English Channel)
3. Filter: **Sentinel-1 → GRD → IW mode → VV polarization**
4. Download and place in `data/`

## CLI Options

```bash
python main.py --input path/to/file.tif   # Specific file
python main.py --sigma 2.5                 # Lower threshold (more detections)
python main.py --sigma 4.0                 # Higher threshold (fewer false positives)
python main.py --output-map out/map.html   # Custom map path
python main.py --output-csv out/ships.csv  # Custom CSV path
```

## Output

- `output/ship_detections.html` — Interactive map (open in browser)
- `output/detections.csv` — Tabular results with coordinates

## Configuration

Edit `src/config.py` to tune detection parameters:

- `THRESHOLD_SIGMA` — Detection sensitivity (default: 3.0)
- `MIN_SHIP_AREA_PX` — Minimum ship size in pixels (default: 20)
- `MAX_SHIP_AREA_PX` — Maximum detection size (default: 50000)
- `BLUR_KERNEL_SIZE` — Speckle filter strength (default: 5)

## Project Structure

```
project/
├── data/                  # Place satellite imagery here
├── output/                # Generated maps and CSVs
├── src/
│   ├── config.py          # All tunable parameters
│   ├── fetch_data.py      # Data ingestion
│   ├── preprocess.py      # SAR preprocessing
│   ├── detect_ships.py    # Ship detection engine
│   ├── utils.py           # Geo-referencing + CSV export
│   ├── visualize.py       # Map generation
│   └── main.py            # CLI pipeline orchestrator
└── requirements.txt
```

## Requirements

- Python 3.10+
- ~1GB RAM per Sentinel-1 image
- Libraries: numpy, opencv-python, rasterio, folium, geopandas, click

## Known Limitations

- **Basic thresholding**: Works well on open ocean, may false-positive near coastlines
- **No real-time**: Processes downloaded images, not live feeds
- **Large files**: Sentinel-1 GRD images are ~1GB; crop your AOI if needed

## Roadmap

- **Phase 2**: Multi-image temporal tracking, ship trajectories
- **Phase 3**: AIS correlation, dark ship detection
- **Phase 4**: Deep learning models (YOLO/Faster R-CNN)
- **Phase 5**: Real-time pipelines, defense-grade analytics
