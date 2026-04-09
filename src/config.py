"""
Configuration constants for the Maritime Ship Detection System.
"""

from pathlib import Path

# ── Directory Paths ──────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "output"

# Ensure output directory exists
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Preprocessing ────────────────────────────────────────────────
# Percentile clipping for SAR normalization (removes extreme outliers)
CLIP_LOW_PERCENTILE = 2
CLIP_HIGH_PERCENTILE = 98

# Gaussian blur kernel size for speckle noise reduction (must be odd)
BLUR_KERNEL_SIZE = 5

# ── Detection ────────────────────────────────────────────────────
# CFAR-like threshold: pixels brighter than (mean + THRESHOLD_SIGMA * std)
# are considered ship candidates. Higher = fewer false positives.
THRESHOLD_SIGMA = 3.5

# Morphological kernel size for cleaning detections
MORPH_KERNEL_SIZE = 3

# Minimum contour area in pixels to qualify as a ship
# Sentinel-1 GRD at ~10m resolution: a ~50m ship ≈ 25+ pixels
# Set higher to filter noise speckles
MIN_SHIP_AREA_PX = 50

# Maximum contour area in pixels (filters out land masses / large artifacts)
MAX_SHIP_AREA_PX = 50000

# ── Visualization ────────────────────────────────────────────────
MAP_ZOOM_START = 8
SHIP_MARKER_COLOR = "red"
SHIP_MARKER_ICON = "ship"
MAP_OUTPUT_FILE = OUTPUT_DIR / "ship_detections.html"
CSV_OUTPUT_FILE = OUTPUT_DIR / "detections.csv"

# ── Logging ──────────────────────────────────────────────────────
LOG_FORMAT = "%(asctime)s │ %(levelname)-7s │ %(message)s"
LOG_DATE_FORMAT = "%H:%M:%S"
