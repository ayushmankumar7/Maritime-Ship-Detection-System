"""
Maritime Ship Detection System — Main Pipeline
================================================
Orchestrates the full detection workflow:

  1. Fetch / locate satellite data
  2. Preprocess SAR image
  3. Generate land/water mask
  4. Detect ships (water-only)
  5. Convert to geographic coordinates
  6. Export results (CSV + interactive map)

Usage:
  python main.py                          # Auto-scan data/ directory
  python main.py --input path/to/file.tif # Specific file
  python main.py --input path/to/data.zip # Zipped .SAFE archive
  python main.py --no-land-mask           # Skip land masking
  python main.py --sigma 3.0              # Adjust sensitivity
"""

import logging
import sys
import time
from pathlib import Path

import click

from config import CSV_OUTPUT_FILE, LOG_DATE_FORMAT, LOG_FORMAT, MAP_OUTPUT_FILE
from detect_ships import detect_ships
from fetch_data import fetch_data
from land_mask import create_water_mask
from preprocess import preprocess
from utils import convert_detections, export_csv
from visualize import build_map

# ── Setup logging ────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format=LOG_FORMAT,
    datefmt=LOG_DATE_FORMAT,
)
logger = logging.getLogger(__name__)


BANNER = r"""
╔══════════════════════════════════════════════════════════╗
║     🛰️  Maritime Ship Detection System  🚢              ║
║     Sentinel-1 SAR · Phase 1 MVP                        ║
╚══════════════════════════════════════════════════════════╝
"""


@click.command()
@click.option(
    "--input", "input_path",
    default=None,
    help="Path to .tiff, .SAFE directory, or .zip archive. "
         "If omitted, scans the data/ directory.",
)
@click.option(
    "--output-map",
    default=None,
    help=f"Output path for HTML map (default: {MAP_OUTPUT_FILE})",
)
@click.option(
    "--output-csv",
    default=None,
    help=f"Output path for CSV detections (default: {CSV_OUTPUT_FILE})",
)
@click.option(
    "--sigma",
    default=None,
    type=float,
    help="Detection threshold sigma (higher = fewer false positives)",
)
@click.option(
    "--no-land-mask",
    is_flag=True,
    default=False,
    help="Disable land masking (not recommended for coastal scenes)",
)
@click.option(
    "--land-buffer",
    default=30,
    type=int,
    help="Coastline buffer in pixels (default: 30, ~300m at 10m GRD)",
)
def main(input_path, output_map, output_csv, sigma, no_land_mask, land_buffer):
    """Run the ship detection pipeline."""
    print(BANNER)
    t_start = time.time()

    # Override config if CLI args provided
    map_path = Path(output_map) if output_map else MAP_OUTPUT_FILE
    csv_path = Path(output_csv) if output_csv else CSV_OUTPUT_FILE

    if sigma is not None:
        import config
        config.THRESHOLD_SIGMA = sigma
        logger.info(f"Threshold sigma overridden: {sigma}")

    try:
        # ── Step 1: Locate data ──────────────────────────────────
        logger.info("Step 1/6 — Locating satellite data")
        tiff_path = fetch_data(input_path)
        logger.info(f"  → {tiff_path}")

        # ── Step 2: Preprocess ───────────────────────────────────
        logger.info("Step 2/6 — Preprocessing SAR image")
        image, meta = preprocess(tiff_path)
        logger.info(f"  → Image shape: {image.shape}")

        # ── Step 3: Land masking ─────────────────────────────────
        water_mask = None
        if not no_land_mask:
            logger.info("Step 3/6 — Generating land/water mask")
            water_mask = create_water_mask(image, land_buffer_px=land_buffer)
        else:
            logger.info("Step 3/6 — Land masking DISABLED")

        # ── Step 4: Detect ships ─────────────────────────────────
        logger.info("Step 4/6 — Detecting ships")
        detections = detect_ships(image, water_mask=water_mask)
        logger.info(f"  → {len(detections)} candidate(s)")

        if not detections:
            logger.warning(
                "No ships detected. Try lowering --sigma or using "
                "a different image with visible maritime traffic."
            )

        # ── Step 5: Geo-reference ────────────────────────────────
        logger.info("Step 5/6 — Converting to geographic coordinates")
        geo_detections = convert_detections(detections, meta)

        # Log top detections by confidence
        for i, gd in enumerate(geo_detections[:20], 1):
            logger.info(
                f"  Ship #{i}: "
                f"({gd.latitude:.6f}, {gd.longitude:.6f}) "
                f"[conf={gd.confidence:.0%}, "
                f"contrast={gd.contrast_ratio:.1f}×, "
                f"area={gd.area_px:.0f}px²]"
            )
        if len(geo_detections) > 20:
            logger.info(f"  ... and {len(geo_detections) - 20} more")

        # ── Step 6: Export results ───────────────────────────────
        logger.info("Step 6/6 — Generating outputs")

        if geo_detections:
            export_csv(geo_detections, csv_path)
            build_map(geo_detections, map_path)
        else:
            logger.info("  Skipping export (no detections)")

        # ── Summary ──────────────────────────────────────────────
        elapsed = time.time() - t_start
        n_high = sum(1 for d in geo_detections if d.confidence >= 0.7)
        n_med = sum(1 for d in geo_detections if 0.4 <= d.confidence < 0.7)
        n_low = sum(1 for d in geo_detections if d.confidence < 0.4)

        print(f"\n{'─' * 55}")
        print(f"  ✅ Pipeline complete in {elapsed:.1f}s")
        print(f"  🚢 Ships detected: {len(geo_detections)}")
        print(f"     🟢 High confidence: {n_high}")
        print(f"     🟠 Medium confidence: {n_med}")
        print(f"     🔴 Low confidence: {n_low}")
        if not no_land_mask:
            print(f"  🗺️  Land masking: ON (buffer={land_buffer}px)")
        if geo_detections:
            print(f"  📊 CSV: {csv_path}")
            print(f"  🗺️  Map: {map_path}")
        print(f"{'─' * 55}\n")

    except FileNotFoundError as e:
        logger.error(f"Data error: {e}")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Pipeline failed: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
