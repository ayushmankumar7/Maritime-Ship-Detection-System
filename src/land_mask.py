"""
Land Masking Engine
===================
Creates a binary water mask to exclude land pixels from ship detection.

Strategy (works without external shapefiles):
  SAR images over coastal areas have a BIMODAL intensity distribution:
    - Ocean/water: dark, low-intensity pixels (low radar backscatter)
    - Land: brighter, more textured pixels (vegetation, buildings, terrain)

  We exploit this by:
    1. Using Otsu's threshold to find the natural split between water and land
    2. Applying morphological operations to clean the mask
    3. Removing small "land" islands (ships/platforms) from the mask
    4. Optionally refining edges with a buffer zone to avoid coastline noise

This approach is scene-adaptive and doesn't require external datasets.
"""

import logging
from typing import Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def create_water_mask(
    image: np.ndarray,
    land_buffer_px: int = 30,
) -> np.ndarray:
    """
    Generate a binary water mask from a preprocessed SAR image.

    Uses Otsu's method to find the optimal threshold between the
    dark ocean and brighter land bimodal peaks, then cleans up
    with morphological operations.

    Parameters
    ----------
    image : np.ndarray
        Preprocessed 8-bit grayscale SAR image.
    land_buffer_px : int
        Erosion buffer in pixels around land boundaries.
        Removes coastline false positives where land meets water.
        At ~10m Sentinel-1 GRD resolution, 30px ≈ 300m buffer.

    Returns
    -------
    water_mask : np.ndarray
        Binary mask where 255 = water, 0 = land.
    """
    # ── Step 1: Otsu's threshold ─────────────────────────────────
    # Otsu finds the threshold that minimizes intra-class variance
    # — ideal for the bimodal SAR histogram (water peak + land peak)
    otsu_thresh, binary = cv2.threshold(
        image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    logger.info(f"Otsu threshold for land/water split: {otsu_thresh:.1f}")

    # binary: 255 = bright (land), 0 = dark (water)
    # Invert so water = 255
    water_mask = cv2.bitwise_not(binary)

    # ── Step 2: Morphological cleanup ────────────────────────────
    # Close small holes in land (rivers, harbors appearing as water)
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    land_mask = cv2.bitwise_not(water_mask)
    land_mask = cv2.morphologyEx(land_mask, cv2.MORPH_CLOSE, kernel_close, iterations=2)

    # Remove small isolated "land" blobs that are actually ships/platforms
    # Only keep land masses larger than a threshold
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        land_mask, connectivity=8
    )

    # Keep only large land masses (> 0.1% of image area)
    min_land_area = image.size * 0.001
    cleaned_land = np.zeros_like(land_mask)
    for i in range(1, num_labels):  # skip background (0)
        if stats[i, cv2.CC_STAT_AREA] >= min_land_area:
            cleaned_land[labels == i] = 255

    # ── Step 3: Buffer zone around coastlines ────────────────────
    # Erode the water mask (expand land) to create a safety buffer.
    # Coastlines are noisy in SAR and produce many false detections.
    if land_buffer_px > 0:
        kernel_buffer = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (land_buffer_px * 2 + 1, land_buffer_px * 2 + 1),
        )
        cleaned_land = cv2.dilate(cleaned_land, kernel_buffer, iterations=1)

    water_mask = cv2.bitwise_not(cleaned_land)

    # ── Stats ────────────────────────────────────────────────────
    water_pct = np.count_nonzero(water_mask) / water_mask.size * 100
    land_pct = 100 - water_pct
    logger.info(
        f"Land mask: {land_pct:.1f}% land, {water_pct:.1f}% water "
        f"(buffer={land_buffer_px}px)"
    )

    return water_mask


def apply_water_mask(image: np.ndarray, water_mask: np.ndarray) -> np.ndarray:
    """
    Zero out all land pixels, keeping only water areas.

    Parameters
    ----------
    image : np.ndarray
        Preprocessed SAR image.
    water_mask : np.ndarray
        Binary mask (255 = water, 0 = land).

    Returns
    -------
    masked : np.ndarray
        Image with land pixels set to 0.
    """
    masked = cv2.bitwise_and(image, water_mask)
    return masked
