"""
Detection Engine
================
Detects ships in preprocessed SAR imagery using adaptive thresholding
and contour analysis.

Approach (CFAR-inspired):
  1. Compute global mean + std of the image
  2. Threshold: pixel > mean + sigma * std → candidate
  3. Morphological operations to clean up
  4. Contour detection
  5. Filter by area (too small = noise, too large = land)
  6. Return centroids as pixel coordinates

This is a simple but effective baseline. Phase 2+ will add
trained models (YOLO, Faster R-CNN) for better accuracy.
"""

import logging
from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np

from config import (
    MAX_SHIP_AREA_PX,
    MIN_SHIP_AREA_PX,
    MORPH_KERNEL_SIZE,
    THRESHOLD_SIGMA,
)

logger = logging.getLogger(__name__)


@dataclass
class Detection:
    """A single ship detection in pixel space."""
    x: int          # centroid column (pixel)
    y: int          # centroid row (pixel)
    area: float     # contour area in pixels
    bbox: Tuple[int, int, int, int]  # (x, y, w, h) bounding box
    peak_intensity: int = 0       # brightest pixel in the contour
    mean_intensity: float = 0.0   # mean brightness of the contour
    contrast_ratio: float = 0.0   # ship brightness / local background
    confidence: float = 0.0       # 0-1 confidence score

    @property
    def center(self) -> Tuple[int, int]:
        return (self.x, self.y)


def adaptive_threshold(image: np.ndarray, sigma: float) -> np.ndarray:
    """
    Create a binary mask of bright targets using CFAR-like thresholding.

    Pixels brighter than (mean + sigma * std) are flagged as candidates.
    This adapts automatically to the overall scene brightness.
    """
    mean_val = np.mean(image)
    std_val = np.std(image)
    threshold = mean_val + sigma * std_val

    # Clamp to valid uint8 range
    threshold = min(threshold, 254)

    binary = (image > threshold).astype(np.uint8) * 255

    bright_pct = np.count_nonzero(binary) / binary.size * 100
    logger.info(
        f"Threshold: {threshold:.1f} "
        f"(mean={mean_val:.1f}, std={std_val:.1f}, σ={sigma}) | "
        f"Bright pixels: {bright_pct:.2f}%"
    )
    return binary


def morphological_cleanup(binary: np.ndarray) -> np.ndarray:
    """
    Clean up the binary mask using morphological operations.

    - Close: fills small gaps within ship signatures
    - Open: removes tiny isolated noise pixels
    """
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (MORPH_KERNEL_SIZE, MORPH_KERNEL_SIZE),
    )
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)
    opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel, iterations=1)
    return opened


def extract_detections(
    binary: np.ndarray,
    source_image: np.ndarray,
    threshold_value: float,
) -> List[Detection]:
    """
    Find contours in the binary mask and convert to Detection objects.

    Computes per-detection metrics:
      - peak_intensity: brightest pixel in contour
      - mean_intensity: average brightness of contour
      - contrast_ratio: ship brightness vs local background
      - confidence: composite score (0-1)

    Filters by area to remove noise (too small) and land masses (too large).
    """
    contours, _ = cv2.findContours(
        binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    detections = []
    rejected_small = 0
    rejected_large = 0

    for contour in contours:
        area = cv2.contourArea(contour)

        if area < MIN_SHIP_AREA_PX:
            rejected_small += 1
            continue
        if area > MAX_SHIP_AREA_PX:
            rejected_large += 1
            continue

        # Compute centroid using image moments
        moments = cv2.moments(contour)
        if moments["m00"] == 0:
            continue

        cx = int(moments["m10"] / moments["m00"])
        cy = int(moments["m01"] / moments["m00"])
        bbox = cv2.boundingRect(contour)
        bx, by, bw, bh = bbox

        # ── Compute intensity metrics ────────────────────────
        # Create a mask for this contour only
        contour_mask = np.zeros(source_image.shape[:2], dtype=np.uint8)
        cv2.drawContours(contour_mask, [contour], -1, 255, -1)
        ship_pixels = source_image[contour_mask == 255]

        peak_intensity = int(np.max(ship_pixels)) if len(ship_pixels) > 0 else 0
        mean_intensity = float(np.mean(ship_pixels)) if len(ship_pixels) > 0 else 0.0

        # Local background: region around the ship (3x bbox), excluding ship
        pad = 3
        bg_y1 = max(0, by - bh * pad)
        bg_y2 = min(source_image.shape[0], by + bh * (pad + 1))
        bg_x1 = max(0, bx - bw * pad)
        bg_x2 = min(source_image.shape[1], bx + bw * (pad + 1))

        local_region = source_image[bg_y1:bg_y2, bg_x1:bg_x2]
        local_mask = contour_mask[bg_y1:bg_y2, bg_x1:bg_x2]
        bg_pixels = local_region[local_mask == 0]

        bg_mean = float(np.mean(bg_pixels)) if len(bg_pixels) > 0 else 1.0
        contrast_ratio = mean_intensity / max(bg_mean, 1.0)

        # ── Confidence score (0-1) ───────────────────────────
        # Composite of: how far above threshold, contrast, and area
        brightness_score = min(1.0, (mean_intensity - threshold_value) / 100.0)
        contrast_score = min(1.0, (contrast_ratio - 1.0) / 4.0)
        area_score = min(1.0, area / 500.0)  # 500px ≈ large ship at 10m res
        confidence = 0.4 * brightness_score + 0.4 * contrast_score + 0.2 * area_score
        confidence = max(0.0, min(1.0, confidence))

        detections.append(Detection(
            x=cx, y=cy, area=area, bbox=bbox,
            peak_intensity=peak_intensity,
            mean_intensity=mean_intensity,
            contrast_ratio=contrast_ratio,
            confidence=confidence,
        ))

    logger.info(
        f"Contours: {len(contours)} total | "
        f"Rejected: {rejected_small} small, {rejected_large} large | "
        f"Detections: {len(detections)}"
    )
    return detections


def detect_ships(
    image: np.ndarray,
    water_mask: np.ndarray = None,
) -> List[Detection]:
    """
    Full detection pipeline.

    Parameters
    ----------
    image : np.ndarray
        Preprocessed 8-bit grayscale SAR image.
    water_mask : np.ndarray, optional
        Binary mask where 255 = water, 0 = land.
        If provided, land pixels are zeroed before detection.

    Returns
    -------
    List[Detection]
        Detected ship locations with pixel coordinates and metadata.
    """
    logger.info("Starting ship detection")

    # Apply land mask if provided
    detection_image = image.copy()
    if water_mask is not None:
        land_pixels_before = np.count_nonzero(detection_image)
        detection_image[water_mask == 0] = 0
        land_pixels_after = np.count_nonzero(detection_image)
        masked_pct = (1 - land_pixels_after / max(land_pixels_before, 1)) * 100
        logger.info(f"Land mask applied: zeroed {masked_pct:.1f}% of bright pixels")

    binary = adaptive_threshold(detection_image, THRESHOLD_SIGMA)
    threshold_value = np.mean(detection_image) + THRESHOLD_SIGMA * np.std(detection_image)
    cleaned = morphological_cleanup(binary)
    detections = extract_detections(cleaned, image, threshold_value)

    # Sort by confidence descending
    detections.sort(key=lambda d: d.confidence, reverse=True)

    logger.info(f"Detection complete: {len(detections)} ships found")
    if detections:
        confs = [d.confidence for d in detections]
        logger.info(
            f"Confidence range: {min(confs):.2f} – {max(confs):.2f} "
            f"(median: {sorted(confs)[len(confs)//2]:.2f})"
        )
    return detections
