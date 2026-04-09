"""
Preprocessing Engine
====================
Reads and prepares Sentinel-1 SAR imagery for ship detection.

Pipeline:
  1. Read raster data with rasterio
  2. Recover georeferencing from .SAFE annotation XML if TIFF has no CRS
  3. Clip extreme values (percentile-based)
  4. Normalize to 8-bit grayscale [0, 255]
  5. Apply Gaussian blur for speckle noise reduction

Sentinel-1 .SAFE products store georeferencing in annotation XML files
as a grid of Ground Control Points (GCPs), NOT embedded in the TIFF.
This module handles that by building an affine transform from the GCPs.
"""

import logging
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_gcps, Affine
from rasterio.control import GroundControlPoint

from config import (
    BLUR_KERNEL_SIZE,
    CLIP_HIGH_PERCENTILE,
    CLIP_LOW_PERCENTILE,
)

logger = logging.getLogger(__name__)


# ── Sentinel-1 Annotation XML Parsing ───────────────────────────

def _find_annotation_xml(tiff_path: Path) -> Optional[Path]:
    """
    Locate the annotation XML that corresponds to this TIFF.

    .SAFE structure:
      S1A_...SAFE/
      ├── annotation/
      │   └── s1a-iw-grd-vv-...-001.xml   ← we need this
      └── measurement/
          └── s1a-iw-grd-vv-...-001.tiff   ← this is tiff_path

    The annotation XML has the same stem as the measurement TIFF.
    """
    safe_dir = None
    for parent in tiff_path.parents:
        if parent.suffix.upper() == ".SAFE":
            safe_dir = parent
            break

    if safe_dir is None:
        logger.debug("TIFF is not inside a .SAFE directory")
        return None

    annotation_dir = safe_dir / "annotation"
    if not annotation_dir.exists():
        logger.debug(f"No annotation directory found in {safe_dir.name}")
        return None

    tiff_stem = tiff_path.stem.lower()

    # Try exact stem match first
    for xml_file in annotation_dir.iterdir():
        if xml_file.suffix.lower() == ".xml" and xml_file.stem.lower() == tiff_stem:
            return xml_file

    # Fallback: match by polarization and swath
    # e.g., TIFF: s1a-iw-grd-vv-...-001.tiff → look for XML with same pol tag
    for xml_file in sorted(annotation_dir.glob("*.xml")):
        if _stems_match(tiff_stem, xml_file.stem.lower()):
            return xml_file

    logger.debug(f"No matching annotation XML for {tiff_path.name}")
    return None


def _stems_match(tiff_stem: str, xml_stem: str) -> bool:
    """Check if a TIFF stem and XML stem refer to the same measurement."""
    # They usually have identical stems. But some products may have
    # slight differences, so we compare key parts.
    tiff_parts = tiff_stem.split("-")
    xml_parts = xml_stem.split("-")
    if len(tiff_parts) >= 5 and len(xml_parts) >= 5:
        # Compare: platform-mode-type-pol-datetime prefix
        return tiff_parts[:5] == xml_parts[:5]
    return tiff_stem == xml_stem


def _parse_gcps_from_xml(xml_path: Path) -> List[GroundControlPoint]:
    """
    Parse Ground Control Points from a Sentinel-1 annotation XML.

    The XML contains a <geolocationGrid> with <geolocationGridPoint> entries,
    each mapping (pixel, line) → (latitude, longitude, height).
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()

    gcps = []

    # Find geolocation grid points
    grid = root.find(".//geolocationGrid/geolocationGridPointList")
    if grid is None:
        logger.warning(f"No geolocationGrid found in {xml_path.name}")
        return gcps

    for point in grid.findall("geolocationGridPoint"):
        try:
            pixel = float(point.findtext("pixel", "0"))
            line = float(point.findtext("line", "0"))
            lat = float(point.findtext("latitude", "0"))
            lon = float(point.findtext("longitude", "0"))
            height = float(point.findtext("height", "0"))

            gcps.append(GroundControlPoint(
                row=line,
                col=pixel,
                x=lon,     # GCP x = longitude
                y=lat,     # GCP y = latitude
                z=height,
            ))
        except (ValueError, TypeError) as e:
            logger.debug(f"Skipping malformed GCP: {e}")
            continue

    logger.info(f"Parsed {len(gcps)} GCPs from {xml_path.name}")
    return gcps


def _build_meta_from_gcps(
    gcps: List[GroundControlPoint],
    width: int,
    height: int,
) -> dict:
    """
    Build rasterio-compatible metadata from GCPs.

    Stores both:
      - An affine transform (for approximate use / fallback)
      - The raw GCP list (for accurate interpolation in utils.py)

    The CRS is WGS84 (EPSG:4326) since Sentinel-1 GCPs are in lat/lon.
    """
    transform = from_gcps(gcps)
    crs = CRS.from_epsg(4326)

    # Compute approximate bounds from GCPs directly (more reliable than affine corners)
    gcp_lons = [g.x for g in gcps]
    gcp_lats = [g.y for g in gcps]

    meta = {
        "crs": crs,
        "transform": transform,
        "width": width,
        "height": height,
        "bounds": rasterio.coords.BoundingBox(
            left=min(gcp_lons), bottom=min(gcp_lats),
            right=max(gcp_lons), top=max(gcp_lats),
        ),
        "gcps": gcps,  # Raw GCPs for interpolation-based geo-referencing
        "gcp_count": len(gcps),
    }
    logger.info(
        f"GCP-derived transform: CRS=EPSG:4326 | "
        f"Bounds: [{min(gcp_lats):.4f}, {min(gcp_lons):.4f}] → "
        f"[{max(gcp_lats):.4f}, {max(gcp_lons):.4f}]"
    )
    return meta


# ── Core Preprocessing ───────────────────────────────────────────

def read_raster(tiff_path: Path) -> Tuple[np.ndarray, dict]:
    """
    Read a GeoTIFF raster file.

    If the TIFF lacks CRS/transform metadata (common for Sentinel-1 .SAFE
    products), falls back to parsing the annotation XML for GCPs.

    Returns
    -------
    raw : np.ndarray
        Raw raster data (first band), float64.
    meta : dict
        Metadata including CRS and transform.
    """
    with rasterio.open(tiff_path) as src:
        raw = src.read(1).astype(np.float64)
        has_crs = src.crs is not None
        has_transform = (
            src.transform is not None
            and src.transform != Affine.identity()
        )

        if has_crs and has_transform:
            meta = {
                "crs": src.crs,
                "transform": src.transform,
                "width": src.width,
                "height": src.height,
                "bounds": src.bounds,
            }
            logger.info(
                f"Raster loaded: {meta['width']}x{meta['height']} | "
                f"CRS: {meta['crs']} | "
                f"Range: [{raw.min():.1f}, {raw.max():.1f}]"
            )
            return raw, meta

        # ── Fallback: extract GCPs from annotation XML ──────────
        logger.warning(
            "TIFF has no embedded CRS/transform — "
            "attempting to read from .SAFE annotation XML"
        )
        width, height = src.width, src.height

    xml_path = _find_annotation_xml(tiff_path)
    if xml_path is None:
        raise ValueError(
            f"TIFF has no CRS metadata and no annotation XML was found.\n"
            f"Ensure the TIFF is inside its original .SAFE directory structure:\n"
            f"  S1A_...SAFE/\n"
            f"  ├── annotation/*.xml\n"
            f"  └── measurement/*.tiff\n"
            f"Or use a GeoTIFF with embedded CRS."
        )

    gcps = _parse_gcps_from_xml(xml_path)
    if not gcps:
        raise ValueError(
            f"Annotation XML found ({xml_path.name}) but contains no GCPs."
        )

    meta = _build_meta_from_gcps(gcps, width, height)
    logger.info(
        f"Raster loaded: {width}x{height} | "
        f"CRS: {meta['crs']} (from {len(gcps)} GCPs) | "
        f"Range: [{raw.min():.1f}, {raw.max():.1f}]"
    )
    return raw, meta


def normalize_to_uint8(raw: np.ndarray) -> np.ndarray:
    """
    Normalize raw SAR values to 8-bit [0, 255].

    Uses percentile clipping to handle the extreme dynamic range
    typical of SAR imagery, then rescales linearly.
    """
    low = np.percentile(raw, CLIP_LOW_PERCENTILE)
    high = np.percentile(raw, CLIP_HIGH_PERCENTILE)

    if high - low < 1e-6:
        logger.warning("Very low dynamic range — returning zeros")
        return np.zeros_like(raw, dtype=np.uint8)

    clipped = np.clip(raw, low, high)
    normalized = ((clipped - low) / (high - low) * 255).astype(np.uint8)

    logger.info(
        f"Normalized: clipped [{low:.1f}, {high:.1f}] → [0, 255]"
    )
    return normalized


def reduce_speckle(image: np.ndarray) -> np.ndarray:
    """
    Reduce SAR speckle noise using Gaussian blur.

    A simple but effective first pass. More advanced approaches
    (Lee filter, Frost filter) can be added in Phase 2.
    """
    blurred = cv2.GaussianBlur(
        image,
        (BLUR_KERNEL_SIZE, BLUR_KERNEL_SIZE),
        0,
    )
    logger.info(f"Speckle reduction applied (kernel={BLUR_KERNEL_SIZE})")
    return blurred


def preprocess(tiff_path: Path) -> Tuple[np.ndarray, dict]:
    """
    Full preprocessing pipeline.

    Parameters
    ----------
    tiff_path : Path
        Path to the GeoTIFF SAR image.

    Returns
    -------
    image : np.ndarray
        Preprocessed 8-bit grayscale image ready for detection.
    meta : dict
        Raster metadata (CRS, transform, bounds, etc.).
    """
    logger.info(f"Preprocessing: {tiff_path.name}")

    raw, meta = read_raster(tiff_path)
    normalized = normalize_to_uint8(raw)
    cleaned = reduce_speckle(normalized)

    logger.info("Preprocessing complete")
    return cleaned, meta