"""
Geo-Referencing Utilities
=========================
Converts pixel coordinates from SAR imagery to geographic
coordinates (latitude / longitude).

Two geo-referencing strategies:
  1. GCP Interpolation (preferred for Sentinel-1 .SAFE products):
     Uses scipy's griddata to interpolate lat/lon from the GCP grid.
     Much more accurate than affine for large swaths.

  2. Affine + CRS reprojection (fallback for standard GeoTIFFs):
     Uses the raster's affine transform + pyproj for CRS conversion.
"""

import csv
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from scipy.interpolate import LinearNDInterpolator
from rasterio.transform import Affine
from pyproj import Transformer, CRS as PyprojCRS

from detect_ships import Detection

logger = logging.getLogger(__name__)


@dataclass
class GeoDetection:
    """A ship detection with geographic coordinates."""
    latitude: float
    longitude: float
    pixel_x: int
    pixel_y: int
    area_px: float
    bbox: Tuple[int, int, int, int]
    peak_intensity: int = 0
    mean_intensity: float = 0.0
    contrast_ratio: float = 0.0
    confidence: float = 0.0


# ── GCP-based Interpolation ─────────────────────────────────────

class GCPInterpolator:
    """
    Interpolates lat/lon from a grid of Ground Control Points.

    Sentinel-1 annotation XMLs provide a dense grid of GCPs
    mapping (pixel, line) → (lat, lon). Using scipy's linear
    interpolation over this grid gives much better accuracy than
    a single affine transform, especially for large swaths where
    the Earth's curvature matters.
    """

    def __init__(self, gcps):
        """
        Build interpolators from GCP list.

        Parameters
        ----------
        gcps : list of GroundControlPoint
            GCPs with .col (pixel), .row (line), .x (lon), .y (lat)
        """
        # Extract GCP pixel coords and geo coords
        pixels = np.array([[g.col, g.row] for g in gcps])
        lats = np.array([g.y for g in gcps])
        lons = np.array([g.x for g in gcps])

        self.lat_interp = LinearNDInterpolator(pixels, lats)
        self.lon_interp = LinearNDInterpolator(pixels, lons)

        self._n_gcps = len(gcps)
        logger.info(
            f"GCP interpolator built from {self._n_gcps} points | "
            f"Lat range: [{lats.min():.4f}, {lats.max():.4f}] | "
            f"Lon range: [{lons.min():.4f}, {lons.max():.4f}]"
        )

    def pixel_to_geo(self, col: int, row: int) -> Tuple[float, float]:
        """
        Convert pixel (col, row) to (latitude, longitude).

        Returns
        -------
        (lat, lon) : Tuple[float, float]

        Raises
        ------
        ValueError
            If the pixel is outside the GCP convex hull.
        """
        point = np.array([[col, row]])
        lat = float(self.lat_interp(point))
        lon = float(self.lon_interp(point))

        if np.isnan(lat) or np.isnan(lon):
            raise ValueError(
                f"Pixel ({col}, {row}) is outside GCP coverage area"
            )

        return lat, lon


# ── Affine + CRS Transformer (fallback) ─────────────────────────

def _build_transformer(crs) -> Optional[Transformer]:
    """
    Build a pyproj Transformer from raster CRS → WGS84.
    Returns None if the CRS is already WGS84.
    """
    if crs is None:
        raise ValueError(
            "Raster has no CRS metadata. Cannot geo-reference."
        )

    epsg = None
    try:
        epsg = crs.to_epsg()
    except Exception:
        pass

    if epsg == 4326:
        return None

    src_crs = None
    errors = []

    if epsg is not None:
        try:
            src_crs = PyprojCRS.from_epsg(epsg)
        except Exception as e:
            errors.append(f"EPSG({epsg}): {e}")

    if src_crs is None:
        try:
            wkt = crs.to_wkt()
            if wkt:
                src_crs = PyprojCRS.from_wkt(wkt)
        except Exception as e:
            errors.append(f"WKT: {e}")

    if src_crs is None:
        try:
            proj4 = crs.to_proj4()
            if proj4:
                src_crs = PyprojCRS.from_proj4(proj4)
        except Exception as e:
            errors.append(f"Proj4: {e}")

    if src_crs is None:
        try:
            src_crs = PyprojCRS.from_user_input(crs)
        except Exception as e:
            errors.append(f"Direct: {e}")

    if src_crs is None:
        raise ValueError(
            f"Could not parse raster CRS.\n"
            f"  Attempts: {'; '.join(errors)}\n"
            f"  Raw CRS: {crs}"
        )

    try:
        if src_crs.to_epsg() == 4326:
            return None
    except Exception:
        pass

    logger.info(f"CRS resolved: {src_crs.name} (EPSG:{src_crs.to_epsg()})")
    return Transformer.from_crs(src_crs, PyprojCRS.from_epsg(4326), always_xy=True)


def _affine_pixel_to_geo(
    col: int,
    row: int,
    transform: Affine,
    transformer: Optional[Transformer],
) -> Tuple[float, float]:
    """Convert pixel to lat/lon via affine transform + optional CRS reprojection."""
    easting, northing = transform * (col, row)
    if transformer is None:
        return northing, easting
    lon, lat = transformer.transform(easting, northing)
    return lat, lon


# ── Main Conversion ──────────────────────────────────────────────

def convert_detections(
    detections: List[Detection],
    meta: dict,
) -> List[GeoDetection]:
    """
    Convert all pixel-space detections to geographic coordinates.

    Uses GCP interpolation if GCPs are available (Sentinel-1 .SAFE),
    otherwise falls back to affine transform + CRS reprojection.

    Parameters
    ----------
    detections : List[Detection]
        Ship detections with pixel coordinates.
    meta : dict
        Raster metadata containing 'transform', 'crs', and optionally 'gcps'.

    Returns
    -------
    List[GeoDetection]
        Detections enriched with lat/lon coordinates.
    """
    gcps = meta.get("gcps")
    use_gcp = gcps is not None and len(gcps) >= 4

    # ── Setup geo-referencing method ─────────────────────────────
    gcp_interpolator = None
    affine_transformer = None

    if use_gcp:
        try:
            gcp_interpolator = GCPInterpolator(gcps)
            logger.info("Using GCP interpolation for geo-referencing (high accuracy)")
        except Exception as e:
            logger.warning(f"GCP interpolator failed: {e}. Falling back to affine.")
            use_gcp = False

    if not use_gcp:
        try:
            affine_transformer = _build_transformer(meta["crs"])
            logger.info("Using affine transform for geo-referencing")
        except ValueError as e:
            logger.error(f"CRS resolution failed: {e}")
            logger.error("Returning 0 geo-referenced detections.")
            return []

    # ── Convert each detection ───────────────────────────────────
    geo_detections = []
    failed = 0

    for det in detections:
        try:
            if use_gcp and gcp_interpolator:
                lat, lon = gcp_interpolator.pixel_to_geo(det.x, det.y)
            else:
                lat, lon = _affine_pixel_to_geo(
                    det.x, det.y, meta["transform"], affine_transformer
                )

            geo_detections.append(
                GeoDetection(
                    latitude=lat,
                    longitude=lon,
                    pixel_x=det.x,
                    pixel_y=det.y,
                    area_px=det.area,
                    bbox=det.bbox,
                    peak_intensity=det.peak_intensity,
                    mean_intensity=det.mean_intensity,
                    contrast_ratio=det.contrast_ratio,
                    confidence=det.confidence,
                )
            )
        except Exception as e:
            failed += 1
            if failed <= 5:
                logger.warning(
                    f"Failed to geo-reference pixel ({det.x}, {det.y}): {e}"
                )

    if failed > 5:
        logger.warning(f"... and {failed - 5} more geo-referencing failures")

    logger.info(
        f"Geo-referenced {len(geo_detections)}/{len(detections)} detections"
    )
    return geo_detections


def export_csv(geo_detections: List[GeoDetection], output_path: Path) -> None:
    """Export detections to a CSV file."""
    with open(output_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "id", "latitude", "longitude",
            "pixel_x", "pixel_y", "area_px",
            "peak_intensity", "mean_intensity",
            "contrast_ratio", "confidence",
        ])
        for i, det in enumerate(geo_detections, 1):
            writer.writerow([
                i, f"{det.latitude:.6f}", f"{det.longitude:.6f}",
                det.pixel_x, det.pixel_y, f"{det.area_px:.1f}",
                det.peak_intensity, f"{det.mean_intensity:.1f}",
                f"{det.contrast_ratio:.2f}", f"{det.confidence:.3f}",
            ])
    logger.info(f"CSV exported: {output_path}")