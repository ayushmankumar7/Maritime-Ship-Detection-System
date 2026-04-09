"""
Data Ingestion Layer
====================
Handles locating and extracting Sentinel-1 SAR imagery.

Supports:
  - Direct .tiff / .tif file paths
  - Extracted .SAFE directory structures
  - Zipped .SAFE archives (.zip)

Sentinel-1 .SAFE structure (typical):
  S1A_IW_GRDH_...SAFE/
  └── measurement/
      └── *.tiff
"""

import logging
import zipfile
from pathlib import Path
from typing import Optional

from config import DATA_DIR

logger = logging.getLogger(__name__)

TIFF_EXTENSIONS = {".tiff", ".tif"}


def find_tiff_in_safe(safe_dir: Path) -> Optional[Path]:
    """
    Search a .SAFE directory for the best measurement TIFF.

    Prefers VV polarization over VH for ship detection:
    VV (co-polarized) produces much stronger returns from ships,
    while VH (cross-polarized) is noisier and less suited.
    """
    measurement_dir = safe_dir / "measurement"
    search_dirs = []
    if measurement_dir.exists():
        search_dirs.append(measurement_dir)
    search_dirs.append(safe_dir)

    all_tiffs = []
    for search_dir in search_dirs:
        pattern = search_dir.rglob("*") if search_dir == safe_dir else search_dir.iterdir()
        for f in pattern:
            if f.suffix.lower() in TIFF_EXTENSIONS:
                all_tiffs.append(f)
        if all_tiffs:
            break

    if not all_tiffs:
        return None

    # Prefer VV polarization for ship detection
    vv_files = [f for f in all_tiffs if "-vv-" in f.name.lower()]
    vh_files = [f for f in all_tiffs if "-vh-" in f.name.lower()]

    if vv_files:
        chosen = sorted(vv_files)[0]
        logger.info(f"Selected VV polarization (best for ship detection): {chosen.name}")
        return chosen

    if vh_files:
        logger.warning(
            "Only VH polarization available. VV is preferred for ship detection — "
            "VH is cross-polarized and produces weaker ship returns with more noise."
        )
        return sorted(vh_files)[0]

    # No polarization tag — just return first TIFF
    return sorted(all_tiffs)[0]


def extract_safe_archive(zip_path: Path, extract_to: Optional[Path] = None) -> Path:
    """
    Extract a zipped .SAFE archive and return the .SAFE directory path.
    """
    extract_to = extract_to or zip_path.parent
    logger.info(f"Extracting archive: {zip_path.name}")

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_to)

    # Find the extracted .SAFE directory
    for item in extract_to.iterdir():
        if item.is_dir() and item.suffix.upper() == ".SAFE":
            logger.info(f"Found .SAFE directory: {item.name}")
            return item

    raise FileNotFoundError(
        f"No .SAFE directory found after extracting {zip_path.name}"
    )


def fetch_data(input_path: Optional[str] = None) -> Path:
    """
    Locate a Sentinel-1 TIFF file from the given input.

    Parameters
    ----------
    input_path : str or None
        Path to a .tiff file, .SAFE directory, or .zip archive.
        If None, scans the data/ directory automatically.

    Returns
    -------
    Path
        Absolute path to the located TIFF file.

    Raises
    ------
    FileNotFoundError
        If no valid TIFF can be located.
    """

    # ── If a specific path was given ─────────────────────────────
    if input_path:
        p = Path(input_path).resolve()

        if not p.exists():
            raise FileNotFoundError(f"Input path does not exist: {p}")

        # Direct TIFF file
        if p.is_file() and p.suffix.lower() in TIFF_EXTENSIONS:
            logger.info(f"Using TIFF file: {p.name}")
            return p

        # ZIP archive
        if p.is_file() and p.suffix.lower() == ".zip":
            safe_dir = extract_safe_archive(p)
            tiff = find_tiff_in_safe(safe_dir)
            if tiff:
                logger.info(f"Found TIFF in archive: {tiff.name}")
                return tiff
            raise FileNotFoundError(f"No TIFF found in archive: {p.name}")

        # .SAFE directory
        if p.is_dir():
            tiff = find_tiff_in_safe(p)
            if tiff:
                logger.info(f"Found TIFF in directory: {tiff.name}")
                return tiff
            raise FileNotFoundError(f"No TIFF found in directory: {p.name}")

        raise ValueError(f"Unsupported input format: {p.suffix}")

    # ── Auto-scan data/ directory ────────────────────────────────
    logger.info(f"Scanning data directory: {DATA_DIR}")

    if not DATA_DIR.exists():
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        raise FileNotFoundError(
            f"Data directory is empty. Place Sentinel-1 files in: {DATA_DIR}"
        )

    # Priority 1: direct TIFF files
    for f in sorted(DATA_DIR.rglob("*")):
        if f.suffix.lower() in TIFF_EXTENSIONS:
            logger.info(f"Auto-detected TIFF: {f.name}")
            return f

    # Priority 2: ZIP archives
    for f in sorted(DATA_DIR.glob("*.zip")):
        try:
            safe_dir = extract_safe_archive(f)
            tiff = find_tiff_in_safe(safe_dir)
            if tiff:
                logger.info(f"Auto-detected TIFF from ZIP: {tiff.name}")
                return tiff
        except Exception as e:
            logger.warning(f"Failed to process {f.name}: {e}")

    # Priority 3: .SAFE directories
    for d in sorted(DATA_DIR.iterdir()):
        if d.is_dir() and d.suffix.upper() == ".SAFE":
            tiff = find_tiff_in_safe(d)
            if tiff:
                logger.info(f"Auto-detected TIFF from .SAFE: {tiff.name}")
                return tiff

    raise FileNotFoundError(
        f"No Sentinel-1 data found in {DATA_DIR}.\n"
        "Please place .tiff, .zip, or .SAFE files in the data/ directory."
    )
