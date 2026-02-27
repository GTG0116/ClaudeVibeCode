#!/usr/bin/env python3
"""
MRMS Weather Data Processor
============================
Fetches the latest MRMS radar data from NOAA's public AWS S3 bucket,
processes reflectivity and precipitation type products, and generates
transparent PNG overlays + metadata JSON for the web viewer.
"""

import os
import sys
import json
import gzip
import tempfile
import datetime
import urllib.request
import traceback

import numpy as np
from PIL import Image
from scipy.ndimage import zoom
import s3fs
import xarray as xr

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
REGION = "CONUS"
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
OUTPUT_DIR = os.path.join(PROJECT_DIR, "data")

MAX_IMAGE_WIDTH = 2400          # Downsample large grids for web
MAX_AGE_HOURS = 6               # Reject files older than this
HTTP_TIMEOUT = 120              # seconds

# Products to fetch — first match wins
REFLECTIVITY_PRODUCTS = [
    "MergedReflectivityQCComposite_00.50",
    "MergedBaseReflectivityQC_00.50",
    "SeamlessHSR_00.00",
]

PRECIP_FLAG_PRODUCTS = [
    "PrecipFlag_00.00",
    "PrecipRate_00.00",
]

# ---------------------------------------------------------------------------
# NWS Reflectivity color scale  (min_dBZ, max_dBZ, R, G, B, A)
# ---------------------------------------------------------------------------
REFLECTIVITY_COLORS = [
    (-10,   5, 100, 100, 100, 0),
    (  5,  10,   4, 233, 231, 170),
    ( 10,  15,   1, 159, 159, 180),
    ( 15,  20,   2, 115,   0, 185),
    ( 20,  25,   1, 159,   0, 195),
    ( 25,  30,   0, 198,   0, 200),
    ( 30,  35,   0, 255,   0, 210),
    ( 35,  40, 255, 255,   0, 215),
    ( 40,  45, 231, 192,   0, 220),
    ( 45,  50, 255, 144,   0, 225),
    ( 50,  55, 255,   0,   0, 230),
    ( 55,  60, 214,   0,   0, 235),
    ( 60,  65, 192,   0,   0, 240),
    ( 65,  70, 255,   0, 255, 240),
    ( 70,  75, 153,  85, 201, 245),
    ( 75,  85, 255, 255, 255, 250),
]

# ---------------------------------------------------------------------------
# Precipitation‑type flag → (label, R, G, B, A)
# ---------------------------------------------------------------------------
PRECIP_TYPE_MAP = {
    1:  ("Warm Rain",        0, 200,   0, 200),
    2:  ("Snow",             0, 176, 246, 200),
    3:  ("Ice / Sleet",    255, 105, 180, 200),
    4:  ("Freezing Rain",  255,   0, 255, 200),
    5:  ("Trop. Rain",      0, 255, 100, 200),
    6:  ("Cool Rain",       0, 150,  80, 200),
    7:  ("Trop. Strat.",   50, 255,  50, 200),
    8:  ("Convective",    255,  50,   0, 200),
    9:  ("Trop. Conv.",   255, 130,   0, 200),
    10: ("Hail",          255, 255, 255, 220),
    91: ("Frzg. Rain",    200,   0, 255, 200),
    96: ("Frzg. Drizzle", 170, 130, 255, 200),
}


# ===================================================================
# Helpers
# ===================================================================

def log(msg: str):
    print(f"[MRMS] {msg}", flush=True)


def get_latest_file(aws, product: str) -> tuple[str | None, datetime.datetime | None]:
    """Return (s3_key, file_datetime) for the most recent file, or (None, None)."""
    now = datetime.datetime.now(datetime.timezone.utc)

    for day_offset in (0, 1):
        day = now - datetime.timedelta(days=day_offset)
        datestring = day.strftime("%Y%m%d")
        prefix = f"noaa-mrms-pds/{REGION}/{product}/{datestring}/"
        try:
            files = sorted(aws.ls(prefix, refresh=True))
        except Exception:
            continue
        if not files:
            continue

        most_recent = files[-1]
        # Parse timestamp: …_YYYYMMDD-HHMMSS.grib2.gz
        try:
            ts_part = most_recent.rsplit("_", 1)[-1].replace(".grib2.gz", "")
            file_dt = datetime.datetime.strptime(ts_part, "%Y%m%d-%H%M%S").replace(
                tzinfo=datetime.timezone.utc
            )
        except ValueError:
            file_dt = now  # can't parse → assume recent

        age_hours = (now - file_dt).total_seconds() / 3600
        if age_hours > MAX_AGE_HOURS:
            log(f"  Skipping {product}: latest file is {age_hours:.1f}h old")
            continue

        return most_recent, file_dt

    return None, None


def download_grib2(s3_key: str) -> xr.DataArray:
    """Download a .grib2.gz from S3, decompress, and return an xarray DataArray."""
    url_path = s3_key.replace("noaa-mrms-pds/", "", 1)
    url = f"https://noaa-mrms-pds.s3.amazonaws.com/{url_path}"
    log(f"  Downloading {url}")

    req = urllib.request.Request(url)
    with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT) as resp:
        compressed = resp.read()

    decompressed = gzip.decompress(compressed)
    log(f"  Decompressed: {len(decompressed) / 1e6:.1f} MB")

    fd, tmp_path = tempfile.mkstemp(suffix=".grib2")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(decompressed)
        data = xr.load_dataarray(tmp_path, engine="cfgrib")
    finally:
        os.unlink(tmp_path)

    return data


def normalize_coords(data: xr.DataArray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Return (values_2d, lats_1d, lons_1d) with:
      - longitudes in [-180, 180]
      - latitudes from north → south (top of image = north)
    """
    values = data.values.copy()

    # Determine coordinate names
    lat_name = "latitude" if "latitude" in data.coords else "lat"
    lon_name = "longitude" if "longitude" in data.coords else "lon"
    lats = data.coords[lat_name].values
    lons = data.coords[lon_name].values

    # Convert 0–360 → −180–180
    if np.any(lons > 180):
        lons = np.where(lons > 180, lons - 360, lons)
        sort_idx = np.argsort(lons)
        lons = lons[sort_idx]
        values = values[:, sort_idx]

    # Ensure north → south
    if lats[0] < lats[-1]:
        lats = lats[::-1]
        values = values[::-1, :]

    return values, lats, lons


def downscale(rgba: np.ndarray, max_width: int) -> np.ndarray:
    """Resize RGBA array to fit within max_width, preserving aspect ratio."""
    h, w, _ = rgba.shape
    if w <= max_width:
        return rgba
    ratio = max_width / w
    new_h = max(1, int(h * ratio))
    new_w = max_width
    # Use nearest‑neighbor for categorical / sharp data
    img = Image.fromarray(rgba, "RGBA")
    img = img.resize((new_w, new_h), Image.NEAREST)
    return np.array(img)


# ===================================================================
# Image generators
# ===================================================================

def render_reflectivity(values: np.ndarray) -> np.ndarray:
    """Map reflectivity dBZ values → RGBA image array."""
    h, w = values.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)

    for lo, hi, r, g, b, a in REFLECTIVITY_COLORS:
        mask = (values >= lo) & (values < hi)
        rgba[mask] = [r, g, b, a]

    return rgba


def render_precip_type(values: np.ndarray) -> np.ndarray:
    """Map PrecipFlag categorical values → RGBA image array."""
    h, w = values.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)

    int_values = np.rint(values).astype(int)
    for flag, (label, r, g, b, a) in PRECIP_TYPE_MAP.items():
        mask = int_values == flag
        rgba[mask] = [r, g, b, a]

    return rgba


# ===================================================================
# Main pipeline
# ===================================================================

def process_product(aws, product_names: list[str], renderer, output_name: str) -> dict | None:
    """
    Try each product name in order. First success → render PNG + return metadata dict.
    """
    for product in product_names:
        log(f"Trying product: {product}")
        s3_key, file_dt = get_latest_file(aws, product)
        if s3_key is None:
            log(f"  No recent data for {product}")
            continue

        try:
            data = download_grib2(s3_key)
        except Exception as exc:
            log(f"  Failed to download/read {product}: {exc}")
            traceback.print_exc()
            continue

        values, lats, lons = normalize_coords(data)
        log(f"  Grid shape: {values.shape}  lats=[{lats[0]:.2f}..{lats[-1]:.2f}]  lons=[{lons[0]:.2f}..{lons[-1]:.2f}]")

        rgba = renderer(values)
        rgba = downscale(rgba, MAX_IMAGE_WIDTH)

        out_path = os.path.join(OUTPUT_DIR, output_name)
        img = Image.fromarray(rgba, "RGBA")
        img.save(out_path, "PNG", optimize=True)
        log(f"  Saved {out_path} ({os.path.getsize(out_path) / 1e3:.0f} KB)")

        return {
            "file": output_name,
            "product": product,
            "timestamp": file_dt.isoformat() if file_dt else None,
            "bounds": [
                [float(lats[-1]), float(lons[0])],   # south‑west
                [float(lats[0]),  float(lons[-1])],   # north‑east
            ],
        }

    return None


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    log("Connecting to NOAA MRMS S3 bucket (anonymous)…")
    aws = s3fs.S3FileSystem(anon=True)

    metadata: dict = {
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "region": REGION,
        "products": {},
    }

    # --- Reflectivity ---
    log("=== Processing Reflectivity ===")
    ref_meta = process_product(
        aws, REFLECTIVITY_PRODUCTS, render_reflectivity, "reflectivity.png"
    )
    if ref_meta:
        metadata["products"]["reflectivity"] = ref_meta
        log("Reflectivity ✓")
    else:
        log("Reflectivity: no data available")

    # --- Precipitation Type ---
    log("=== Processing Precipitation Type ===")
    pt_meta = process_product(
        aws, PRECIP_FLAG_PRODUCTS, render_precip_type, "precip_type.png"
    )
    if pt_meta:
        metadata["products"]["precip_type"] = pt_meta
        log("Precipitation Type ✓")
    else:
        log("Precipitation Type: no data available")

    # --- Write metadata ---
    meta_path = os.path.join(OUTPUT_DIR, "metadata.json")
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)
    log(f"Metadata written to {meta_path}")

    # Exit non‑zero if nothing was produced
    if not metadata["products"]:
        log("ERROR: No products could be processed!")
        sys.exit(1)

    log("Done.")


if __name__ == "__main__":
    main()
