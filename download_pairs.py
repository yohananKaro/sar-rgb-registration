"""
download_pairs.py
Downloads the S2 RGB + S1 SAR pairs listed in pairs_metadata.csv straight from
Earth Engine into data/raw/  (no Google Drive needed).
Uses the exact same images and the same 10 m grid as export_pairs.py.

Run (from the project folder):  python download_pairs.py
"""

import csv
import urllib.request
from pathlib import Path

import ee

PROJECT_ID = "custom-defender-515915-g9"
AOI_SIZE_M = 10240
OUT_DIR = Path(__file__).parent / "data" / "raw"


def square_aoi(lon, lat, size_m):
    return ee.Geometry.Point(lon, lat).buffer(size_m / 2).bounds()


def download(image, aoi, crs, transform, out_path):
    url = image.getDownloadURL({
        "region": aoi,
        "crs": crs,
        "crs_transform": transform,
        "format": "GEO_TIFF",
    })
    urllib.request.urlretrieve(url, out_path)


def main():
    ee.Initialize(project=PROJECT_ID)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(Path(__file__).parent / "pairs_metadata.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    for r in rows:
        name = r["region"]
        aoi = square_aoi(float(r["lon"]), float(r["lat"]), AOI_SIZE_M)

        s2 = (ee.ImageCollection("COPERNICUS/S2_HARMONIZED")
              .filter(ee.Filter.eq("PRODUCT_ID", r["s2_product_id"]))
              .filterBounds(aoi).first())
        s1 = ee.Image("COPERNICUS/S1_GRD/" + r["s1_id"])

        proj = s2.select("B4").projection().getInfo()
        crs, transform = proj["crs"], proj["transform"]

        rgb = s2.select(["B4", "B3", "B2"])
        sar = s1.select(["VV", "VH"]).resample("bilinear").toFloat()

        for img, tag in [(rgb, "S2_RGB"), (sar, "S1_SAR")]:
            out = OUT_DIR / f"{name}_{tag}.tif"
            if out.exists():
                print(f"[{name}] {out.name} already exists - skipped")
                continue
            download(img, aoi, crs, transform, out)
            print(f"[{name}] saved {out.name}  ({out.stat().st_size / 1e6:.1f} MB)")

    print(f"\nDone. Files are in {OUT_DIR}")


if __name__ == "__main__":
    main()
