"""
export_v2.py  -  dataset v2
For every city: one clear Sentinel-2 scene (RGB) + the closest Sentinel-1 scene from EACH
orbit direction (ascending and descending), all on the same 10 m grid.
  * downloads locally  -> data/raw_v2/<city>/S2_RGB.tif, S1_ASC.tif, S1_DESC.tif
  * also exports to Google Drive folder "sar_rgb_v2" (for Colab)
  * writes data/raw_v2/metadata.csv

Cities are split into EVAL (the 12 from v1, used only for measuring) and DEV (new cities,
can be used for tuning / training).

Run from the project folder:  python export_v2.py
"""

import csv
import urllib.request
from pathlib import Path

import ee

PROJECT_ID = "custom-defender-515915-g9"
DRIVE_FOLDER = "sar_rgb_v2"
DATE_START, DATE_END = "2025-01-01", "2026-01-01"
MAX_CLOUD = 5
MAX_DAYS_APART = 12
AOI_SIZE_M = 10240
OUT_DIR = Path(__file__).parent / "data" / "raw_v2"

EVAL = [
    ("tel_aviv", 34.78, 32.08), ("jerusalem", 35.21, 31.77), ("cairo", 31.24, 30.04),
    ("paris", 2.35, 48.86), ("london", -0.12, 51.51), ("berlin", 13.40, 52.52),
    ("rome", 12.50, 41.90), ("new_york", -73.98, 40.75), ("los_angeles", -118.25, 34.05),
    ("tokyo", 139.69, 35.69), ("delhi", 77.21, 28.61), ("sydney", 151.21, -33.87),
]
DEV = [
    ("madrid", -3.70, 40.42), ("istanbul", 28.98, 41.01), ("dubai", 55.27, 25.20),
    ("mumbai", 72.88, 19.08), ("shanghai", 121.47, 31.23), ("seoul", 126.98, 37.57),
    ("mexico_city", -99.13, 19.43), ("sao_paulo", -46.63, -23.55), ("chicago", -87.63, 41.88),
    ("toronto", -79.38, 43.65), ("johannesburg", 28.05, -26.20), ("buenos_aires", -58.38, -34.60),
]


def square_aoi(lon, lat):
    return ee.Geometry.Point(lon, lat).buffer(AOI_SIZE_M / 2).bounds()


def s2_candidates(aoi):
    return (ee.ImageCollection("COPERNICUS/S2_HARMONIZED")
            .filterBounds(aoi).filterDate(DATE_START, DATE_END)
            .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", MAX_CLOUD))
            .filter(ee.Filter.contains(leftField=".geo", rightValue=aoi))
            .sort("CLOUDY_PIXEL_PERCENTAGE").limit(8))


def closest_s1(aoi, date, direction):
    col = (ee.ImageCollection("COPERNICUS/S1_GRD")
           .filterBounds(aoi)
           .filterDate(date.advance(-MAX_DAYS_APART, "day"), date.advance(MAX_DAYS_APART, "day"))
           .filter(ee.Filter.eq("instrumentMode", "IW"))
           .filter(ee.Filter.eq("orbitProperties_pass", direction))
           .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
           .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
           .filter(ee.Filter.contains(leftField=".geo", rightValue=aoi))
           .map(lambda im: im.set("dt", ee.Number(im.date().difference(date, "day")).abs()))
           .sort("dt"))
    return col.first() if col.size().getInfo() > 0 else None


def save(image, aoi, crs, transform, path, drive_name):
    if not path.exists():
        url = image.getDownloadURL({"region": aoi, "crs": crs, "crs_transform": transform,
                                    "format": "GEO_TIFF"})
        urllib.request.urlretrieve(url, path)
    ee.batch.Export.image.toDrive(image=image, description=drive_name, folder=DRIVE_FOLDER,
                                  fileNamePrefix=drive_name, region=aoi, crs=crs,
                                  crsTransform=transform, maxPixels=1e9).start()


def main():
    ee.Initialize(project=PROJECT_ID)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for split, cities in [("eval", EVAL), ("dev", DEV)]:
        for name, lon, lat in cities:
            aoi = square_aoi(lon, lat)
            cands = s2_candidates(aoi)
            n = cands.size().getInfo()
            best = None
            for i in range(n):   # prefer an S2 scene that has BOTH orbit directions nearby
                s2 = ee.Image(cands.toList(n).get(i))
                asc = closest_s1(aoi, s2.date(), "ASCENDING")
                desc = closest_s1(aoi, s2.date(), "DESCENDING")
                score = (asc is not None) + (desc is not None)
                if best is None or score > best[0]:
                    best = (score, s2, asc, desc)
                if score == 2:
                    break
            if best is None or best[0] == 0:
                print(f"[{split}/{name}] no usable pair - skipped")
                continue
            _, s2, asc, desc = best
            proj = s2.select("B4").projection().getInfo()
            crs, transform = proj["crs"], proj["transform"]
            cdir = OUT_DIR / name
            cdir.mkdir(exist_ok=True)

            save(s2.select(["B4", "B3", "B2"]), aoi, crs, transform, cdir / "S2_RGB.tif", f"{name}_S2_RGB")
            info = {"asc": "", "desc": "", "asc_date": "", "desc_date": ""}
            for img, tag in [(asc, "ASC"), (desc, "DESC")]:
                if img is None:
                    continue
                img = ee.Image(img)
                sar = img.select(["VV", "VH"]).resample("bilinear").toFloat()
                save(sar, aoi, crs, transform, cdir / f"S1_{tag}.tif", f"{name}_S1_{tag}")
                info[tag.lower()] = img.get("system:index").getInfo()
                info[tag.lower() + "_date"] = img.date().format("YYYY-MM-dd").getInfo()

            s2_date = s2.date().format("YYYY-MM-dd").getInfo()
            rows.append([split, name, lon, lat, s2_date, info["asc_date"], info["desc_date"], crs,
                         s2.get("PRODUCT_ID").getInfo(), info["asc"], info["desc"]])
            print(f"[{split}/{name}] S2 {s2_date} | ASC {info['asc_date'] or '-'} | DESC {info['desc_date'] or '-'}")

    with open(OUT_DIR / "metadata.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["split", "city", "lon", "lat", "s2_date", "s1_asc_date", "s1_desc_date", "crs",
                    "s2_product_id", "s1_asc_id", "s1_desc_id"])
        w.writerows(rows)
    print(f"\nDone: {len(rows)} cities -> {OUT_DIR}  (Drive copies: folder '{DRIVE_FOLDER}')")


if __name__ == "__main__":
    main()
