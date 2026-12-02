"""
export_pairs.py
Exports pixel-aligned Sentinel-2 (RGB) + Sentinel-1 (SAR) pairs from Google Earth Engine
to a Google Drive folder. Both images of a pair are exported on the SAME grid
(same CRS, same 10 m pixel grid, same extent), so they open in QGIS in the same coordinates.

Run:  python export_pairs.py
Then watch progress at: https://code.earthengine.google.com/tasks
(or Google Cloud console -> Earth Engine -> Tasks)
"""

import csv
import ee

# ---------------------------------------------------------------- settings
PROJECT_ID = "custom-defender-515915-g9"
DRIVE_FOLDER = "sar_rgb_pairs"        # created automatically in your Google Drive
YEAR_START, YEAR_END = "2025-01-01", "2026-01-01"
MAX_CLOUD = 5                         # % clouds allowed in the Sentinel-2 scene
MAX_DAYS_APART = 10                   # max days between the S2 and S1 acquisitions
AOI_SIZE_M = 10240                    # square side in meters -> 1024 x 1024 px at 10 m

# name, lon, lat  -- large cities only (urban texture is the project's focus).
# Mix of street layouts (grid / organic), building heights and climates.
REGIONS = [
    ("tel_aviv",     34.78,  32.08),
    ("jerusalem",    35.21,  31.77),
    ("cairo",        31.24,  30.04),
    ("paris",         2.35,  48.86),
    ("london",       -0.12,  51.51),
    ("berlin",       13.40,  52.52),
    ("rome",         12.50,  41.90),
    ("new_york",    -73.98,  40.75),
    ("los_angeles", -118.25, 34.05),
    ("tokyo",       139.69,  35.69),
    ("delhi",        77.21,  28.61),
    ("sydney",      151.21, -33.87),
]
# ------------------------------------------------------------------------


def square_aoi(lon, lat, size_m):
    return ee.Geometry.Point(lon, lat).buffer(size_m / 2).bounds()


def best_s2(aoi):
    """Least-cloudy Sentinel-2 L1C scene that fully contains the AOI."""
    col = (ee.ImageCollection("COPERNICUS/S2_HARMONIZED")
           .filterBounds(aoi)
           .filterDate(YEAR_START, YEAR_END)
           .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", MAX_CLOUD))
           .filter(ee.Filter.contains(leftField=".geo", rightValue=aoi))
           .sort("CLOUDY_PIXEL_PERCENTAGE"))
    return col, col.size()


def closest_s1(aoi, s2_date):
    """Sentinel-1 GRD (IW, VV+VH) closest in time to the S2 scene, fully containing the AOI."""
    col = (ee.ImageCollection("COPERNICUS/S1_GRD")
           .filterBounds(aoi)
           .filterDate(s2_date.advance(-MAX_DAYS_APART, "day"),
                       s2_date.advance(MAX_DAYS_APART, "day"))
           .filter(ee.Filter.eq("instrumentMode", "IW"))
           .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
           .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
           .filter(ee.Filter.contains(leftField=".geo", rightValue=aoi))
           .map(lambda im: im.set(
               "dt", ee.Number(im.date().difference(s2_date, "day")).abs())))
    return col.sort("dt"), col.size()


def main():
    ee.Initialize(project=PROJECT_ID)
    rows = []

    for name, lon, lat in REGIONS:
        aoi = square_aoi(lon, lat, AOI_SIZE_M)

        s2_col, n_s2 = best_s2(aoi)
        if n_s2.getInfo() == 0:
            print(f"[{name}] no cloud-free Sentinel-2 scene - skipped")
            continue

        # S2 scenes are searched from least cloudy; take the first one that has an S1 partner
        s2_list = s2_col.limit(5).toList(5)
        found = False
        for i in range(min(5, n_s2.getInfo())):
            s2 = ee.Image(s2_list.get(i))
            s2_date = s2.date()
            s1_col, n_s1 = closest_s1(aoi, s2_date)
            if n_s1.getInfo() > 0:
                s1 = ee.Image(s1_col.first())
                found = True
                break
        if not found:
            print(f"[{name}] no Sentinel-1 within {MAX_DAYS_APART} days of a clear S2 scene - skipped")
            continue

        # Common grid = the native 10 m grid of the Sentinel-2 scene
        proj = s2.select("B4").projection().getInfo()
        crs, transform = proj["crs"], proj["transform"]

        rgb = s2.select(["B4", "B3", "B2"])                       # uint16 reflectance x10000
        sar = s1.select(["VV", "VH"]).resample("bilinear").toFloat()  # dB, terrain-corrected

        s2_id = s2.get("PRODUCT_ID").getInfo()
        s1_id = s1.get("system:index").getInfo()
        s2_day = s2_date.format("YYYY-MM-dd").getInfo()
        s1_day = s1.date().format("YYYY-MM-dd").getInfo()
        orbit = s1.get("orbitProperties_pass").getInfo()

        for img, tag in [(rgb, "S2_RGB"), (sar, "S1_SAR")]:
            task = ee.batch.Export.image.toDrive(
                image=img,
                description=f"{name}_{tag}",
                folder=DRIVE_FOLDER,
                fileNamePrefix=f"{name}_{tag}",
                region=aoi,
                crs=crs,
                crsTransform=transform,
                maxPixels=1e9,
                fileFormat="GeoTIFF",
            )
            task.start()

        rows.append([name, lon, lat, s2_day, s1_day, orbit, crs, s2_id, s1_id])
        print(f"[{name}] export started: S2 {s2_day} + S1 {s1_day} ({orbit})")

    with open("pairs_metadata.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["region", "lon", "lat", "s2_date", "s1_date", "s1_orbit_pass",
                    "crs", "s2_product_id", "s1_id"])
        w.writerows(rows)

    print(f"\n{len(rows)} pairs started. Metadata saved to pairs_metadata.csv")
    print("Track progress: https://code.earthengine.google.com/tasks")


if __name__ == "__main__":
    main()
