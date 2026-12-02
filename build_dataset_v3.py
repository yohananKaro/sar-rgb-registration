"""
build_dataset_v3.py  -  dataset v3: chosen by DATA QUALITY, not by a fixed city list.
  v3 = (1) better data: cities/dates chosen by quality, both orbit directions, close dates
       (2) task: find a small RGB patch (128/256) inside a larger SAR map that serves as ground truth

For ~70 candidate cities it searches (2025-06 .. 2026-10) for the best Sentinel-2 date such that:
  * the S2 RGB is (almost) cloud free INSIDE the area (s2cloudless < 1%) and fully covered (no empty edge)
  * there are enough Sentinel-1 images in BOTH directions (ascending AND descending), within +-45 days,
    from ONE relative orbit per direction (one fixed geometry -> the mean map is not smeared)
  * there is a single S1 acquisition of each direction within +-12 days of the S2 date
Cities that fail are reported and skipped.

Geometry: the RGB area is an exact square of 1024x1024 px (10.24 km) on the S2 10 m grid
(= 8x8 patches of 128 or 4x4 of 256). The SAR files cover the same area plus a 64 px (640 m) margin
on every side, on the SAME grid (so a patch near the edge can still be searched for in the SAR).

Files per city (Drive folder "sar_rgb_v3"; also local data/raw_v3/<city>/ with --local):
    <city>__S2_RGB.tif          B4,B3,B2 (uint16), 1024x1024
    <city>__S1_ASC_single.tif   VV,VH dB, nearest ascending acquisition, 1152x1152
    <city>__S1_DESC_single.tif  VV,VH dB, nearest descending acquisition
    <city>__S1_ASC_mean.tif     VV,VH dB + count, mean of the ascending orbit within +-45 days
    <city>__S1_DESC_mean.tif    VV,VH dB + count, mean of the descending orbit within +-45 days

Usage (from the project folder):
    python build_dataset_v3.py scan            -> data/raw_v3/scan_v3.csv  (no files, only checks)
    python build_dataset_v3.py export          -> Drive export of all cities that passed
    python build_dataset_v3.py export --local  -> also download to data/raw_v3/<city>/
    (both accept city names at the end to run on some cities only, e.g.  scan tel_aviv paris)
    python build_dataset_v3.py scan --fresh    -> data/raw_v3/scan_fresh.csv (new test-only cities, never used before)
    python build_dataset_v3.py export --fresh  -> Drive "sar_rgb_fresh": first 3 passing cities x 3 files = max 9 images
"""

import csv
import time
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import ee

PROJECT_ID = "custom-defender-515915-g9"
DRIVE_FOLDER = "sar_rgb_v3"
HERE = Path(__file__).parent
OUT = HERE / "data" / "raw_v3"
SCAN_CSV = OUT / "scan_v3.csv"
STARTED = OUT / "export_started.txt"
OLD_META = HERE / "data" / "raw_v2" / "metadata.csv"
FRESH_MODE = False

S2_START, S2_END = "2025-06-01", "2026-10-15"
S1_START, S1_END = "2025-04-01", "2026-12-01"
MEAN_DAYS = 45          # mean SAR: +-45 days around the S2 date
SINGLE_DAYS = 12        # single SAR: at most 12 days from the S2 date
MIN_MEAN_IMAGES = 5     # per direction, from one orbit
MAX_CLOUD = 0.01        # cloud fraction inside the area
MIN_COVER = 0.995       # valid S2 pixels inside the area
RGB_PX = 1024
MARGIN_PX = 64

# (name, lon, lat, region)
CITIES = [
    ("tel_aviv", 34.78, 32.08, "mideast"), ("jerusalem", 35.21, 31.77, "mideast"), ("amman", 35.91, 31.95, "mideast"),
    ("cairo", 31.24, 30.04, "mideast"), ("dubai", 55.27, 25.20, "mideast"), ("riyadh", 46.68, 24.71, "mideast"),
    ("tehran", 51.39, 35.69, "mideast"), ("istanbul", 28.98, 41.01, "mideast"),
    ("paris", 2.35, 48.86, "europe"), ("london", -0.12, 51.51, "europe"), ("berlin", 13.40, 52.52, "europe"),
    ("rome", 12.50, 41.90, "europe"), ("madrid", -3.70, 40.42, "europe"), ("amsterdam", 4.90, 52.37, "europe"),
    ("vienna", 16.37, 48.21, "europe"), ("warsaw", 21.01, 52.23, "europe"), ("prague", 14.42, 50.08, "europe"),
    ("budapest", 19.04, 47.50, "europe"), ("milan", 9.19, 45.46, "europe"), ("barcelona", 2.15, 41.40, "europe"),
    ("lisbon", -9.14, 38.74, "europe"), ("athens", 23.73, 37.98, "europe"), ("munich", 11.58, 48.14, "europe"),
    ("brussels", 4.35, 50.85, "europe"), ("stockholm", 18.06, 59.33, "europe"), ("copenhagen", 12.55, 55.68, "europe"),
    ("bucharest", 26.10, 44.43, "europe"), ("kyiv", 30.52, 50.45, "europe"),
    ("casablanca", -7.59, 33.57, "africa"), ("lagos", 3.38, 6.52, "africa"), ("nairobi", 36.82, -1.29, "africa"),
    ("johannesburg", 28.05, -26.20, "africa"),
    ("delhi", 77.21, 28.61, "asia"), ("mumbai", 72.88, 19.08, "asia"), ("bangalore", 77.59, 12.97, "asia"),
    ("karachi", 67.03, 24.88, "asia"), ("dhaka", 90.41, 23.81, "asia"), ("bangkok", 100.52, 13.75, "asia"),
    ("singapore", 103.85, 1.32, "asia"), ("jakarta", 106.83, -6.20, "asia"), ("manila", 121.00, 14.60, "asia"),
    ("hanoi", 105.84, 21.03, "asia"), ("shanghai", 121.47, 31.23, "asia"), ("beijing", 116.40, 39.90, "asia"),
    ("guangzhou", 113.26, 23.13, "asia"), ("seoul", 126.98, 37.57, "asia"), ("tokyo", 139.69, 35.69, "asia"),
    ("osaka", 135.50, 34.69, "asia"), ("taipei", 121.54, 25.04, "asia"),
    ("new_york", -73.95, 40.73, "america"), ("los_angeles", -118.24, 34.05, "america"),
    ("chicago", -87.68, 41.88, "america"), ("toronto", -79.40, 43.68, "america"), ("mexico_city", -99.13, 19.43, "america"),
    ("sao_paulo", -46.63, -23.55, "america"), ("buenos_aires", -58.42, -34.61, "america"),
    ("houston", -95.37, 29.76, "america"), ("phoenix", -112.07, 33.45, "america"), ("denver", -104.99, 39.74, "america"),
    ("montreal", -73.60, 45.52, "america"), ("bogota", -74.08, 4.65, "america"), ("lima", -77.03, -12.06, "america"),
    ("santiago", -70.65, -33.45, "america"),
    ("sydney", 151.15, -33.87, "oceania"), ("melbourne", 144.96, -37.81, "oceania"),
    ("auckland", 174.76, -36.86, "oceania"), ("perth", 115.86, -31.95, "oceania"),
]

# FRESH: never seen in any step (no training, no tuning, no evaluation). Test-only, tiny export:
# 3 files per city (RGB + ASC mean + DESC mean), at most 3 cities -> at most 9 images.
FRESH = [("beer_sheva", 34.79, 31.25, "fresh"), ("lyon", 4.84, 45.76, "fresh"), ("dallas", -96.80, 32.78, "fresh"),
         ("ankara", 32.85, 39.93, "fresh"), ("adelaide", 138.60, -34.93, "fresh"), ("valencia", -0.38, 39.47, "fresh")]
FRESH_MAX = 3
FRESH_FOLDER = "sar_rgb_fresh"
FRESH_CSV = OUT / "scan_fresh.csv"
FRESH_TAGS = ("S2_RGB", "S1_ASC_mean", "S1_DESC_mean")


def ms(date_str):
    return datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp() * 1000


def day(t_ms):
    return datetime.fromtimestamp(t_ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d")


def assign_splits():
    """old cities keep their v2 split; new cities alternate dev/eval inside each region"""
    split = {n: "fresh" for n, _, _, _ in FRESH}
    if OLD_META.exists():
        for r in csv.DictReader(open(OLD_META, encoding="utf-8")):
            split[r["city"]] = r["split"]
    by_region = {}
    for name, _, _, reg in CITIES:
        by_region.setdefault(reg, []).append(name)
    if FRESH_MODE:
        return split
    for reg, names in by_region.items():
        n_eval = sum(split.get(n) == "eval" for n in names)
        n_dev = sum(split.get(n) == "dev" for n in names)
        for n in names:
            if n not in split:
                split[n] = "eval" if n_eval < n_dev else "dev"
                n_eval += split[n] == "eval"
                n_dev += split[n] == "dev"
    return split


def best_orbit(s1_list, pass_name, t, days):
    """s1_list: [time, pass, orbit, index]. returns (orbit, n_images, nearest_index, nearest_dt_days)"""
    groups = {}
    for tt, p, orb, idx in s1_list:
        if p == pass_name and abs(tt - t) <= days * 86400e3:
            groups.setdefault(orb, []).append((abs(tt - t) / 86400e3, idx))
    if not groups:
        return None, 0, None, None
    orb, items = max(groups.items(), key=lambda kv: (len(kv[1]), -min(kv[1])[0]))
    dt, idx = min(items)
    return orb, len(items), idx, round(dt, 1)


def quality(s2_index, aoi):
    s2 = ee.Image("COPERNICUS/S2_HARMONIZED/" + s2_index)
    cp = ee.Image("COPERNICUS/S2_CLOUD_PROBABILITY/" + s2_index).select("probability")
    stack = (s2.select("B4").gt(0).unmask(0).rename("cover")
             .addBands(cp.gt(40).unmask(0).rename("cloud"))
             .addBands(ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("occurrence").gt(50).unmask(0).rename("water"))
             .addBands(ee.Image("USGS/SRTMGL1_003").rename("elev")))
    red = ee.Reducer.mean().combine(ee.Reducer.stdDev(), sharedInputs=True)
    v = stack.reduceRegion(red, aoi, 60, bestEffort=True, maxPixels=1e8).getInfo()
    return (v.get("cover_mean") or 0, v.get("cloud_mean") or 1, v.get("water_mean") or 0, v.get("elev_stdDev") or 0)


def step(msg, t0):
    print(f"      .. {msg} ({time.time() - t0:.0f}s)", flush=True)


def least_water_center(lon, lat):
    """try centres shifted by up to 5 km; return the one whose 10.24 km square has the least water"""
    import math
    dlat = 1 / 111.32
    dlon = 1 / (111.32 * math.cos(math.radians(lat)))
    pts = []
    for dy in (-5, -2.5, 0, 2.5, 5):
        for dx in (-5, -2.5, 0, 2.5, 5):
            pts.append((round(lon + dx * dlon, 4), round(lat + dy * dlat, 4), math.hypot(dx, dy)))
    fc = ee.FeatureCollection([ee.Feature(ee.Geometry.Point(x, y).buffer(5120).bounds(), {"i": i})
                               for i, (x, y, _) in enumerate(pts)])
    water = ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("occurrence").gt(50).unmask(0).rename("w")
    res = water.reduceRegions(fc, ee.Reducer.mean(), 90).reduceColumns(ee.Reducer.toList(2), ["i", "mean"]).get("list").getInfo()
    w = {int(i): m for i, m in res}
    base = w.get(12, 0)                       # index 12 = original centre
    if base < 0.10:
        return lon, lat, base, base
    best = min(range(len(pts)), key=lambda i: (round(w.get(i, 1), 2), pts[i][2]))
    return pts[best][0], pts[best][1], base, w.get(best, base)


def scan_city(name, lon, lat):
    t0 = time.time()
    aoi = ee.Geometry.Point(lon, lat).buffer(6500).bounds()   # a bit larger than SAR area: used for "contains" checks
    s2c = (ee.ImageCollection("COPERNICUS/S2_HARMONIZED").filterBounds(aoi).filterDate(S2_START, S2_END)
           .filter(ee.Filter.contains(leftField=".geo", rightValue=aoi))
           .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 10)).sort("CLOUDY_PIXEL_PERCENTAGE").limit(25))
    s2_list = s2c.reduceColumns(ee.Reducer.toList(3), ["system:index", "system:time_start",
                                                       "CLOUDY_PIXEL_PERCENTAGE"]).get("list").getInfo()
    step(f"S2 candidates: {len(s2_list)}", t0)
    s1c = (ee.ImageCollection("COPERNICUS/S1_GRD").filterBounds(aoi).filterDate(S1_START, S1_END)
           .filter(ee.Filter.eq("instrumentMode", "IW"))
           .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
           .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
           .filter(ee.Filter.contains(leftField=".geo", rightValue=aoi)))
    s1_list = s1c.reduceColumns(ee.Reducer.toList(4), ["system:time_start", "orbitProperties_pass",
                                                       "relativeOrbitNumber_start", "system:index"]).get("list").getInfo()
    step(f"S1 images over the area: {len(s1_list)}", t0)
    cands = []
    for idx, t, tile_cloud in s2_list:
        a = best_orbit(s1_list, "ASCENDING", t, MEAN_DAYS)
        d = best_orbit(s1_list, "DESCENDING", t, MEAN_DAYS)
        single_ok = (a[3] is not None and a[3] <= SINGLE_DAYS and d[3] is not None and d[3] <= SINGLE_DAYS)
        score = min(a[1], d[1]) if single_ok else -1
        cands.append((score, -tile_cloud, idx, t, tile_cloud, a, d))
    cands.sort(reverse=True)
    reason = "no cloud-free S2 fully covering the area" if not cands else "no date with both directions"
    for score, _, idx, t, tile_cloud, a, d in cands[:12]:
        if score < MIN_MEAN_IMAGES:
            reason = f"best date has only {max(score, 0)} images in the weaker direction"
            break
        cover, cloud, water, elev_sd = quality(idx, aoi)
        step(f"quality check {day(t)}: clouds {cloud:.1%}, coverage {cover:.1%}", t0)
        if cloud > MAX_CLOUD or cover < MIN_COVER:
            reason = f"clouds {cloud:.1%} / coverage {cover:.1%}"
            continue
        return dict(ok=1, reason="", s2_index=idx, s2_date=day(t), tile_cloud=round(tile_cloud, 2),
                    aoi_cloud=round(cloud, 4), coverage=round(cover, 4), water_frac=round(water, 3),
                    elev_std_m=round(elev_sd, 1),
                    asc_orbit=a[0], n_asc=a[1], asc_single=a[2], asc_single_dt=a[3],
                    desc_orbit=d[0], n_desc=d[1], desc_single=d[2], desc_single_dt=d[3])
    return dict(ok=0, reason=reason)


FIELDS = ["city", "region", "split", "lon", "lat", "ok", "reason", "s2_index", "s2_date", "tile_cloud", "aoi_cloud",
          "coverage", "water_frac", "elev_std_m", "asc_orbit", "n_asc", "asc_single", "asc_single_dt",
          "desc_orbit", "n_desc", "desc_single", "desc_single_dt"]


def scan(only):
    OUT.mkdir(parents=True, exist_ok=True)
    CITIES, SCAN_CSV = (FRESH, FRESH_CSV) if FRESH_MODE else (globals()["CITIES"], globals()["SCAN_CSV"])
    split = assign_splits()
    old = {}
    if SCAN_CSV.exists():
        old = {r["city"]: r for r in csv.DictReader(open(SCAN_CSV, encoding="utf-8"))}
    rows = []
    for name, lon, lat, reg in CITIES:
        if only and name not in only:
            if name in old:
                rows.append(old[name])
            continue
        print(f"   {name} ...", flush=True)
        for attempt in range(3):
            try:
                lon2, lat2, w0, w1 = least_water_center(lon, lat)
                if (lon2, lat2) != (lon, lat):
                    print(f"      .. moved centre to reduce water: {w0:.0%} -> {w1:.0%}", flush=True)
                res = scan_city(name, lon2, lat2)
                res["lon"], res["lat"] = lon2, lat2
                break
            except Exception as e:  # keep going, report
                res = dict(ok=0, reason=f"error: {str(e)[:80]}")
                if "timed out" not in str(e).lower():
                    break
        row = dict(city=name, region=reg, split=split[name], **{"lon": lon, "lat": lat, **res})
        rows.append(row)
        if res["ok"]:
            print(f"OK   {name:13s} {split[name]:4s} S2 {res['s2_date']} | ASC orbit {res['asc_orbit']}: {res['n_asc']} img "
                  f"(single {res['asc_single_dt']}d) | DESC orbit {res['desc_orbit']}: {res['n_desc']} img "
                  f"(single {res['desc_single_dt']}d) | water {res['water_frac']:.0%}")
        else:
            print(f"--   {name:13s} skipped: {res['reason']}")
    with open(SCAN_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    good = [r for r in rows if str(r["ok"]) == "1"]
    print(f"\n{len(good)} / {len(rows)} cities passed "
          f"(dev {sum(r['split'] == 'dev' for r in good)}, eval {sum(r['split'] == 'eval' for r in good)}) -> {SCAN_CSV}")


def square(s2_img, lon, lat, size_px):
    """exact square of size_px on the S2 10 m grid, centred on the city"""
    proj = s2_img.select("B4").projection().getInfo()
    crs, tr = proj["crs"], proj["transform"]
    cx, cy = ee.Geometry.Point(lon, lat).transform(crs, 1).coordinates().getInfo()
    half = size_px * 5
    x0 = tr[2] + round((cx - half - tr[2]) / 10) * 10
    y1 = tr[5] + round((cy + half - tr[5]) / 10) * 10
    rect = ee.Geometry.Rectangle([x0, y1 - size_px * 10, x0 + size_px * 10, y1], crs, False)
    return rect, crs, tr


def mean_db(col):
    lin = col.select(["VV", "VH"]).map(
        lambda im: ee.Image(10).pow(im.resample("bilinear").divide(10)).copyProperties(im))
    m = lin.mean().log10().multiply(10).rename(["VV", "VH"])
    return m.addBands(col.select("VV").count().rename("count").toFloat()).toFloat()


def export(only, local):
    src = FRESH_CSV if FRESH_MODE else SCAN_CSV
    rows = [r for r in csv.DictReader(open(src, encoding="utf-8")) if r["ok"] == "1"]
    if FRESH_MODE:
        rows = rows[:FRESH_MAX]
    if only:
        rows = [r for r in rows if r["city"] in only]
    started = set(STARTED.read_text(encoding="utf-8").split()) if STARTED.exists() else set()
    for r in rows:
        city, lon, lat = r["city"], float(r["lon"]), float(r["lat"])
        s2 = ee.Image("COPERNICUS/S2_HARMONIZED/" + r["s2_index"])
        rgb_box, crs, tr = square(s2, lon, lat, RGB_PX)
        sar_box, _, _ = square(s2, lon, lat, RGB_PX + 2 * MARGIN_PX)
        t = ee.Date(r["s2_date"])
        base = (ee.ImageCollection("COPERNICUS/S1_GRD").filterBounds(sar_box).filterDate(t.advance(-MEAN_DAYS, "day"), t.advance(MEAN_DAYS + 1, "day"))
                .filter(ee.Filter.eq("instrumentMode", "IW"))
                .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
                .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
                .filter(ee.Filter.contains(leftField=".geo", rightValue=sar_box)))
        items = {
            "S2_RGB": (s2.select(["B4", "B3", "B2"]).toUint16(), rgb_box),
            "S1_ASC_single": (ee.Image("COPERNICUS/S1_GRD/" + r["asc_single"]).select(["VV", "VH"]).resample("bilinear").toFloat(), sar_box),
            "S1_DESC_single": (ee.Image("COPERNICUS/S1_GRD/" + r["desc_single"]).select(["VV", "VH"]).resample("bilinear").toFloat(), sar_box),
            "S1_ASC_mean": (mean_db(base.filter(ee.Filter.eq("orbitProperties_pass", "ASCENDING"))
                                    .filter(ee.Filter.eq("relativeOrbitNumber_start", int(r["asc_orbit"])))), sar_box),
            "S1_DESC_mean": (mean_db(base.filter(ee.Filter.eq("orbitProperties_pass", "DESCENDING"))
                                     .filter(ee.Filter.eq("relativeOrbitNumber_start", int(r["desc_orbit"])))), sar_box),
        }
        sd = items["S1_ASC_mean"][0].select("VV").reduceRegion(ee.Reducer.stdDev(), rgb_box, 30).get("VV").getInfo() or 0
        flag = "" if sd > 1 else "   !! flat SAR map, check"
        for tag, (img, box) in items.items():
            if FRESH_MODE and tag not in FRESH_TAGS:
                continue
            name = f"{city}__{tag}"
            if name not in started:
                ee.batch.Export.image.toDrive(image=img, description=name, folder=FRESH_FOLDER if FRESH_MODE else DRIVE_FOLDER, fileNamePrefix=name,
                                              region=box, crs=crs, crsTransform=tr, maxPixels=1e9).start()
                started.add(name)
                with open(STARTED, "a", encoding="utf-8") as f:
                    f.write(name + "\n")
            if local:
                d = OUT / city
                d.mkdir(parents=True, exist_ok=True)
                out = d / f"{tag}.tif"
                if not out.exists():
                    url = img.getDownloadURL({"region": box, "crs": crs, "crs_transform": tr, "format": "GEO_TIFF"})
                    urllib.request.urlretrieve(url, out)
        print(f"[{city}] export started (ASC mean VV std {sd:.1f} dB){flag}")
    print(f"\nDone: {len(rows)} cities, {len(rows) * (3 if FRESH_MODE else 5)} images. Drive folder '{FRESH_FOLDER if FRESH_MODE else DRIVE_FOLDER}' fills in the background "
          f"(see https://code.earthengine.google.com/tasks).")


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args or args[0] not in ("scan", "export"):
        print(__doc__)
        sys.exit(1)
    ee.Initialize(project=PROJECT_ID)
    local = "--local" in args
    FRESH_MODE = "--fresh" in args
    only = [a for a in args[1:] if not a.startswith("--")]
    scan(only) if args[0] == "scan" else export(only, local)
