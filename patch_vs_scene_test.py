"""
patch_vs_scene_test.py
Per-patch ACCURACY estimate that also catches wrong matches.

The Sentinel-2 offset is (almost) constant over a 10 km scene, so the scene median is a
good stand-in for the truth. Every patch is compared with that consensus.
Unlike consistency tests, a patch that locks onto the wrong place is counted as an error here.

Reuses the functions from patch_consistency_test.py.
"""
import os, sys, glob
import numpy as np, cv2
sys.argv = sys.argv[:1] + sys.argv[1:]
from patch_consistency_test import load, stretch, cfog, measure_patches, RAW, OUT, PIXEL_M  # noqa
import csv

PATCH_SIZES = [128, 256]
res = {T: [] for T in PATCH_SIZES}
rows = []
for f in sorted(glob.glob(os.path.join(RAW, "*_S2_RGB.tif"))):
    gray = load(f).mean(-1); vv = load(f.replace("S2_RGB", "S1_SAR"))[..., 0]
    valid = np.isfinite(vv) & (gray > 0)
    vvf = np.where(np.isfinite(vv), vv, np.nanmedian(vv)).astype(np.float32)
    dS = cfog(stretch(cv2.medianBlur(vvf, 5)))
    city = os.path.basename(f).replace("_S2_RGB.tif", "")
    for T in PATCH_SIZES:
        m = measure_patches(gray, dS, valid, T)
        p = np.array([r[2:] for r in m])
        conf_ok = p[:, 2] >= np.median(p[:, 2])
        med = np.median(p[conf_ok, :2], axis=0)
        e = np.hypot(p[:, 0] - med[0], p[:, 1] - med[1]) * PIXEL_M
        res[T] += list(zip(e, conf_ok))
        for (y, x, dx, dy, c), err, ok in zip(m, e, conf_ok):
            rows.append([city, T, y, x, round(dx, 3), round(dy, 3), round(c, 4), bool(ok),
                         round(med[0], 3), round(med[1], 3), round(err, 2)])

for T, v in res.items():
    v = np.array(v, dtype=float); top = v[v[:, 1] == 1]
    print(f"{T}px ({T*10/1000:.2f} km): CE90 all {np.percentile(v[:, 0], 90):.1f} m | "
          f"CE90 top50% conf {np.percentile(top[:, 0], 90):.1f} m | median top50% {np.median(top[:, 0]):.1f} m")

os.makedirs(OUT, exist_ok=True)
with open(os.path.join(OUT, "patch_vs_scene_results.csv"), "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["city", "patch_px", "y", "x", "dx_px", "dy_px", "confidence", "top50",
                "scene_dx_px", "scene_dy_px", "error_m"])
    w.writerows(rows)
print("saved", os.path.join(OUT, "patch_vs_scene_results.csv"))
