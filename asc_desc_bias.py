"""
asc_desc_bias.py
Bias check: the SAME Sentinel-2 image is registered (classical method) against SAR from the
ASCENDING and from the DESCENDING orbit. Buildings 'lean' in opposite directions in the two
SAR images, so if the measured offsets differ, the difference is a bias of the measurement
(SAR geometry / layover), not of Sentinel-2.

Reads data/raw_v2/<city>/{S2_RGB,S1_ASC,S1_DESC}.tif ; writes data/quicklook/asc_desc_bias.csv
"""
import os, sys, glob, csv
import numpy as np, cv2
sys.argv = sys.argv[:1]
from patch_consistency_test import load, stretch, cfog, measure_patches, PIXEL_M  # noqa

HERE = os.path.dirname(os.path.abspath(__file__))
RAW2 = os.environ.get("RAW2", os.path.join(HERE, "data", "raw_v2"))
OUT = os.environ.get("OUT", os.path.join(HERE, "data", "quicklook"))
T = 128


def scene_offset(gray, sar_path):
    vv = load(sar_path)[..., 0]
    H = min(gray.shape[0], vv.shape[0]); W = min(gray.shape[1], vv.shape[1])
    g, vv = gray[:H, :W], vv[:H, :W]
    valid = np.isfinite(vv) & (g > 0)
    vvf = np.where(np.isfinite(vv), vv, np.nanmedian(vv)).astype(np.float32)
    dS = cfog(stretch(cv2.medianBlur(vvf, 5)))
    p = np.array([r[2:] for r in measure_patches(g, dS, valid, T)])
    ok = p[:, 2] >= np.median(p[:, 2])
    med = np.median(p[ok, :2], axis=0)
    # bootstrap the scene median to get its own uncertainty
    rng = np.random.default_rng(0); q = p[ok, :2]
    boots = np.array([np.median(q[rng.integers(0, len(q), len(q))], axis=0) for _ in range(200)])
    sd = np.sqrt((boots.std(0) ** 2).sum())
    return med, sd, int(ok.sum())


rows = []
for d in sorted(glob.glob(os.path.join(RAW2, "*"))):
    city = os.path.basename(d)
    paths = {k: os.path.join(d, f"{k}.tif") for k in ["S2_RGB", "S1_ASC", "S1_DESC"]}
    if not all(os.path.exists(p) for p in paths.values()): continue
    if os.path.getsize(paths["S2_RGB"]) < 1e6:
        print(f"{city}: S2 file looks broken ({os.path.getsize(paths['S2_RGB'])} bytes) - skipped"); continue
    gray = load(paths["S2_RGB"]).mean(-1)
    a, sa, na = scene_offset(gray, paths["S1_ASC"])
    b, sb, nb = scene_offset(gray, paths["S1_DESC"])
    diff = np.hypot(*(a - b)) * PIXEL_M
    noise = np.hypot(sa, sb) * PIXEL_M
    rows.append([city, *np.round(a * PIXEL_M, 2), *np.round(b * PIXEL_M, 2), round(diff, 2), round(noise, 2)])
    print(f"{city:<12} ASC ({a[0]*10:+6.1f},{a[1]*10:+6.1f}) m  DESC ({b[0]*10:+6.1f},{b[1]*10:+6.1f}) m  "
          f"|diff| {diff:5.1f} m  (noise ~{noise:.1f} m)", flush=True)

os.makedirs(OUT, exist_ok=True)
with open(os.path.join(OUT, "asc_desc_bias.csv"), "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["city", "asc_dx_m", "asc_dy_m", "desc_dx_m", "desc_dy_m", "diff_m", "bootstrap_noise_m"])
    w.writerows(rows)
D = np.array([r[5] for r in rows]); N = np.array([r[6] for r in rows])
A = np.array([[r[1], r[2]] for r in rows]); B = np.array([[r[3], r[4]] for r in rows])
print(f"\n{len(rows)} cities | median |ASC-DESC| = {np.median(D):.1f} m | median noise = {np.median(N):.1f} m")
print(f"mean (ASC - DESC) vector: dx {np.mean(A[:,0]-B[:,0]):+.1f} m, dy {np.mean(A[:,1]-B[:,1]):+.1f} m")
