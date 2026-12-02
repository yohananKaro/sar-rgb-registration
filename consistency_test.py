"""
consistency_test.py
Measures the real accuracy (CE90) of the classical baseline WITHOUT knowing the true RGB-SAR offset.

Idea: the unknown real offset r cancels out.
  m0 = measure(RGB, SAR)                 -> r (+ error)
  ms = measure(RGB shifted by s, SAR)    -> r + s (+ error)
  ms - m0 should equal s exactly. Whatever is left over is the method's error.

Output: data/quicklook/consistency_results.csv + CE90/CE95 printed per city and overall.
Requires: numpy, opencv-python, tifffile
"""
import os, sys, glob, csv, warnings
import numpy as np, cv2, tifffile
warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "data", "raw")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "data", "quicklook")
N_SHIFTS = 10          # synthetic shifts per city
MAX_SHIFT = 2.0        # px  (= 20 m)
PIXEL_M = 10.0
rng = np.random.default_rng(0)


def load(f):
    with tifffile.TiffFile(f) as t:
        return t.asarray().astype(np.float32)


def stretch(a, lo=2, hi=98):
    m = np.isfinite(a); p1, p2 = np.percentile(a[m], [lo, hi])
    b = np.clip((a - p1) / (p2 - p1 + 1e-9), 0, 1); b[~m] = 0
    return b.astype(np.float32)


def cfog(img, nbins=9, sigma=1.5):
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy); ang = np.mod(np.arctan2(gy, gx), np.pi)
    ch = [cv2.GaussianBlur(np.maximum(0, np.cos(ang - k * np.pi / nbins)) ** 2 * mag, (0, 0), sigma)
          for k in range(nbins)]
    d = np.stack(ch, -1); return d / (np.linalg.norm(d, axis=-1, keepdims=True) + 1e-6)


def match(dA, dB, maxs=8):
    H, W, _ = dA.shape; t = dA[maxs:H - maxs, maxs:W - maxs]
    score = sum(cv2.matchTemplate(dB[..., c], t[..., c], cv2.TM_CCOEFF_NORMED) for c in range(dA.shape[2]))
    score /= dA.shape[2]
    iy, ix = np.unravel_index(np.argmax(score), score.shape)
    def sub(v, i):
        if 0 < i < len(v) - 1:
            d = v[i - 1] - 2 * v[i] + v[i + 1]
            return i + (0.5 * (v[i - 1] - v[i + 1]) / d if d != 0 else 0)
        return float(i)
    return sub(score[iy, :], ix) - maxs, sub(score[:, ix], iy) - maxs, float(score.max())


def measure(gray, dS, valid, T=128, step=96):
    dO = cfog(stretch(np.log1p(np.maximum(gray, 0))))
    sh = []
    for y in range(0, gray.shape[0] - T, step):
        for x in range(0, gray.shape[1] - T, step):
            if valid[y:y + T, x:x + T].mean() < 0.95: continue
            sh.append(match(dO[y:y + T, x:x + T], dS[y:y + T, x:x + T]))
    sh = np.array(sh); good = sh[sh[:, 2] > np.percentile(sh[:, 2], 50)]
    return np.array([np.median(good[:, 0]), np.median(good[:, 1])])


def shift_img(img, dx, dy):
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)


rows = []
for f in sorted(glob.glob(os.path.join(RAW, "*_S2_RGB.tif"))):
    city = os.path.basename(f).replace("_S2_RGB.tif", "")
    gray = load(f).mean(-1); vv = load(f.replace("S2_RGB", "S1_SAR"))[..., 0]
    valid = np.isfinite(vv) & (gray > 0)
    vvf = np.where(np.isfinite(vv), vv, np.nanmedian(vv)).astype(np.float32)
    dS = cfog(stretch(cv2.medianBlur(vvf, 5)))
    m0 = measure(shift_img(gray, 0, 0), dS, valid)     # same resampling path as shifted ones
    for _ in range(N_SHIFTS):
        s = rng.uniform(-MAX_SHIFT, MAX_SHIFT, 2)
        ms = measure(shift_img(gray, s[0], s[1]), dS, valid)
        rows.append([city, *s, *(ms - m0)])
    print(f"{city}: done", flush=True)

R = np.array([r[1:] for r in rows], dtype=float)
# The method reports the offset with some sign convention; fit it (should be +1 or -1)
sign = np.sign(np.sum(R[:, 0] * R[:, 2]) + np.sum(R[:, 1] * R[:, 3]))
err = np.hypot(R[:, 2] - sign * R[:, 0], R[:, 3] - sign * R[:, 1]) * PIXEL_M

os.makedirs(OUT, exist_ok=True)
with open(os.path.join(OUT, "consistency_results.csv"), "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["city", "true_dx_px", "true_dy_px", "meas_dx_px", "meas_dy_px", "error_m"])
    for r, e in zip(rows, err): w.writerow([r[0], *np.round(r[1:], 3), round(e, 2)])

cities = [r[0] for r in rows]
print(f"\nsign convention: measured = {int(sign)} * applied shift")
print(f"{'city':<12} {'median_m':>8} {'CE90_m':>7}")
for c in dict.fromkeys(cities):
    e = err[[i for i, x in enumerate(cities) if x == c]]
    print(f"{c:<12} {np.median(e):8.2f} {np.percentile(e, 90):7.2f}")
print(f"\nALL: median {np.median(err):.2f} m | CE90 {np.percentile(err, 90):.2f} m | CE95 {np.percentile(err, 95):.2f} m")
