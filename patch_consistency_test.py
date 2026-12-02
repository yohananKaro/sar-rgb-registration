"""
patch_consistency_test.py
Same idea as consistency_test.py, but WITHOUT averaging over the scene:
every single patch is scored on its own.

For each city: shift the RGB by a known random s, measure each patch before (m0) and after (ms),
error = (ms - m0) - (-s)   [the method reports -1 * applied shift].
Reports CE90 per patch size, for all patches and for the most confident half
(a real tool may refuse low-confidence patches).

Output: data/quicklook/patch_consistency_results.csv
"""
import os, sys, glob, csv, warnings
import numpy as np, cv2, tifffile
warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "data", "raw")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "data", "quicklook")
PATCH_SIZES = [64, 128, 256]   # px (x10 m)
N_SHIFTS = 5
MAX_SHIFT = 2.0
PIXEL_M = 10.0
SIGN = -1                       # measured = SIGN * applied shift (found in consistency_test.py)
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


def measure_patches(gray, dS, valid, T):
    dO = cfog(stretch(np.log1p(np.maximum(gray, 0))))
    out = []
    for y in range(0, gray.shape[0] - T, T):
        for x in range(0, gray.shape[1] - T, T):
            if valid[y:y + T, x:x + T].mean() < 0.95: continue
            out.append((y, x, *match(dO[y:y + T, x:x + T], dS[y:y + T, x:x + T])))
    return out


def shift_img(img, dx, dy):
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)


def main():
    rows = []
    for f in sorted(glob.glob(os.path.join(RAW, "*_S2_RGB.tif"))):
        city = os.path.basename(f).replace("_S2_RGB.tif", "")
        gray = load(f).mean(-1); vv = load(f.replace("S2_RGB", "S1_SAR"))[..., 0]
        valid = np.isfinite(vv) & (gray > 0)
        vvf = np.where(np.isfinite(vv), vv, np.nanmedian(vv)).astype(np.float32)
        dS = cfog(stretch(cv2.medianBlur(vvf, 5)))
        shifts = [rng.uniform(-MAX_SHIFT, MAX_SHIFT, 2) for _ in range(N_SHIFTS)]
        for T in PATCH_SIZES:
            base = {(y, x): (dx, dy) for y, x, dx, dy, _ in measure_patches(shift_img(gray, 0, 0), dS, valid, T)}
            for s in shifts:
                for y, x, dx, dy, conf in measure_patches(shift_img(gray, s[0], s[1]), dS, valid, T):
                    if (y, x) not in base: continue
                    ex = (dx - base[(y, x)][0]) - SIGN * s[0]
                    ey = (dy - base[(y, x)][1]) - SIGN * s[1]
                    rows.append([city, T, y, x, s[0], s[1], conf, np.hypot(ex, ey) * PIXEL_M])
        print(f"{city}: done", flush=True)

    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "patch_consistency_results.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["city", "patch_px", "y", "x", "true_dx_px", "true_dy_px", "confidence", "error_m"])
        for r in rows: w.writerow([r[0], r[1], r[2], r[3], *np.round(r[4:], 3)])

    data = np.array([[r[1], r[6], r[7]] for r in rows])
    print(f"\n{'patch':>12} {'n':>6} {'CE90 all':>9} {'CE90 top50%conf':>16} {'median top50%':>14}")
    for T in PATCH_SIZES:
        d = data[data[:, 0] == T]; top = d[d[:, 1] >= np.median(d[:, 1])]
        print(f"{T:>4}px={T*10/1000:.2f}km {len(d):>6} {np.percentile(d[:, 2], 90):8.1f}m "
              f"{np.percentile(top[:, 2], 90):15.1f}m {np.median(top[:, 2]):13.1f}m")

    cities = sorted(set(r[0] for r in rows))
    print(f"\nCE90 per city, 128px patches, top 50% confidence:")
    for c in cities:
        e = np.array([[r[6], r[7]] for r in rows if r[0] == c and r[1] == 128])
        t = e[e[:, 0] >= np.median(e[:, 0])]
        print(f"  {c:<12} {np.percentile(t[:, 1], 90):5.1f}m")


if __name__ == "__main__":
    main()
