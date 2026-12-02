# Where exactly is this image?
### Correcting Sentinel-2 geolocation with Sentinel-1 SAR and a learned template matcher

![blink test: misplaced (left) vs corrected (right)](assets/blink_before_after.gif)

Give the tool a small **Sentinel-2 RGB patch** (128 x 128 px = 1.28 km) and the **Sentinel-1 SAR** map of the area.
It finds the patch inside the radar map and returns how many metres the RGB is off, so its georeference can be corrected.
SAR (terrain-corrected Sentinel-1 GRD, both orbit directions) is the ground truth.

**[Open the showcase notebook (NB7)](colab/SARRGB_NB7_showcase.ipynb)**: every result, figure and GIF, with explanations.

## Results

CE90 = 90% of the (confident half of) patches are within this error. Both orbit directions, mean SAR,
with a **known random shift added** to every patch (the honest test, see below).

| Patch size | Test set | Classical (CFOG + NCC) | **Learned matcher** |
|---|---|---|---|
| 128 px (1.28 km) | 22 held-out cities | 5.9 m | **4.1 m** |
| 128 px (1.28 km) | 3 brand-new cities (new dates, never seen) | 5.6 m | **3.0 m** |
| 256 px (2.56 km) | 22 held-out cities | 3.3 m | **3.2 m** |
| 256 px (2.56 km) | 3 brand-new cities | 3.4 m | **2.6 m** |

On the brand-new cities, **76% of single 128 px patches land within 3 m** (classical: 44%).
A real GeoTIFF whose georeference was broken by 58 m is repaired to 2.4 m by `register_scene()`.

![headline results](assets/02_headline_results.png)
![every patch](assets/03_error_cdf.png)

## How it works

The classical skeleton is kept: describe both images, correlate at every offset, take the peak.
What is learned is **what to compare**: two CNN encoders (the MINIMA-LoFTR ResNet-FPN backbone, fine-tuned, without its transformer)
map the RGB patch and the SAR window to 32-d unit features. A dense FFT cross-correlation gives a 17 x 17 score map (+-80 m),
and a sub-pixel peak gives the shift plus a confidence. Trained with cross-entropy against the true offset, under random known shifts.

![architecture](assets/09_architecture.png)
![search](assets/search_animation.gif)

## The honest test (the most important lesson)

The true Sentinel-2 offset is usually only a few metres, so a model that always answers "no shift" looks excellent.
Off-the-shelf MINIMA did exactly that: 5 m without a shift, **15.5 m** once a known shift was added.
Since then every evaluation moves each patch by a known random amount. An honest method gives the same error either way.
The learned matcher is shift-equivariant by construction (convolutions + correlation, no absolute position), and passes.

![synthetic shift test](assets/08_synthetic_shift_test.png)

## Repository

| Path | What |
|---|---|
| `colab/SARRGB_NB7_showcase.ipynb` | **Start here.** Results, GIFs, the journey, how it works, and the `register_scene()` / `register_patch()` tool |
| `colab/SARRGB_NB1..NB6_*.ipynb` | The experiments in order: zero-shot matchers, orbit-based truth, small-patch-in-large-map, preprocessing, fine-tuning MINIMA, the learned matcher (NB6, training) |
| `build_dataset_v3.py` | Data: picks cities/dates by quality in Google Earth Engine and exports aligned RGB + SAR GeoTIFFs |
| `METHODS_CLASSICAL.md` | The classical baseline, every parameter |
| `PROJECT_LOG.md` | The full research log, including every failure (Hebrew) |
| `*.py` | Early analysis scripts (v1/v2 data, bias between orbits, consistency tests) |
| `model/`, `results/`, `sample_data/` | Trained weights, evaluation tables, and 3 sample cities to run NB7 |
| `assets/` | Figures and GIFs |

## Run it

Everything needed is in this repository:
* `model/best_v3_learnedcfog_B_minima.pt`: the trained learned matcher (24 MB)
* `results/`: the evaluation table of the 22 held-out cities and the SAR reference per city
* `sample_data/sar_rgb_fresh/`: 9 GeoTIFFs of 3 brand-new cities (Beer Sheva, Lyon, Ankara): RGB + ascending/descending mean SAR

1. Copy them to your Google Drive, inside one project folder: the `.pt` file and the two `.csv` files into `MyDrive/sar-rgb-registration/sar_rgb_results/`, the 9 GeoTIFFs into `MyDrive/sar-rgb-registration/sar_rgb_fresh/`. (To use another location, change `ROOT` in the setup cell.)
2. Open `colab/SARRGB_NB7_showcase.ipynb` in Colab, choose a T4 GPU, Run all (about 10 minutes).

**Your own city:** add it to the `FRESH` list in `build_dataset_v3.py`, run `python build_dataset_v3.py scan --fresh` and
`python build_dataset_v3.py export --fresh` (needs a free Earth Engine account), then re-run NB7.

## Data

Sentinel-2 L1C (`COPERNICUS/S2_HARMONIZED`, B4/B3/B2), s2cloudless, and Sentinel-1 GRD (`COPERNICUS/S1_GRD`, VV, dB) from Google Earth Engine.
43 study cities chosen by quality (cloud-free, both orbit directions, one relative orbit per direction, mean of ~20 SAR passes),
split by city: 17 training, 4 validation, 22 test, plus 3 brand-new test cities. RGB only, no near-infrared.

## Limitations

* The reference is SAR (project definition), measured per city by the classical method on 256 px patches with both orbits: about 1-2 m of noise.
* Translation only, within +-80 m.
* Best with both orbit directions. With one orbit the learned matcher still wins clearly (6.3 vs 10.0 m at 128 px), but errors are larger.
* Large urban areas only. One training run (seed variability not yet measured).

## Credits

Contains modified Copernicus Sentinel data, processed in Google Earth Engine.
Pretrained backbone: [MINIMA](https://github.com/LSXI7/MINIMA) (via [vismatch](https://pypi.org/project/vismatch/)).
Classical descriptor after CFOG (Ye et al.).
