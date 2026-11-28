# Reality Check: simulator perception on the real cameras

**Recheck wrist calibration and fix fixture segmentation before trusting the fitted pose.**
On all published episode starts the wrist fit shifts the fixture by a median **−49.1 mm in world x**.
That shift persists on good fits, but the existing cyan threshold misses much of the fixture in bright
images. The left and right side corrections improve fixture overlap, but the right gripper still
projects noticeably high: do not treat the fixture-only solution as ground-truth extrinsics.

## Inputs and extraction

The published [real dataset, revision v3.0](https://huggingface.co/datasets/w3joe/reality-check-dataset/tree/v3.0)
now contains **90 episodes**, not the 93 described in the brief: the dataset card documents the
removal of three episodes and reindexing of the participant export. The scripts use the published
participant data at `39a058fa0a71ab0ae60dbdc14a83bab9e4964551`, not the excluded raw recordings.
From **22,410** source frames, frame 0 and every 20th frame yielded **1,164 triplets / 3,492 RGB JPEGs**
plus state and task metadata. The extracted cyan fixture appeared cyan, not yellow, in the RGB
spot check; a test also verifies that known red and blue video frames survive extraction in the
correct channels. Extraction reads the LeRobot v3 Parquet and video shards directly with
PyArrow/PyAV, decoding each video in presentation order.

**13 of 90** frame-0 states differ from `home_q` by more than **0.05 rad** on at least one joint
(median max-joint deviation **0.000134 rad**, p95 **0.272 rad**, max **0.584 rad**). All measurements
use each episode's actual frame-0 state, not the nominal home state.

The simulator input is the [team's calibrated arm and 300 labelled triplets](https://huggingface.co/datasets/Krishnan231/reality-check-perception-sample)
(`c411dfc9aff10633381ed6a183e12739e94682a3`). The arm download includes UR12e and 2F-140 BSD notices.
The renders include [SimReady Hardware](https://huggingface.co/datasets/projectsim/simready-hardware)
by projectsim ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), with the organisers'
contest fixture and wrist bracket. Images below are cropped or annotated. The real dataset card
does not specify a dataset license; the report does not redistribute the extracted dataset.

## Wrist: an x offset and a threshold failure

The analysis used MuJoCo FK and the actual recorded joints, the nominal fixture pose
(`x=0.594 m, y=0.009 m, yaw=−90°`), the policy's two-box silhouette and seat points,
and the unmodified `fit_fixture` and `cyan_mask`. Offsets below are fit minus nominal.

| Offset | Median | p25–p75 | p05–p95 | Min to max | Max absolute |
|---|---:|---:|---:|---:|---:|
| x (mm) | −49.08 | −55.75 to −47.34 | −107.28 to −42.93 | −142.75 to −29.08 | 142.75 |
| y (mm) | −2.83 | −6.03 to 5.42 | −18.21 to 12.36 | −38.97 to 32.22 | 38.97 |
| yaw (degrees) | 0.44 | −0.58 to 3.78 | −2.64 to 34.68 | −17.00 to 40.88 | 40.88 |

| Wrist full-frame cyan-mask IoU | Median | p25–p75 | p05–p95 | Min–max |
|---|---:|---:|---:|---:|
| Nominal fixture | 0.471 | 0.182–0.502 | 0.125–0.563 | 0.118–0.742 |
| Fitted fixture | 0.680 | 0.310–0.737 | 0.169–0.806 | 0.132–0.967 |

For the **53** fits with IoU ≥ **0.65**, median x remains **−48.15 mm** (p05–p95 **−51.19 to
−45.11 mm**). A poorly segmented fixture alone is unlikely to explain that persistent shift.
This comparison does not separate a robot/world-frame error from a wrist mount/intrinsics error or a
physical fixture position that differs from the nominal assumption. Low-IoU fits, especially when
the fixture is visibly pale, should not be used to infer a physical yaw shift.

In these overlays, yellow outlines the model silhouette, white dots mark projected seat centres,
and magenta marks the current policy's cyan pixels.

![Wrist episode 0 nominal and fitted](real_check/wrist_000.png)
![Wrist episode 85 nominal and fitted](real_check/wrist_085.png)

## Side cameras: fixture-only 6-DoF corrections

We fixed the fixture pose and intrinsics and fit an independent translation and rotation to each
camera. The objective was silhouette IoU with the pooled cyan masks in a fixed crop around the
fixture (to exclude unrelated cyan). Both the projected silhouette and the observed mask are
clipped to that crop for the fit. Full-frame IoU is also reported. Per-episode fits start from the
shared fit and use the same bounds, so their spread measures local sensitivity, not the full
uncertainty in camera pose. Rotation components are a world-axis rotation vector, not Euler
angles; `R_corrected = Exp(delta) @ R_nominal`.

| Camera | Shared translation x, y, z (mm) | Shared rotation vector x, y, z (degrees) | Rotation magnitude |
|---|---:|---:|---:|
| Left | −13.73, 11.32, −1.32 | −1.21, −0.23, 0.69 | 1.41° |
| Right | −36.98, 14.76, 6.92 | −1.28, −0.72, 1.02 | 1.79° |

| Camera / mask | Nominal median [p05, p95] | Shared median [p05, p95] | Independent fit median [p05, p95] |
|---|---:|---:|---:|
| Left cropped | 0.874 [0.801, 0.886] | 0.944 [0.879, 0.961] | 0.949 [0.910, 0.963] |
| Left full | 0.595 [0.453, 0.832] | 0.636 [0.486, 0.903] | — |
| Right cropped | 0.613 [0.153, 0.746] | 0.779 [0.169, 0.897] | 0.779 [0.172, 0.898] |
| Right full | 0.577 [0.140, 0.712] | 0.708 [0.154, 0.874] | — |

| Camera | Per-episode translation p05–p95, x / y / z (mm) | Per-episode rotation p05–p95, x / y / z (degrees) |
|---|---|---|
| Left | [−23.83, −6.46] / [8.76, 21.71] / [−4.43, 0.97] | [−1.62, −1.01] / [−0.54, −0.01] / [0.44, 1.06] |
| Right | [−38.25, −4.85] / [13.63, 19.01] / [0.80, 10.70] | [−1.41, −1.11] / [−0.85, −0.12] / [0.87, 1.15] |

The gripper links were projected from the arm model with recorded arm joints and the model's
default finger positions; the opening channel does not specify individual finger joint angles.
Only **2** left and **3** right start images had at least one projected gripper body origin in frame
before correction; after correction the counts were **2** left and **4** right. A sparse cross-check compares projected pad mesh centres
to manually marked visible pad centres; left/right below refer to the pad names. Neither check
was used to fit the side cameras.

| Camera / episode | Nominal pad errors, left / right (px) | Corrected pad errors, left / right (px) |
|---|---:|---:|
| Left / 60 | 10.5 / 20.8 | 8.2 / 7.6 |
| Right / 79 | 29.6 / 29.2 | 15.0 / 14.8 |

The right fit improves overlap and the pad check but remains vertically off. Validate the extrinsics
against independent landmarks or a target seen in both side cameras. Small silhouette residuals
alone do not identify the true physical pose when mask coverage, lens distortion or fixture
placement is uncertain.

![Left nominal and shared fixture overlay](real_check/left_median.png)
![Right nominal and shared fixture overlay](real_check/right_median.png)
![Left gripper FK, green projection and white observation](real_check/left_gripper.png)
![Right gripper FK, green projection and white observation](real_check/right_gripper.png)

## Real cyan PLA: hue holds, saturation does not

The current policy uses OpenCV HSV with `80 ≤ H ≤ 105, S ≥ 90, V ≥ 60`.
Independently marked fixture-interior patches from starts 0 and 85 include exposed and shaded
surfaces. The entries below are per-channel p05–p95; H uses OpenCV's 0–179 scale.

| Camera | Patch pixels | Hue | Saturation | Value | Current mask coverage, ep. 0 / 85 | Ep. 85 coverage without S threshold |
|---|---:|---:|---:|---:|---:|---:|
| Wrist | 6,040 | 91–99 | 22–222 | 227–243 | 69.4% / 3.6% | 97.4% |
| Left | 9,290 | 96–99 | 108–173 | 156–235 | 100.0% / 99.9% | 100.0% |
| Right | 2,074 | 87–100 | 62–147 | 220–253 | 100.0% / 9.0% | 100.0% |

The pale fixture pixels are bright enough and mostly in the correct hue band. On these patches,
the wrist and right lose most of episode 85 specifically to the saturation gate. For a separate
calibration set, start with the observed hue and value bands above and test saturation floors
around the measured lower tail (**22 wrist, 62 right**); the left did not need relaxation in the
patch check. These are material statistics, **not** a validated replacement threshold: lowering
the saturation gate can also admit reflections, background and parts. Use a fixture search region
or a geometric prior to protect precision, and validate on separate captures.

## Appearance gap

The full-image rows compare **1,164 real vs. 300 sim** frames per camera at the same resolution
and nominal JPEG quality. They are aggregate, unpaired distributions: lighting, room, task and
camera pose all contribute to the differences. Here Y is OpenCV 8-bit luma; brightness spread is
the within-frame Y standard deviation and contrast is the within-frame Y p95 minus p05.

| Camera / domain | Y mean: median [p05, p95] | Y SD: median [p05, p95] | Contrast: median [p05, p95] |
|---|---:|---:|---:|
| Wrist / sim | 89.3 [64.7, 114.6] | 42.2 [25.0, 60.6] | 164.5 [73.0, 195.0] |
| Wrist / real | 117.8 [108.8, 125.3] | 44.5 [39.0, 51.3] | 152.0 [128.0, 174.9] |
| Left / sim | 77.6 [58.1, 98.5] | 38.2 [26.7, 42.9] | 114.0 [71.0, 134.1] |
| Left / real | 103.9 [93.9, 111.2] | 62.5 [57.9, 66.8] | 199.0 [176.0, 212.0] |
| Right / sim | 80.5 [66.2, 103.4] | 31.9 [26.8, 43.1] | 106.0 [68.0, 151.0] |
| Right / real | 108.2 [100.0, 114.8] | 55.7 [50.8, 62.2] | 188.0 [176.0, 203.0] |

| Camera / domain | Mean RGB ratios R/G / B/G | Laplacian variance: median [p05, p95] | Noise proxy (8-bit): median [p05, p95] | Blockiness ratio: median [p05, p95] |
|---|---:|---:|---:|---:|
| Wrist / sim | 0.952 / 0.939 | 793 [403, 1178] | 0.247 [0, 0.741] | 1.084 [1.039, 1.142] |
| Wrist / real | 0.940 / 1.045 | 966 [394, 1707] | 0.494 [0.247, 0.494] | 1.188 [1.120, 1.276] |
| Left / sim | 0.914 / 0.987 | 570 [384, 1034] | 0 [0, 0.247] | 1.093 [1.021, 1.160] |
| Left / real | 0.909 / 0.963 | 1726 [1238, 2001] | 0.247 [0, 0.247] | 1.161 [1.114, 1.227] |
| Right / sim | 0.968 / 0.940 | 607 [367, 940] | 0.247 [0, 0.494] | 1.118 [1.074, 1.167] |
| Right / real | 0.974 / 0.992 | 1527 [1152, 1907] | 0.247 [0.247, 0.494] | 1.136 [1.106, 1.175] |

RGB ratios are a scene-colour / white-balance **proxy**, not calibrated camera gains. The noise
proxy is a normalized high-pass MAD on low-gradient pixels; textures, quantization and codecs
also contribute. Blockiness is the mean luma step on the JPEG grid divided by that off the grid.
The real stream was already H.264 before the q90 JPEG extraction, so its original noise
and codec settings cannot be recovered. Side cameras have **higher**, not lower, Laplacian variance
than these sim images; this mixes optical sharpness with scene edges and texture.

**HSV histograms.** Full-image histograms use every frame. Simulation fixture and part histograms
use instance segmentation; real object histograms use the manually checked fixture patches above
and a small sample of visible fastener interiors, not the policy's colour mask. Real part sample
sizes (frames / pixels) are **7 / 938** wrist, **2 / 270** left and **2 / 348** right. The table shows
Jensen–Shannon distances (0 means identical; larger means farther apart) between sim and real
H / S / V histograms, with whole distributions in `appearance.json`.

| Camera | Whole frame | Fixture | Parts |
|---|---|---|---|
| Wrist | 0.605 / 0.213 / 0.470 | 0.117 / 0.867 / 0.691 | 0.701 / 0.747 / 0.550 |
| Left | 0.296 / 0.444 / 0.307 | 0.182 / 0.758 / 0.452 | 0.960 / 0.511 / 0.497 |
| Right | 0.351 / 0.184 / 0.331 | 0.414 / 0.792 / 0.433 | 0.694 / 0.631 / 0.344 |

Median fixture saturation (sim → real) is **160 → 69** wrist, **180 → 130** left, and
**169 → 112** right. Part median saturation is **13 → 39**, **14 → 20.5**, and **13 → 33**,
respectively. Near-neutral parts have unstable hue, and the real part patches are too few for
per-class conclusions or a hue calibration. Prioritize lighting and desaturation of the fixture
over matching part hue or whole-room colours.

### Pilot augmentation ranges

Use these as candidate ranges for **sim-only training experiments**, not camera calibration or
verified detector gains. Preserve an unmodified view and test changes separately before stacking
them; brightness, contrast and gamma are not identifiable as independent camera effects here.
Brightness is an additive 8-bit offset; contrast is a multiplier around the image midpoint;
saturation is an HSV multiplier, hue is in conventional degrees, and gamma uses `output = input^γ`
on normalized intensities.

| Camera | Brightness | Contrast | Saturation | Hue shift | Gamma | Gaussian blur σ (px) | Gaussian noise σ (8-bit) | JPEG quality |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Wrist | 0 to +36.0 | 0.78–1.06× | 0.14–1.39× | −2° to +14° | 0.64–1.09 | 0–0.42 | 0–0.43 | 65–90 |
| Left | 0 to +33.6 | 1.00–1.86× | 0.60–1.00× | −4° to +2° | 0.94–1.41 | 0 | 0–0.25 | 80–90 |
| Right | 0 to +34.3 | 1.00–1.92× | 0.37–1.00× | −16° to +10° | 0.77–1.01 | 0 | 0–0.43 | 80–90 |

These bounds include the identity and use real percentiles relative to sim medians. Gamma matches
the normalized median between shadow and highlight percentiles. Blur and JPEG bounds come
from sweeps on a deterministic subset of renders, matching the real low sharpness tail and
blockiness percentiles respectively. The noise bound subtracts the sim proxy in quadrature from
the real p95. These last three are effective augmentation strengths, **not** estimates of optical
PSF, sensor noise, or real JPEG quality; don't add blur to side cameras based on these images.
At the upper JPEG-quality bound use the original q90 rather than recompressing it.

### Six sim/real examples

Sim starts are on the left, real starts on the right. Pairs are illustrative, not state-matched;
images are cropped to the work area. Statistics use the full images except where noted.

![Wrist sim/real pair 1](real_check/pair_wrist_1.png)
![Wrist sim/real pair 2](real_check/pair_wrist_2.png)
![Left sim/real pair 1](real_check/pair_left_1.png)
![Left sim/real pair 2](real_check/pair_left_2.png)
![Right sim/real pair 1](real_check/pair_right_1.png)
![Right sim/real pair 2](real_check/pair_right_2.png)

## Reproduce from the repository root

In a Python 3.12 environment:

```sh
python -m pip install mujoco==4.0.1 opencv-python numpy scipy pillow pyarrow av huggingface_hub
hf download Krishnan231/reality-check-perception-sample --repo-type dataset --revision c411dfc9aff10633381ed6a183e12739e94682a3 --local-dir data/sample
python -m tools.real_check.extract_real
python -m tools.real_check.geometry --arm data/sample/arm/arm.mjb
python -m tools.real_check.appearance --sim data/sample/sim_frames
python -m unittest tools.real_check.test_real_check
```

Pass `--local-only` to extraction to reuse previously downloaded LeRobot v3 shards. The analysis
commands write `data/real-check-geometry/geometry.json` (including per-episode fits and IoUs)
and `data/real-check-appearance/appearance.json` (full per-camera distributions and sweeps), plus
the local overlays. Downloads, extracted frames, and the arm binary are not part of this change.

**Not measured:** the three excluded demos, distortion/intrinsic parameters, a surveyed true
extrinsic solution, detector accuracy, and calibrated white balance, noise or codec settings.
The optional detector run was skipped because `policy/detector.py` was absent on `perception`.
