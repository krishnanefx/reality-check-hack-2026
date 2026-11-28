# Reality Check Hackathon 2026

Our team's project for Reality Check, the robotics hackathon run by AI Engine in London, 28–29 November 2026.

## Key times (London)

- Sun 29 Nov, 12:30: submissions close
- Sun 29 Nov, 13:00–15:00: simulation evaluation
- Sun 29 Nov, 15:00: physical-arm finals for the top teams

The task, the scoring and the submission rules are in [CHALLENGE.md](CHALLENGE.md).

## Project

_To be written once we pick an idea._

## Real-frame evaluation labels

`data/real_labels.json` covers the wrist and left cameras of 40 frame-0 triplets across the three real tasks.
**Evaluation only: never use these images or labels for training or tuning.** This is **not a held-out
test set** for configurations derived from [REAL_CHECK](docs/REAL_CHECK.md). Its geometry analysis used
all 90 episode starts, and the appearance statistics behind its augmentation suggestions used all
1,164 extracted triplets, including those same starts. No frame-0 triplet in v3.0 is outside both analyses.
Each labeled triplet records this overlap. Use independent captures to evaluate configurations informed by either analysis.

An empty parts list means no part is visible in that camera. Exclude parts with `ignore: true` from
scoring. `class_unsure` flags a tentative kit size; `extent_unsure` flags uncertain image coordinates.
The corresponding notes explain why. Fixture coordinates came from image pixels only, and the annotation
method is recorded per corner. The FK check compares these annotations with a separate projection; it does not generate them.
Corner IDs match the simulator's `fixture_keypoints` convention: 0 and 1 are on the tray side,
2 and 3 are on the far side, and each pair goes from negative to positive fixture-local y.

From the repository root, extract the pinned dataset and draw the labels (omit `--episode` to render all):

```sh
python -m pip install av pyarrow numpy pillow huggingface_hub
python tools/real_check/extract_real.py
python tools/real_check/view_labels.py --episode 19 --episode 38
```

The viewer uses Pillow and writes PNGs into `data/real-label-overlays/`. Amber marks uncertain labels; pink marks ignored parts.

To check the wrist corner IDs against FK, use Python 3.12 with the dependencies above:

```sh
python -m pip install mujoco==4.0.1 opencv-python scipy pytest
hf download Krishnan231/reality-check-perception-sample --repo-type dataset --revision c411dfc9aff10633381ed6a183e12739e94682a3 --local-dir data/sample arm/arm.mjb
python -m pytest -q -s tests/test_real_labels.py
```
