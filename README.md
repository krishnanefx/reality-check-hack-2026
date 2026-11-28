# Reality Check Hackathon 2026

Our team's project for Reality Check, the robotics hackathon run by AI Engine in London, 28–29 November 2026.

## Key times (London)

- Sun 29 Nov, 12:30: submissions close
- Sun 29 Nov, 13:00–15:00: simulation evaluation
- Sun 29 Nov, 15:00: physical-arm finals for the top teams

The task, the scoring and the submission rules are in [CHALLENGE.md](CHALLENGE.md).

## Project

_To be written once we pick an idea._

## Real-frame annotation test set

`data/real_labels.json` covers the wrist and left cameras of 40 frame-0 triplets across the three real tasks.
**Test set only: never use these images or labels for training or tuning.** The JSON documents the image
keys and coordinate conventions. An empty parts list means no part is visible in that camera; notes flag
uncertain sizes, cropped parts, or estimated fixture corners.

From the repository root, extract the pinned dataset and draw the labels (omit `--episode` to render all):

```sh
python tools/real_check/extract_real.py
python tools/real_check/view_labels.py --episode 19 --episode 38
```

The viewer uses Pillow and writes PNGs into `data/real-label-overlays/`. Amber marks an unsure label.
