#!/usr/bin/env bash
# Runs checks.py inside the judged policy image, offline (--network none), CPU only.
#   tools/image_dryrun/run.sh /path/to/reality-check-perception-sample [extra docker args, e.g. --gpus all]
# The sample is `hf download Krishnan231/reality-check-perception-sample --repo-type dataset --local-dir DIR`.
set -euo pipefail
SAMPLE=$(cd "${1:?usage: run.sh SAMPLE_DIR [docker args]}" && pwd); shift
REPO=$(cd "$(dirname "$0")/../.." && pwd)
IMAGE=${RC_IMAGE:-ghcr.io/lucasucal/rc-policy@sha256:2f1c2229eb45fd94bba7bdaf0bee623246d96f2664f24396ff41adc872842f99}
docker run --rm --platform linux/amd64 --network none --entrypoint python3 "$@" \
  -v "$REPO":/repo:ro -v "$SAMPLE":/data/sample:ro -w /repo \
  "$IMAGE" tools/image_dryrun/checks.py --sample /data/sample
