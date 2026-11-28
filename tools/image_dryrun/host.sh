#!/usr/bin/env bash
# Host and image facts quoted in docs/IMAGE_DRYRUN.md.
set -uo pipefail
IMAGE=${RC_IMAGE:-ghcr.io/lucasucal/rc-policy@sha256:2f1c2229eb45fd94bba7bdaf0bee623246d96f2664f24396ff41adc872842f99}
KIT=${1:-}
run() { [ -n "${_ran:-}" ] && echo; _ran=1; echo "\$ $*"; "$@" 2>&1; }
run uname -m
run nproc
run free -g
run docker version --format '{{.Server.Version}}'
run nvidia-smi -L
run docker image inspect "$IMAGE" --format '{{.Architecture}} {{.Size}} user={{.Config.User}} entrypoint={{json .Config.Entrypoint}}'
run docker image inspect "$IMAGE" --format '{{range .Config.Env}}{{println .}}{{end}}'
[ -n "$KIT" ] && run git -C "$KIT" log -1 --format='%H %s'
[ -n "$KIT" ] && run python3 -c "import json,sys; r=json.load(open(sys.argv[1])); print(json.dumps({k: r[k] for k in (\"release_id\", \"image\")}, indent=1))" "$KIT/runtime/release.json"
