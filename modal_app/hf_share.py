"""Share recorded expert shards (rc-datasets volume, shards/<run>/<shard>, LeRobot v3) as a private HF dataset.

    modal deploy modal_app/hf_share.py
    # spawn share(run="v4", repo="HiPeople/rc-expert-sim") on the deployed app; `whoami()` checks access first
"""

import json
from pathlib import Path

import modal

image = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub[hf_transfer]==0.36.0")
volume = modal.Volume.from_name("rc-datasets", version=2)
hf_secret = modal.Secret.from_name("huggingface")
app = modal.App("rc-hf-share")

README = """---
license: other
tags: [robotics, lerobot, ur12e, reality-check]
---

# Reality Check expert demonstrations (new a4979fc engine)

Scripted-planner episodes recorded in the a4979fc pack engine (always-on protective stop), with the
safety-fixed expert (flange speed capped at 0.45 m/s, safety-box and J1/J3 guards): successful episodes
only, so none hits a protective stop. One LeRobot v3 dataset per shard: `<run>/<task>__<seeds>__<profile>[__n<noise>]`.

- `v4`: clean expert; `v5`: DART-noisy (OU noise 0.006 rad on the commanded target, recovery labels);
  `v6`: standing-bolt-in-tray tasks with the fixed stand-in-tray path.
- 20 Hz, cameras `images.wrist|left|right` 640x360 (the /act views), `state` = 6 joints + gripper.
- `action.target` = the engine's commanded joint target after the step (+ gripper); see each shard's
  `meta/info.json` for the full feature list. Tasks: the 2 public tasks + 33 variants (expert/planner/variants.py
  on branch isaac-flux-pipeline of krishnanefx/reality-check-hack-2026).
"""


@app.function(image=image, secrets=[hf_secret], timeout=600)
def whoami(org: str = "HiPeople", user: str = "") -> dict:
    from huggingface_hub import HfApi

    api = HfApi()
    me = api.whoami()
    out = {"user": me.get("name"), "orgs": [(o.get("name"), o.get("roleInOrg")) for o in me.get("orgs", [])]}
    try:
        members = [m.username for m in api.list_organization_members(org)]
        out["members_n"] = len(members)
        out["user_in_org"] = user in members if user else None
    except Exception as err:
        out["members_err"] = f"{type(err).__name__}: {err}"[:200]
    print(json.dumps(out), flush=True)
    return out


@app.function(image=image, secrets=[hf_secret], timeout=600)
def gate(repo: str, users: list) -> dict:
    """Public listing, files behind manual approval; `users` are approved now (HF user repos can't add collaborators
    to a private repo, so a gated repo is how one teammate gets access)."""
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
    api.update_repo_settings(repo, repo_type="dataset", gated="manual")
    api.update_repo_settings(repo, repo_type="dataset", private=False)
    granted = []
    for u in users:
        try:
            api.grant_access(repo, u, repo_type="dataset")
            granted.append(u)
        except Exception as err:
            granted.append(f"{u}: {type(err).__name__}: {err}"[:200])
    info = api.dataset_info(repo)
    res = {"repo": repo, "private": info.private, "gated": info.gated, "granted": granted}
    print(json.dumps(res), flush=True)
    return res


@app.function(image=image, secrets=[hf_secret], volumes={"/data": volume}, timeout=8 * 3600, cpu=4.0, memory=8192)
def share(run: str, repo: str, private: bool = True) -> dict:
    import os

    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    from huggingface_hub import HfApi

    api = HfApi()
    volume.reload()
    src = Path("/data/shards") / run
    done = sorted(p.name for p in src.iterdir() if (p / "meta" / "info.json").exists())
    api.create_repo(repo, repo_type="dataset", private=private, exist_ok=True)  # no-op if gate() made it
    api.upload_file(path_or_fileobj=README.encode(), path_in_repo="README.md", repo_id=repo, repo_type="dataset")
    staging = Path("/tmp/stage") / run
    staging.mkdir(parents=True, exist_ok=True)
    for name in done:  # only finished shards (a running datagen leaves partial ones)
        link = staging / name
        if not link.exists():
            link.symlink_to(src / name, target_is_directory=True)
    api.upload_large_folder(repo_id=repo, repo_type="dataset", folder_path=str(staging.parent),
                            allow_patterns=[f"{run}/**"], num_workers=8)
    sha = api.list_repo_commits(repo, repo_type="dataset")[0].commit_id
    res = {"repo": repo, "run": run, "shards": len(done), "sha": sha}
    print(json.dumps(res), flush=True)
    return res


@app.function(image=image, secrets=[hf_secret], timeout=20 * 3600, cpu=1.0)
def share_after(run: str, repo: str, call_id: str) -> dict:
    """Wait for a datagen FunctionCall (run_plan) to finish, then share its run (unattended)."""
    try:
        modal.FunctionCall.from_id(call_id).get(timeout=19 * 3600)
    except Exception as err:  # failed/cancelled: share whatever finished
        print(f"[share_after] {call_id} ended: {type(err).__name__}: {err}"[:300], flush=True)
    return share.remote(run=run, repo=repo, private=False)
