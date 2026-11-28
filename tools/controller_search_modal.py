"""Modal entrypoints for the controller benchmark."""

import json
from pathlib import Path

import modal

from tools.controller_search import HOLDOUT_SEED_START, KIT_ENGINE, REPO, compare_configs, evaluate_episode, run_search

app = modal.App("rc-controller-search")
image = (modal.Image.debian_slim(python_version="3.12").apt_install("libgl1")
         .pip_install("mujoco==4.0.1", "numpy", "pillow")
         .env({"RC_KIT_ENGINE": "/opt/practice", "PYTHONPATH": "/root", "OPENBLAS_NUM_THREADS": "1",
               "OMP_NUM_THREADS": "1", "MUJOCO_GL": "disable"}))
if (KIT_ENGINE / "rc_engine").is_dir():
    if (KIT_ENGINE / "pyproject.toml").is_file():
        image = image.pip_install_from_pyproject(str(KIT_ENGINE / "pyproject.toml"))
    image = image.add_local_dir(KIT_ENGINE / "rc_engine", "/opt/practice/rc_engine",
                                ignore=["**/__pycache__/**", "**/*.pyc"])
for directory in ("policy", "expert", "tools", "tasks"):
    image = image.add_local_dir(REPO / directory, f"/root/{directory}", ignore=["**/__pycache__/**", "**/*.pyc"])


@app.function(image=image, cpu=1.0, memory=4096, max_containers=100, timeout=300, include_source=False)
def remote_episode(task: str, seed: int, candidate: str, overrides: dict, profile: str, noise_scale: float) -> dict:
    return evaluate_episode(task, seed, candidate, overrides, profile, noise_scale)


@app.local_entrypoint()
def main(tasks: str = "all", variation_profile: str = "eval", noise_scale: float = 1.0, count: int = 24,
         tune_seeds: int = 6, holdout_seeds: int = 24, output: str = "",
         holdout_seed_start: int = HOLDOUT_SEED_START) -> None:
    run_search(remote_episode.starmap, tasks, variation_profile, noise_scale, count, tune_seeds, holdout_seeds, output,
               holdout_seed_start=holdout_seed_start)


@app.local_entrypoint()
def compare(configs: str, tasks: str = "all", seed_start: int = HOLDOUT_SEED_START, seed_count: int = 24,
            conditions: str = "eval-noisy", output: str = "") -> None:
    compare_configs(remote_episode.starmap, json.loads(Path(configs).read_text()), tasks,
                    seed_start, seed_count, conditions, output)
