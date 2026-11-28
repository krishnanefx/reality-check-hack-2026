from dataclasses import replace

import numpy as np
import pytest

from policy.controller import DEFAULT_PARAMS, Expert
from policy.scene import PartSpec, PartState, SceneState
from tools import controller_search as search


def test_noise_is_reproducible_and_does_not_modify_truth():
    part = PartState("bolt", PartSpec("bolt_m16x50", "bolt"), np.ones(3), np.eye(3))
    scene = SceneState({"bolt": part}, {}, [], step=4)
    noise = search.PoseNoise("bolt_to_tray", 4, 1)
    a = noise.apply(scene).parts["bolt"]
    b = search.PoseNoise("bolt_to_tray", 4, 1).apply(scene).parts["bolt"]
    c = noise.apply(replace(scene, step=5)).parts["bolt"]
    np.testing.assert_array_equal(a.pos, b.pos)
    np.testing.assert_array_equal(a.R, b.R)
    np.testing.assert_allclose(a.R.T @ a.R, np.eye(3), atol=1e-14)
    assert not np.array_equal(a.pos, c.pos)
    np.testing.assert_array_equal(part.pos, np.ones(3))
    np.testing.assert_array_equal(part.R, np.eye(3))
    assert search.PoseNoise("bolt_to_tray", 4, 0).apply(scene) is scene


def test_washer_grasp_uses_per_episode_parameters():
    part = PartState("washer", PartSpec("washer_m33", "washer"), np.ones(3), np.eye(3))
    world = type("World", (), {"scene": SceneState({"washer": part}, {}, [])})()
    expert = Expert.__new__(Expert)
    expert.w = world
    expert.params = DEFAULT_PARAMS
    assert expert.grasp_for("washer", 0)[0][2] == 0.027
    expert.params = replace(DEFAULT_PARAMS, washer_grasp_z=0.030)
    assert expert.grasp_for("washer", 0)[0][2] == 0.030


@pytest.mark.parametrize(("options", "start"), [({}, 30), ({"holdout_seed_start": 6}, 6)])
def test_search_scores_winner_and_defaults_only_on_disjoint_holdout(monkeypatch, tmp_path, options, start):
    monkeypatch.setattr(search, "require_kit", lambda: None)
    output = tmp_path / "new" / "nested" / "report.json"
    seen = []

    def evaluate(jobs):
        assert output.parent.is_dir()
        for task, seed, name, _, _, _ in jobs:
            seen.append((seed, name))
            yield {"task": task, "seed": seed, "candidate": name, "finished": name == "candidate_01", "wall_s": 1}

    result = search.run_search(evaluate, "bolt_to_tray", "public", 1, 3, 2, 3, str(output), **options)
    assert output.is_file()
    assert result["winner"] == "candidate_01"
    assert result["recommend_update"]
    assert result["holdout_seeds"] == [start, start + 2]
    assert result["holdout_per_task"]["bolt_to_tray"]["paired_bootstrap_95"] == [1.0, 1.0]
    assert len(seen) == 12
    assert {row for row in seen if row[0] >= 2} == {
        (seed, name) for seed in range(start, start + 3) for name in ("default", "candidate_01")
    }


def test_search_rejects_holdout_overlap_before_evaluation(monkeypatch):
    monkeypatch.setattr(search, "require_kit", lambda: None)
    with pytest.raises(SystemExit, match="Holdout seed start"):
        search.run_search(None, "bolt_to_tray", "public", 1, 3, 6, 24, "", holdout_seed_start=5)
