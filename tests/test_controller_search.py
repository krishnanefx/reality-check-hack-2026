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
    expert.freeze = False
    expert.params = DEFAULT_PARAMS
    assert expert.grasp_for("washer", 0)[0][2] == DEFAULT_PARAMS.washer_grasp_z
    expert.params = replace(DEFAULT_PARAMS, washer_grasp_z=0.030)
    assert expert.grasp_for("washer", 0)[0][2] == 0.030


@pytest.mark.parametrize(("options", "start"), [({}, 150), ({"holdout_seed_start": 6}, 6)])
def test_search_scores_winner_and_defaults_only_on_disjoint_holdout(monkeypatch, tmp_path, options, start):
    monkeypatch.setattr(search, "require_kit", lambda: None)
    output = tmp_path / "new" / "nested" / "report.json"
    seen = []

    def evaluate(jobs):
        assert output.parent.is_dir()
        for task, seed, name, _, _, _ in jobs:
            seen.append((seed, name))
            success = name == "candidate_01"
            yield {"task": task, "seed": seed, "candidate": name, "finished": success, "wall_s": 1,
                   "score": 80 if success else 10, "quality": 0.8 if success else 0,
                   "steps": 500 if success else 1200, "controller_s": 0.5}

    result = search.run_search(evaluate, "bolt_to_tray", "public", 1, 3, 2, 3, str(output), **options)
    assert output.is_file()
    assert result["winner"] == "candidate_01"
    assert result["recommend_update"]
    assert result["holdout_seeds"] == [start, start + 2]
    assert result["holdout_per_task"]["bolt_to_tray"]["paired_bootstrap_95"] == [1.0, 1.0]
    assert result["holdout"]["paired_metrics"]["score"] == {"delta": 70.0, "ci95": [70.0, 70.0]}
    assert result["holdout"]["winner"]["p95_steps"] == 500
    assert len(seen) == 12
    assert {row for row in seen if row[0] >= 2} == {
        (seed, name) for seed in range(start, start + 3) for name in ("default", "candidate_01")
    }


def test_search_recommends_higher_scoring_winner_with_tied_finish_counts(monkeypatch):
    monkeypatch.setattr(search, "require_kit", lambda: None)
    tasks = ("bolt_to_tray", "bolt_and_nut_to_fixture", "x_washer_on_hole")
    finishes = {"default": (3, 0, 0), "candidate_01": (0, 2, 1)}

    def evaluate(jobs):
        for task, seed, name, _, _, _ in jobs:
            success = seed >= 6 and tasks.index(task) < finishes[name][seed - 6]
            yield {"task": task, "seed": seed, "candidate": name, "finished": success, "wall_s": 1,
                   "score": 60 if name == "default" else 70, "quality": 0.8, "steps": 500, "controller_s": 0.5}

    result = search.run_search(evaluate, ",".join(tasks), "public", 1, 2, 1, 3, "", holdout_seed_start=6)
    holdout = result["holdout"]
    assert holdout["default"]["finished"] == holdout["winner"]["finished"] == 3
    assert result["recommend_update"]


def test_search_rejects_holdout_overlap_before_evaluation(monkeypatch):
    monkeypatch.setattr(search, "require_kit", lambda: None)
    with pytest.raises(SystemExit, match="Holdout seed start"):
        search.run_search(None, "bolt_to_tray", "public", 1, 3, 6, 24, "", holdout_seed_start=5)


def test_comparison_pairs_scores_within_each_condition(monkeypatch, tmp_path):
    monkeypatch.setattr(search, "require_kit", lambda: None)

    def evaluate(jobs):
        for task, seed, name, _, profile, noise in jobs:
            score = 80 + (0 if name == "baseline" else 2 if noise else -1)
            yield {"task": task, "seed": seed, "candidate": name, "profile": profile, "noise_scale": noise,
                   "finished": True, "score": score, "quality": 0.8, "steps": 500, "wall_s": 1, "controller_s": 0.5}

    result = search.compare_configs(evaluate, {"baseline": {}, "trial": {}}, "bolt_to_tray", 54, 2,
                                    "eval-noisy,public-clean", str(tmp_path / "runs" / "compare.json"))
    assert result["seeds"] == [54, 55]
    conditions = result["conditions"]
    assert conditions["eval-noisy"]["trial"]["overall"]["paired_metrics"]["score"]["ci95"] == [2, 2]
    assert conditions["public-clean"]["trial"]["per_task"]["bolt_to_tray"]["paired_metrics"]["score"]["delta"] == -1
