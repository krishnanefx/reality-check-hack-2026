import pytest


def test_leaning_bolt_lands_inside_tray():
    pytest.importorskip("rc_engine")
    from expert.scripted import Expert, make_env

    env = make_env("bolt_to_tray")
    env.render = False
    result = Expert(env).run(seed=0)
    assert result["success"], result
