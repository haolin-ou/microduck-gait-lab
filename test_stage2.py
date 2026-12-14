from types import SimpleNamespace
from unittest.mock import patch

import lateral_finetune as runner

event = SimpleNamespace(interval_range_s=(3., 6.), params={"velocity_range": {"x": (-.3, .3), "y": (-.3, .3)}})
cfg = SimpleNamespace(events={"push_robot": event})
with patch.object(runner, "_apply_base_env", return_value=cfg):
    runner.apply_lateral_tracking(cfg, {})
    assert event.interval_range_s == (3., 6.)
    runner.apply_lateral_tracking(cfg, {"push_interval_s": [2., 4.]})
    assert event.interval_range_s == (2., 4.)
    assert event.params["velocity_range"]["y"] == (-.3, .3)
    try:
        runner.apply_lateral_tracking(cfg, {"push_interval_s": [4., 2.]})
    except ValueError:
        pass
    else:
        raise AssertionError("inverted interval accepted")
    runner.apply_lateral_tracking(cfg, {"push_speed_m_s": 0.4})
    assert event.params["velocity_range"] == {"x": (-.4, .4), "y": (-.4, .4)}
    for invalid in (0, -1, True, float("nan")):
        try:
            runner.apply_lateral_tracking(cfg, {"push_speed_m_s": invalid})
        except ValueError:
            continue
        raise AssertionError("invalid push speed accepted")
    twist = SimpleNamespace(rel_turn_in_place_envs=0.15)
    cfg.commands = {"twist": twist}
    runner.apply_lateral_tracking(cfg, {})
    assert twist.rel_turn_in_place_envs == 0.15
    runner.apply_lateral_tracking(cfg, {"turn_fraction": 0.35})
    assert twist.rel_turn_in_place_envs == 0.35
    for invalid in (-0.01, 1.01, True, float("nan")):
        try:
            runner.apply_lateral_tracking(cfg, {"turn_fraction": invalid})
        except ValueError:
            continue
        raise AssertionError("invalid turn fraction accepted")
print("stage 2 push schedule passed")
