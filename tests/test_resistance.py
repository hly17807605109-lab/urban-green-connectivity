"""阻力面合成与道路因子测试。"""

import numpy as np

from green_connectivity import resistance as rs
from green_connectivity import roads


def test_from_landcover_lookup():
    lc = np.array([[1, 2], [3, 0]], dtype=np.int32)
    table = {"forest": 1.0, "built": 100.0, "water": 50.0}
    names = {1: "forest", 2: "built", 3: "unknown"}
    out = rs.from_landcover(lc, table, names)
    assert out[0, 0] == 1.0
    assert out[0, 1] == 100.0
    assert out[1, 0] == 100.0          # 未列出的类取表内最大值
    assert out[1, 1] == 0.0            # 研究区外


def test_combine_is_exponential_and_valid_mask():
    f = {"a": np.array([[0.0, 1.0], [0.5, 0.0]], dtype=np.float32)}
    out = rs.combine(f, {"a": 2.0}, base=1.0,
                     valid=np.array([[True, True], [True, False]]))
    assert np.isclose(out[0, 0], 1.0)
    assert np.isclose(out[0, 1], np.exp(2.0))
    assert np.isclose(out[1, 0], np.exp(1.0))
    assert out[1, 1] == 0.0


def test_ratio_slope_density_factors():
    a = np.array([-1.0, 0.2, 0.5, 2.0], dtype=np.float32)
    out = rs.ratio_factor(a, 1.0)
    assert out.min() == 0.0 and out.max() == 1.0
    assert np.isclose(out[2], 0.5)
    sl = rs.slope_factor(np.array([0.0, 12.5, 25.0, 60.0]), 25.0)
    assert np.allclose(sl, [0.0, 0.5, 1.0, 1.0])
    d = rs.density_factor(np.array([0.0, 1.0, 10.0, 100.0]), pct=99.0)
    assert d[0] == 0.0 and 0 < d[1] < d[2] <= 1.0


def test_road_rules_and_barrier_grid():
    rules = {"primary": {"strength": 0.8, "half_width_m": 20.0}}
    assert roads.classify({"highway": "primary"}, rules) == (0.8, 20.0)
    assert roads.classify({"highway": "primary_link"}, rules) == (0.8, 20.0)
    assert roads.classify({"highway": "footway"}, rules) is None
    # 6 车道主干以上：强度 +0.05、半幅 +4 m
    s, h = roads.classify({"highway": "primary", "lanes": "8"}, rules)
    assert np.isclose(s, 0.85) and h == 24.0
