"""情景模拟与服务评估的合成测试。"""

import numpy as np
from rasterio.transform import from_origin

from 蓝绿连通性 import 修复情景 as scenario, 服务评估 as service


def _toy():
    # 1 行 5 列：两端为源地，中间为可通行区
    R = np.ones((1, 5), dtype=float)
    S = np.zeros((1, 5), dtype=np.int32)
    S[0, 0] = 1
    S[0, 4] = 2
    return R, S


def test_group_and_apply_road():
    R, S = _toy()
    g = scenario.group_from_sources(R, S)
    assert g[0, 0] == 0 and g[0, 4] == 1
    assert len(np.unique(g[g >= 0])) == 2 + 3   # 2 个源地组 + 3 个自由像元
    bar = np.zeros_like(R)
    bar[0, 2] = 1.0
    R[0, 2] = 10.0
    transform = from_origin(0, 10, 10, 10)
    win = {"x": 25.0, "y": 5.0, "size_m": 10.0}
    r1 = scenario.apply_road(R, transform, [win], bar, floor=1.0)
    assert r1[0, 2] == 1.0
    assert R[0, 2] == 10.0             # 原数组不被修改
    r2 = scenario.apply_encroach(R, np.array([[True, False, False, False, False]]), 25.0)
    assert r2[0, 0] == 25.0


def test_evaluate_improves_after_repair():
    R, S = _toy()
    R[0, 2] = 10.0
    bar = np.zeros_like(R)
    bar[0, 2] = 1.0
    g = scenario.group_from_sources(R, S)
    ids = [1, 2]
    area = np.array([1.0, 1.0])
    base = scenario.evaluate(R, g, ids, area)
    r1 = scenario.apply_road(R, from_origin(0, 10, 10, 10),
                             [{"x": 25.0, "y": 5.0, "size_m": 10.0}], bar, floor=1.0)
    after = scenario.evaluate(r1, g, ids, area, scale=base["scale"],
                              high_thr=base["high_thr"])
    assert after["pc"] > base["pc"]
    assert after["n_connected"] >= base["n_connected"]


def test_service_masks_and_population():
    transform = from_origin(0, 100, 10, 10)
    shape = (10, 10)
    pop = np.ones(shape, dtype=float)
    mask = service.mask_from_geoms(
        [__import__("shapely.geometry", fromlist=["LineString"]).LineString([(0, 50), (100, 50)])],
        transform, shape, radius_m=20.0)
    assert mask.any()
    total = service.population_in(mask, pop)
    assert total == float(mask.sum())
    excl = service.exclusive_service(
        [__import__("shapely.geometry", fromlist=["LineString"]).LineString([(0, 50), (100, 50)])],
        transform, shape, pop, radius_m=20.0)
    assert len(excl) == 1 and excl[0]["own_pop"] > 0
