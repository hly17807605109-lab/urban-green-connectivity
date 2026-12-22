"""廊道、夹点/瓶颈、断点窗与宽度分档测试。"""

import numpy as np
from shapely.geometry import LineString

from 蓝绿连通性 import 廊道与断点 as corridor, 廊道宽度 as design


def test_classify_and_pinch_bottleneck():
    cur = np.array([[1, 2, 3, 4]], dtype=float)
    cls = corridor.classify(cur, [1.5, 2.5, 3.5])
    assert cls.tolist() == [[0, 1, 2, 3]]
    # 高电流 + 低阻 → 夹点；高电流 + 高阻 → 瓶颈
    c = np.array([[10.0, 10.0, 1.0, 1.0]])
    r = np.array([[1.0, 30.0, 1.0, 30.0]])
    pinch, bottle, info = corridor.pinch_and_bottleneck(
        c, r, cur_pct=50.0, res_low_pct=25.0, res_high_pct=75.0)
    assert pinch[0, 0] and not pinch[0, 1]
    assert bottle[0, 1] and not bottle[0, 0]
    assert info["n_hot"] == 2


def test_pick_windows_spacing():
    s = np.zeros((30, 30), dtype=float)
    s[5, 5] = 10.0
    s[6, 6] = 9.0       # 与 (5,5) 太近，应被抑制
    s[20, 20] = 8.0
    picks = corridor.pick_windows(s, n=5, min_dist_px=5)
    assert len(picks) == 2
    assert (5, 5) in picks and (20, 20) in picks


def test_bottleneck_score_is_product():
    c = np.array([[2.0, 0.0]])
    r = np.array([[3.0, 10.0]])
    out = corridor.bottleneck_score(c, r)
    assert np.allclose(out, [[6.0, 0.0]])


def test_design_tiers_and_bands():
    tiers = [("主干", 3, 100.0, 20.0), ("次干", 1, 50.0, 10.0), ("连接", 0, 20.0, 0.0)]
    assert design.tier_of_class(4, tiers) == 0
    assert design.tier_of_class(2, tiers) == 1
    assert design.tier_of_class(0, tiers) == 2
    line = LineString([(0, 500), (1000, 500)])
    cls = np.full((100, 100), 4, dtype=np.int16)
    from rasterio.transform import from_origin
    transform = from_origin(0, 1000, 10, 10)
    segs = design.chunk_segments(line, cls, transform, tiers, step_m=500.0)
    assert len(segs) == 2
    assert all(s["tier"] == 0 for s in segs)
    assert np.isclose(sum(s["length_m"] for s in segs), 1000.0)
    poly = design.band_polygon(segs, 50.0)
    assert np.isclose(poly.area, 1000.0 * 100.0, rtol=0.02)


def test_reclaimable_excludes_roads():
    mask = np.array([[True, True, True]])
    lc = np.array([[1, 2, 2]])
    built = [2]
    barriers = np.array([[0.0, 0.0, 0.5]])
    out = design.reclaimable(mask, lc, built, barriers)
    assert out.tolist() == [[False, True, False]]
