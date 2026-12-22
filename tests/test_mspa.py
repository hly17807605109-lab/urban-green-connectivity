"""MSPA 与源地筛选的合成数据测试。"""

import numpy as np

from green_connectivity import landcover as lc_mod
from green_connectivity import mspa, sources


def test_mspa_partition_preserves_foreground():
    """MSPA 是严格分割：各类面积之和等于前景像元数。"""
    fg = np.zeros((60, 60), dtype=bool)
    fg[10:40, 10:40] = True          # 大块核心
    fg[25:31, 25:31] = False         # 内部孔洞 → 穿孔
    fg[5:7, 45:47] = True            # 孤立小块（小于 3×3）→ 孤岛
    fg[45:50, 10:12] = True          # 细条
    # 两个核心之间搭一条细桥
    fg[20:22, 40:55] = True
    fg[20:40, 52:55] = True

    ms = mspa.run_mspa(fg, res_m=30.0, edge_width_m=30.0)
    assert ms.shape == fg.shape
    assert int((ms > 0).sum()) == int(fg.sum())
    assert (ms[fg] > 0).all()
    assert (ms[~fg] == 0).all()
    # 大块内部应出现核心
    assert (ms == mspa.CORE).any()
    # 内部孔洞周围应出现穿孔
    assert (ms == mspa.PERFORATION).any()
    # 孤立小块应判为孤岛
    assert (ms[5, 45] == mspa.ISLET)


def test_core_labels_and_select():
    fg = np.zeros((80, 80), dtype=bool)
    fg[5:35, 5:35] = True            # 大核心
    fg[50:62, 50:62] = True          # 小核心
    ms = mspa.run_mspa(fg, res_m=30.0, edge_width_m=30.0)
    labels, n = mspa.core_labels(ms, min_core_m2=30 * 30 * 4, res_m=30.0)
    assert n == 2
    from rasterio.transform import from_origin
    transform = from_origin(0, 80 * 30, 30, 30)
    rows = sources.patch_metrics(labels, transform, 30.0)
    assert len(rows) == 2
    assert rows[0]["centroid_xy"][0] > 0
    assert rows[0]["area_ha"] > rows[1]["area_ha"]
    assert rows[0]["inner_radius_m"] > 0
    picked = sources.select(rows, min_ha=10.0, max_n=10,
                            min_inner_m=30.0, min_inner_ratio=0.1)
    assert len(picked) >= 1
    assert [p["source_id"] for p in picked] == list(range(1, len(picked) + 1))


def test_green_mask_fills_holes_then_removes_specks():
    lc = np.zeros((30, 30), dtype=np.int32)
    lc[5:25, 5:25] = 10
    lc[15, 15] = 50                   # 小孔
    lc[1, 1] = 10                     # 单像元碎斑
    mask = lc_mod.green_mask(lc, [10], res_m=10.0, min_m2=300.0, fill_factor=10.0)
    assert mask[15, 15] == 1          # 小孔被填
    assert mask[1, 1] == 0            # 碎斑被剔除
    assert mask[10, 10] == 1
