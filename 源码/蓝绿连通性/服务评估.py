"""廊道服务人口测算：把"廊道画在哪"翻译成"服务了多少人"。

为什么需要这个模块
    连通性诊断（W3）只说"哪里流最集中"，规划者真正关心的是"这些廊道
    覆盖了谁"。把廊道缓冲到步行可达距离（500 m）再与人口叠加，就得到
    一个可比较、可排序的规模指标。它也是判断"廊道网络是否存在服务盲区"
    的唯一依据——有些高密度片区覆盖率为 0，正是靠这一步才暴露出来。

口径与陷阱
  1) 人口栅格是 GHSL 30 弧秒（约 927 m）重采样到 30 m 的，**逐像元绝对
     值不可信**。本项目已在 W1 按街道七普值做过缩放（保留像元间相对
     分布），所以"区内求和"可用，"单像元读数"不可用。本模块所有输出
     都是区域求和，不输出单像元值。
  2) 缓冲面积口径 vs 人口栅格口径会有系统差：缓冲区大量落在山体与水库，
     那里人口稀疏，用"街道平均密度 × 缓冲面积"会高估。本模块同时给出
     两种口径，用差值衡量人口分布的不均衡程度，主指标取人口栅格口径。
  3) 缓冲重叠：27 条廊道两两相邻，简单相加会把重叠区的人算两次。除总量
     外另算"专属服务人口"（只被这一条廊道覆盖的人），否则会得出"服务
     人口合计 200 万 > 全区 180 万"的荒谬结论。

依赖：numpy, rasterio, shapely

对外 API：
  mask_from_geoms(geoms, transform, shape, radius_m)   几何缓冲 → 布尔掩膜
  population_in(mask, pop)                             掩膜内人口求和
  by_street(mask, pop, street_grid, names, land)       按街道分解
  density_baseline(mask, pop, street_grid, names, ...) 口径 B（街道均密度）
  exclusive_service(geoms, transform, shape, pop, ...) 每条廊道的专属人口
"""

from __future__ import annotations

import numpy as np
from rasterio.features import rasterize


def mask_from_geoms(geoms, transform, shape: tuple[int, int],
                    radius_m: float = 500.0) -> np.ndarray:
    """把一组线/点几何按半径缓冲后栅格化为布尔掩膜。

    参数:
        geoms:    shapely 几何序列（LineString / Point / Polygon 均可）
        transform: 目标栅格仿射变换
        shape:    (行, 列)
        radius_m: 缓冲半径（米）。0 表示不缓冲，直接栅格化原几何。

    返回:
        bool 数组，True = 落在缓冲区内。

    说明:
        all_touched=False 是刻意的：默认取像元中心落在多边形内才算命中，
        这样面积统计与"像元数 × 像元面积"严格一致。用 all_touched=True
        会让边界像元被重复计入，面积虚高约 8%。
    """
    if radius_m > 0:
        geoms = [g.buffer(radius_m) for g in geoms]
    if not len(geoms):
        return np.zeros(shape, dtype=bool)
    out = rasterize([(g, 1) for g in geoms], out_shape=shape,
                    transform=transform, fill=0, dtype="uint8",
                    all_touched=False)
    return out.astype(bool)


def population_in(mask: np.ndarray, pop: np.ndarray) -> float:
    """掩膜内人口求和（人）。pop 中的 nodata 应为 0，栅格应已如此。"""
    return float(pop[mask].sum())


def by_street(mask: np.ndarray, pop: np.ndarray, street_grid: np.ndarray,
              names: dict[int, str], land: np.ndarray | None = None,
              pixel_area_m2: float = 900.0) -> dict[str, dict]:
    """把掩膜内的人口与面积按街道分解。

    参数:
        street_grid: 街道编码栅格（与 pop 同网格）
        names:       {编码: 街道名}
        land:        陆域掩膜；给了就只在陆域上统计面积（缓冲会伸进海面）

    返回:
        {街道名: {area_km2, pop, street_pop, share_pct}}
        share_pct = 该街道被覆盖人口 / 该街道总人口，是判断"覆盖是否均衡"
        的直接指标。
    """
    out: dict[str, dict] = {}
    for code, nm in sorted(names.items()):
        m = street_grid == code
        if land is not None:
            m &= land
        if not m.any():
            continue
        sel = mask & m
        sp = float(pop[m].sum())
        bp = float(pop[sel].sum())
        out[nm] = {
            "area_km2": round(float(sel.sum()) * pixel_area_m2 / 1e6, 2),
            "pop": round(bp),
            "street_pop": round(sp),
            "share_pct": round(bp / sp * 100, 1) if sp > 0 else 0.0,
        }
    return out


def density_baseline(mask: np.ndarray, pop: np.ndarray,
                     street_grid: np.ndarray, names: dict[int, str],
                     land: np.ndarray | None = None,
                     pixel_area_m2: float = 900.0) -> dict:
    """口径 B：用"街道平均人口密度 × 缓冲面积"估算覆盖人口。

    它假设人口在街道内均匀分布，因此：
      - 缓冲区落在山体/水库时**高估**（那里实际几乎无人）；
      - 缓冲区落在高密度小区时**低估**（那里远高于街道均值）。
    与人口栅格口径（口径 A）的差值，正好度量"缓冲区内人口分布有多不均衡"。
    本函数只用于稳健性检验，不作主指标。
    """
    res = {"by_street": {}, "total": 0.0}
    for code, nm in sorted(names.items()):
        m = street_grid == code
        if land is not None:
            m &= land
        if not m.any():
            continue
        a_street = float(m.sum()) * pixel_area_m2 / 1e6
        p_street = float(pop[m].sum())
        if a_street <= 0 or p_street <= 0:
            continue
        dens = p_street / a_street
        a_buf = float((mask & m).sum()) * pixel_area_m2 / 1e6
        est = a_buf * dens
        res["by_street"][nm] = {
            "buffer_km2": round(a_buf, 2),
            "density_per_km2": round(dens),
            "est_pop": round(est),
        }
        res["total"] += est
    res["total"] = round(res["total"])
    return res


def exclusive_service(geoms, transform, shape: tuple[int, int],
                      pop: np.ndarray, radius_m: float = 500.0,
                      pixel_area_m2: float = 900.0) -> list[dict]:
    """每条几何的"专属服务人口"：只被它自己覆盖的像元上的人口。

    为什么必须这么算：
        27 条廊道总长 130 km、缓冲半径 500 m，缓冲带互相重叠严重。把每
        条的覆盖人口直接相加会得到远超全区人口的总和。专属人口把重叠区
        剔除，剩下的是"没有这条廊道、这些人就没有 500 m 可达绿地"的部分，
        才是可以归因到单条廊道的服务量。

    参数:
        geoms: 与 mask_from_geoms 相同

    返回:
        [{index, own_km2, own_pop, excl_km2, excl_pop, overlap_ratio}, ...]
        overlap_ratio = 1 - excl_km2 / own_km2，用于说明该条廊道与其他
        廊道的重合程度（越高说明它是网络中的"并联冗余"而非"唯一通道"）。
    """
    n = len(geoms)
    if n == 0:
        return []
    masks = [mask_from_geoms([g], transform, shape, radius_m) for g in geoms]
    # count[i] = 第 i 个像元被几条廊道覆盖；==1 即专属
    count = np.zeros(shape, dtype=np.uint8)
    for m in masks:
        count += m.astype(np.uint8)

    out = []
    for i, m in enumerate(masks):
        own = m
        excl = m & (count == 1)
        out.append({
            "index": i,
            "own_km2": round(float(own.sum()) * pixel_area_m2 / 1e6, 2),
            "own_pop": round(float(pop[own].sum())),
            "excl_km2": round(float(excl.sum()) * pixel_area_m2 / 1e6, 2),
            "excl_pop": round(float(pop[excl].sum())),
            "overlap_ratio": round(1.0 - excl.sum() / max(own.sum(), 1), 3),
        })
    return out
