"""方案层：廊道宽度分级、缓冲带落位、方案情景。

W5 的任务是把 W3 的"廊道轴线"和 W4 的"断点措施"合成一份可落地的方案：
轴线要变成有宽度的用地，断点要落到具体位置，并且说清"做了这些以后连通性
到多少"。本模块只提供几何与统计能力，不含任何项目常量（阈值、宽度档位
都在调用方脚本里给）。

为什么宽度用"电流等级"定档，而不是引文献阈值
    文献里的"廊道应宽 xx 米"多来自特定物种的扩散行为观测，换物种、换
    地区就不成立；本项目没有做物种调查，直接套用等于编造依据。改用一个
    本研究自己算得出来的量——累积电流等级——作为分档依据：电流越强的
    段落是越多源地对的必经之路，承担的功能越多，需要的宽度越大。这个
    逻辑内的自洽性是可验证的（弱电流段即使加宽，对 PC 也没有贡献）。
    宽度数值本身是**设计参数**，不是观测值，报告里必须这样标注。

为什么缓冲区用距离变换而不是 shapely.buffer
    廊道按等级切分后可达数千段，逐段 buffer 再 union 在数十至数百平方公里
    上要几十秒且容易产生自相交。改成：先把每档廊道栅格化成 1 像元宽的
    骨架，再用欧氏距离变换取 ≤ 半宽 的像元。一次 EDT 即可，结果与矢量
    buffer 在 30 m 网格上的差异 < 1 像元，且面积可直接由像元数算出。

依赖：numpy, scipy, shapely, rasterio

对外 API：
  tier_of_class(cls, tiers)       电流等级 → 档位序号
  segment_line(line, cls, transform, tiers)   按电流等级切分折线
  segments_length(segments)       各档长度汇总
  skeleton(segments_by_tier, shape, transform)  各档骨架栅格
  band(seg_masks, transform, half_width_m, extra_m)  距离变换生成带宽掩膜
  mask_to_polygon(mask, transform)  掩膜 → 多边形（供出图平滑）
  landcover_mix(mask, lc, names, pixel_area_m2)  带内用地构成（公顷）
"""

from __future__ import annotations

import numpy as np
from rasterio.features import shapes as _shapes
from rasterio.transform import Affine
from scipy import ndimage as ndi
from shapely.geometry import shape as _shape
from shapely.ops import unary_union



def tier_of_class(cls: int, tiers: list[tuple[str, int, float, float]]) -> int:
    """电流等级 → 档位下标（0 最宽）。tiers 按电流下界降序，取第一个满足的。"""
    for i, (_, lo, _, _) in enumerate(tiers):
        if cls >= lo:
            return i
    return len(tiers) - 1


def _lookup(grid: np.ndarray, transform: Affine, x: float, y: float) -> int:
    """按投影坐标取像元值；越界返回 0。"""
    h, w = grid.shape
    c = int(np.floor((x - transform.c) / transform.a))
    r = int(np.floor((y - transform.f) / transform.e))
    if 0 <= r < h and 0 <= c < w:
        return int(grid[r, c])
    return 0


def segment_line(line, cls: np.ndarray, transform: Affine,
                 tiers: list[tuple[str, int, float, float]],
                 min_len_m: float = 60.0) -> list[dict]:
    """把一条廊道折线按沿途的电流等级切成若干段。

    取**相邻两点的中点**去查等级，而不是端点：端点恰在等级边界上的概率
    不低，用中点更接近该小段的主导等级。

    min_len_m 会把过短的碎段并入前一段，避免一条廊道被切成上千个
    20 m 小段（图上会变成断续色带，统计也失去意义）。
    """
    coords = np.asarray(line.coords, dtype=float)
    if len(coords) < 2:
        return []
    mids = (coords[:-1] + coords[1:]) / 2.0
    tp = [tier_of_class(_lookup(cls, transform, mx, my), tiers)
          for mx, my in mids]

    out: list[dict] = []
    start = 0
    for i in range(1, len(tp) + 1):
        if i == len(tp) or tp[i] != tp[start]:
            sub = coords[start:i + 1]
            seg_len = float(np.sum(np.hypot(*np.diff(sub, axis=0).T)))
            if out and seg_len < min_len_m:
                # 碎段并入前一段：把它的坐标接上去，等级沿用前一段
                prev = out[-1]
                prev["coords"] = np.vstack([prev["coords"], sub[1:]])
                prev["length_m"] += seg_len
            else:
                out.append({"tier": tp[start], "coords": sub,
                            "length_m": seg_len})
            start = i
    return out


def chunk_segments(line, cls: np.ndarray, transform: Affine,
                   tiers: list[tuple[str, int, float, float]],
                   step_m: float = 1000.0, n_sample: int = 9) -> list[dict]:
    """沿弧长把廊道切成约 step_m 长的连续分段，每段按**平均电流等级**定档。

    为什么不用逐像元定档（segment_line）
        累积电流在廊道上高度斑块化：一段 300 m 的强电流过后可能立刻掉到
        弱电流。逐像元定档画出来是"断续的粗点 + 长细线"，读图的人会以为
        方案只改了几个点。但廊道是连续用地，宽度只能阶梯式变化，不能断。
        按等长分段后，带宽沿廊道连续、只在档位边界处变宽变窄。

    为什么用"段内平均"而不是"段内最大"
        用最大值会让任何一段只要蹭到一小段强电流就整段升为 200 m，
        27 条廊道里 78.7 km（61%）会变成主干，明显失真（试过）。平均
        相当于"按该段承担的流量水平"定宽，与"宽度与功能成正比"的逻辑一致。

    返回的各段首尾相接、覆盖整条廊道，因此带宽面天然连续。
    """
    L = float(line.length)
    if L <= 0:
        return []
    n = max(1, int(np.ceil(L / step_m)))
    out: list[dict] = []
    for i in range(n):
        a, b = i * L / n, (i + 1) * L / n
        pts = [line.interpolate(t) for t in np.linspace(a, b, n_sample)]
        vals = [_lookup(cls, transform, p.x, p.y) for p in pts]
        t = tier_of_class(int(round(float(np.mean(vals)))), tiers)
        out.append({"tier": t,
                    "coords": np.array([[p.x, p.y] for p in pts], dtype=float),
                    "length_m": b - a})
    return out


def segments_length(segments: list[dict]) -> dict[int, float]:
    """各档廊道长度（米）。"""
    out: dict[int, float] = {}
    for s in segments:
        out[s["tier"]] = out.get(s["tier"], 0.0) + s["length_m"]
    return out


def band_polygon(segments: list[dict], half_width_m: float,
                 extra_m: float = 0.0, clip=None):
    """由廊道分段生成带宽多边形（矢量缓冲）。

    为什么不用栅格距离变换算面积
        30 m 网格上，距骨架 15 m 与 44 m 都落在同一个像元环里，"50 m 宽"
        的带只能取 1 像元或 3 像元——实测按像元统计会把 50 m 方案算成
        327 ha，而真值是 649 ha，差一半。面积必须按矢量缓冲算；栅格只
        用于"哪些像元在带内"，不用于面积。
    """
    from shapely.geometry import LineString

    r = half_width_m + extra_m
    geoms = [LineString(s["coords"]).buffer(r, cap_style="flat",
                                            join_style="mitre")
             for s in segments if len(s["coords"]) >= 2]
    if not geoms:
        return None
    u = unary_union(geoms)
    if clip is not None:
        u = u.intersection(clip)
    return u


def polygon_to_mask(poly, transform: Affine, shape: tuple[int, int]) -> np.ndarray:
    """多边形 → 布尔掩膜（用于选像元，不用于算面积）。"""
    from rasterio.features import rasterize

    m = np.zeros(shape, dtype=bool)
    if poly is None or poly.is_empty:
        return m
    geoms = [g for g in getattr(poly, "geoms", [poly]) if g.geom_type == "Polygon"]
    if not geoms:
        return m
    m[:] = rasterize([(g, 1) for g in geoms], out_shape=shape,
                     transform=transform, fill=0, dtype="uint8").astype(bool)
    return m


def mask_to_polygon(mask: np.ndarray, transform: Affine, min_area_m2: float = 5000.0,
                    smooth: float = 45.0):
    """掩膜 → 圆角多边形。min_area_m2 以下的碎片丢弃，避免图面出现麻点。"""
    if not mask.any():
        return None
    geoms = [_shape(g) for g, _ in _shapes(mask.astype(np.uint8), mask=mask,
                                           transform=transform)]
    geoms = [g for g in geoms if g.area >= min_area_m2]
    if not geoms:
        return None
    poly = unary_union(geoms).buffer(0)
    if smooth > 0 and not poly.is_empty:
        r = float(smooth)
        poly = (poly.buffer(r, join_style="round", quad_segs=8)
                    .buffer(-0.75 * r, join_style="round", quad_segs=8))
    return poly


def landcover_mix(mask: np.ndarray, lc: np.ndarray, names: dict[int, str],
                  pixel_area_m2: float = 900.0) -> dict[str, float]:
    """带内用地构成（公顷，按分类栅格类值）。"""
    vals = lc[mask]
    if vals.size == 0:
        return {}
    uniq, cnt = np.unique(vals, return_counts=True)
    return {names.get(int(v), str(int(v))): round(float(c) * pixel_area_m2 / 1e4, 2)
            for v, c in zip(uniq, cnt)}


def reclaimable(mask: np.ndarray, lc: np.ndarray, built: list[int],
                barriers: np.ndarray) -> np.ndarray:
    """带内"可腾退"像元：现状为建成区/裸地，且不在道路断面上。

    道路单独由 W4 的结构物处理，这里排除，否则同一个位置会被算两次
    （既算腾退、又算架桥）。水体/绿地不动。
    """
    return mask & np.isin(lc, built) & (barriers <= 0)
