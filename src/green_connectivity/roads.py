"""城市道路阻隔因子：把 OSM 道路网分级为生态阻隔强度，并栅格化为阻力因子。

在生态网络分析里，道路不是"一条线"，而是**具有宽度与强度差异的切割面**：
一条八车道快速路与一条登山小径对物种扩散的阻隔能力差两个数量级。因此
本模块不把道路二值化为"有/无"，而是给出连续强度：每个像元的取值等于
覆盖它的最高等级道路的强度，等级由 OSM 的 highway 标签映射。

与阻力面的关系：
  本模块只输出**归一化到 [0,1] 的强度因子**，不直接给欧姆值。最终阻力由
  resistance.combine() 以指数形式与其他因子合成，权重在 W3 由遗传算法反演。
  这样道路强度在反演中是一个可调参数，而不是提前钉死的常数。

方法的已知局限（必须写进报告）：
  1. 半幅宽度按道路等级取经验值，未使用实测路面宽度；OSM 的 lanes 字段
     缺失率高（本地数据 2141/19481 有值），不足以逐段计算。
  2. 立交、桥梁、隧道未单独处理：跨水的桥梁对陆地物种仍是阻隔，但桥下
     对水生生物是通道；本模块统一按路面处理，属保守做法。
  3. OSM 的道路完整性依赖志愿者贡献，建成区覆盖通常较好，但山间小径
     可能缺失，会低估山地内部的细碎切割。

依赖：numpy, shapely(>=2.0 向量化 buffer), rasterio, pyproj

对外 API：
  load_roads(path, crs, crs_geog)       GeoJSON 道路 → 投影坐标几何 + 属性
  classify(props, rules)                highway 标签 → (强度, 半幅宽度) 或 None
  clip_to(roads, polygon)               按研究区边界裁剪
  barrier_grid(roads, transform, shape, rules)  栅格化强度因子
  length_by_class(roads, rules)         分级道路长度统计（公里）
"""

from __future__ import annotations

import json
from collections import Counter

import numpy as np
import shapely
from pyproj import Transformer
from rasterio.features import rasterize
from shapely.geometry import shape


def _to_crs(geom, tr: Transformer):
    """把 shapely 几何重投影到目标坐标（shapely>=2.0 的向量化接口）。"""
    def _f(coords: np.ndarray) -> np.ndarray:
        xs, ys = tr.transform(coords[:, 0], coords[:, 1])
        out = coords.copy()
        out[:, 0] = xs
        out[:, 1] = ys
        return out

    return shapely.transform(geom, _f)


# ------------------------------------------------------------------ 读取
def load_roads(path: str, crs: str, crs_geog: str = "EPSG:4326") -> list[dict]:
    """读取 OSM 导出的 GeoJSON 道路，投影到工作坐标系。

    参数:
        path: GeoJSON 路径（Overpass Turbo / BBBike 导出的 FeatureCollection）
        crs:  目标投影

    返回:
        [{"geom": shapely 几何(投影坐标), "props": 原始属性, "highway": 标签}]

    说明:
        OSM 原始坐标为 WGS84（EPSG:4326）。导出文件里可能出现非道路要素
        （如 leisure=track 的跑道），本函数只保留含 highway 标签的要素。
    """
    with open(path, encoding="utf-8") as f:
        gj = json.load(f)

    tr = Transformer.from_crs(crs_geog, crs, always_xy=True)
    out: list[dict] = []
    for ft in gj.get("features", []):
        geom = ft.get("geometry")
        props = ft.get("properties") or {}
        hw = props.get("highway")
        if not geom or not hw:
            continue
        g = shape(geom)
        if g.is_empty:
            continue
        out.append({
            "geom": _to_crs(g, tr),
            "props": props,
            "highway": hw,
        })
    return out


def classify(props: dict, rules: dict) -> tuple[float, float] | None:
    """把 OSM 属性映射为 (阻隔强度, 半幅宽度 m)；不参与分析的道路返回 None。

    链接匝道（motorway_link 等）继承主路等级：匝道同样是硬质切割面，
    单独降级会低估立交片的阻隔。

    特殊车道叠加：
        lanes >= 6 且为主干及以上 → 强度上调 0.05，宽度 +4 m。
        这是对"同一等级道路实际断面差异"的粗略补偿。
    """
    hw = str(props.get("highway", ""))
    key = hw[:-5] if hw.endswith("_link") else hw
    rule = rules.get(key)
    if rule is None:
        return None

    strength = float(rule["strength"])
    half = float(rule["half_width_m"])
    lanes = props.get("lanes")
    try:
        n = int(str(lanes).split(";")[0])
    except (TypeError, ValueError):
        n = 0
    if n >= 6 and strength >= 0.5:
        strength = min(1.0, strength + 0.05)
        half += 4.0
    return strength, half


def clip_to(roads: list[dict], polygon) -> list[dict]:
    """按研究区边界裁剪：先按相交粗筛，再求交，减少后续 buffer 规模。

    相交粗筛用 shapely 向量化判断；求交后为空的要素直接丢弃。
    """
    if not roads:
        return []
    geoms = np.array([r["geom"] for r in roads], dtype=object)
    keep = shapely.intersects(geoms, polygon)
    out = []
    for r, k in zip(roads, keep):
        if not k:
            continue
        g = r["geom"].intersection(polygon)
        if g.is_empty:
            continue
        out.append({**r, "geom": g})
    return out


# ------------------------------------------------------------------ 栅格化
def barrier_grid(roads: list[dict], transform, shape_: tuple[int, int],
                 rules: dict, dtype=np.float32) -> np.ndarray:
    """把道路网栅格化为 [0,1] 阻隔强度因子。

    做法:
        1. 按等级分组，同类道路合并为一个（多）面；
        2. 按强度**升序**逐级栅格化，后写覆盖前写，实现"取最大值"叠加；
           升序是关键——若降序，弱道路会覆盖强道路，快速路会被支路稀释。
        3. 缓冲用半幅宽度，使一条 30 m 半宽的快速路实际占据约 2 个像元
           （30 m 网格下），避免单像元细线在重采样后断裂。

    参数:
        transform: 目标网格仿射变换（投影坐标）
        shape_:    (height, width)

    返回:
        float32 数组，0 表示无道路覆盖。
    """
    dst = np.zeros(shape_, dtype=dtype)
    if not roads:
        return dst

    groups: dict[tuple[float, float], list] = {}
    for r in roads:
        rule = classify(r["props"], rules)
        if rule is None:
            continue
        groups.setdefault(rule, []).append(r["geom"])

    for (strength, half_width), geoms in sorted(groups.items(), key=lambda kv: kv[0][0]):
        if not geoms:
            continue
        buf = shapely.buffer(shapely.union_all(geoms), half_width)
        if buf.is_empty:
            continue
        mask = rasterize(
            [(buf, 1)],
            out_shape=shape_,
            transform=transform,
            fill=0,
            dtype="uint8",
        ).astype(bool)
        dst[mask] = strength
    return dst


def length_by_class(roads: list[dict], rules: dict) -> list[dict]:
    """统计各等级道路的长度（公里）与条数，用于报告中的数据说明表。

    投影坐标下 geom.length 即为米。
    """
    acc: dict[str, dict] = {}
    for r in roads:
        rule = classify(r["props"], rules)
        key = str(r["props"].get("highway", ""))
        base = key[:-5] if key.endswith("_link") else key
        row = acc.setdefault(base, {
            "highway": base,
            "count": 0,
            "km": 0.0,
            "strength": None if rule is None else rule[0],
            "half_width_m": None if rule is None else rule[1],
        })
        row["count"] += 1
        row["km"] += float(r["geom"].length) / 1000.0
    return sorted(acc.values(), key=lambda d: -d["km"])


def coverage_stats(grid: np.ndarray, valid_mask: np.ndarray | None = None) -> dict:
    """统计阻隔因子的分级占比，作为"道路切割强度"的量化描述。"""
    v = grid[valid_mask] if valid_mask is not None else grid.ravel()
    total = int(v.size)
    if total == 0:
        return {}
    bins = [(0.0, 0.0), (0.0, 0.06), (0.06, 0.35), (0.35, 0.7), (0.7, 1.01)]
    names = ["无道路", "微弱(步行/小径)", "低(支路)", "中(次干)", "高(主/快速路)"]
    out = {}
    for (lo, hi), name in zip(bins, names):
        if lo == hi:
            n = int((v == 0).sum())
        else:
            n = int(((v > lo) & (v <= hi)).sum())
        out[name] = round(n / total * 100, 2)
    return out


def counter_raw(roads: list[dict]) -> Counter:
    """原始 highway 标签计数，用于核对分类表是否覆盖了数据中出现的所有类。"""
    return Counter(r["highway"] for r in roads)
