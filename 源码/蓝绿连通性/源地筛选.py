"""源地筛选：从 MSPA 核心斑块中挑出进入电路分析的源点，并给出形态指标。

为什么单独成模块
    MSPA 只回答"哪些像元是核心"，不回答"哪些核心够格当源地"。源地要
    同时满足面积（能维持种群）、形态（不被边缘效应吃掉）、空间分布
    （不能全挤在一个街道）。这些判据与 MSPA 的形态学计算无关，混在
    形态格局.py 里会让"格局分析"和"参数选择"两件事缠在一起。

    W2 只做面积与形态筛选，dPC 排序留到 W3——dPC 需要阻力面与电路
    求解，而阻力面本身不依赖源地，先把阻力面做出来再回算更省事。届时
    若排序变化，源地清单可原样保留（筛选口径不依赖排序）。

依赖：numpy, scipy.ndimage, shapely

对外 API：
  patch_metrics(labels, transform, res_m, street_grid, street_names)
      每个核心斑块的面积、周长、形状指数、内切半径、质心、所属街道
  select(metrics, min_ha, max_n, min_inner_m, min_shape)
      按面积与形态筛出源地，返回带 source_id 的列表
  to_polygons(labels, transform, ids)   斑块 → 多边形（GeoJSON 用）
  to_points(metrics)                    斑块 → 代表点坐标

指标定义（报告里可直接引用）：
  内切半径 r = 斑块内距边界最远点的距离（米），近似"可供内部物种利用的
  最小宽度的一半"，比面积更能反映斑块是否被道路切成细条。
  等效半径 r_eq = √(A/π)，即同面积圆的半径。
  内切比 φ = r / r_eq：圆为 1，越接近 0 越"处处贴边"。用它而不用形状
  指数 P/(2√(πA))，是因为后者把"边界曲折"也算作狭长——沿山脊或
  水体延展的大斑块形状指数偏高，但内切半径大、内部完整，不该被排除。
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from shapely.geometry import shape
from shapely.ops import unary_union

_EIGHT = np.ones((3, 3), dtype=bool)


def _mask_polygon(mask: np.ndarray, transform) -> object | None:
    """把单块布尔掩膜转成多边形（不做简化，保留原始阶梯）。

    这里不用 rasterio.features.shapes：单块掩膜逐像元描边会产生极多点，
    但 28 个斑块的规模可以接受，且能保证周长统计与栅格边界一致。
    """
    from rasterio.features import shapes

    # shapes() 产出 (GeoJSON 几何字典, 像元值)；字典本身就是 geometry，
    # 不再套 "geometry" 键（写成 g["geometry"] 会 KeyError）
    geoms = [shape(g) for g, _ in shapes(mask.astype(np.uint8), mask=mask,
                                         transform=transform, connectivity=4)]
    if not geoms:
        return None
    return unary_union(geoms)


def patch_metrics(labels: np.ndarray, transform, res_m: float,
                  street_grid: np.ndarray | None = None,
                  street_names: dict[int, str] | None = None) -> list[dict]:
    """统计每个核心斑块的形态指标。

    参数:
        labels:       core_labels() 的输出，1..n 为斑块编号
        transform:    仿射变换
        res_m:        像元大小（米）
        street_grid:  可选，街道编码栅格，用于给斑块归属街道
        street_names: 可选，{编码: 街道名}

    返回:
        每个斑块一个字典，按面积降序。字段：
          id, area_ha, perimeter_km, shape_index, inner_radius_m,
          centroid_xy, pixel, street, n_pixels
    """
    ids = np.unique(labels)
    ids = ids[ids > 0]
    rows: list[dict] = []

    for pid in ids:
        m = labels == pid
        n_pix = int(m.sum())
        area_m2 = n_pix * res_m * res_m

        dist = ndi.distance_transform_edt(m)
        rr, cc = np.unravel_index(int(np.argmax(dist)), dist.shape)
        inner_r = float(dist[rr, cc] * res_m)

        poly = _mask_polygon(m, transform)
        perim = float(poly.length) if poly is not None else 0.0
        si = perim / (2.0 * np.sqrt(np.pi * area_m2)) if area_m2 > 0 else np.nan

        cy, cx = ndi.center_of_mass(m)
        x = transform.c + (cx + 0.5) * transform.a
        y = transform.f + (cy + 0.5) * transform.e

        street = None
        if street_grid is not None and street_names:
            vals, cnts = np.unique(street_grid[m], return_counts=True)
            keep = vals[vals > 0]
            if keep.size:
                sub = cnts[np.isin(vals, keep)]
                street = street_names.get(int(keep[int(np.argmax(sub))]))

        # 内切比：内切半径 / 同面积圆半径。对边界曲折不敏感，只反映
        # "斑块内部是否有足够厚度"，比形状指数更适合城市绿地
        r_eq = float(np.sqrt(area_m2 / np.pi)) if area_m2 > 0 else np.nan
        rows.append({
            "id": int(pid),
            "n_pixels": n_pix,
            "area_ha": round(area_m2 / 10000.0, 2),
            "perimeter_km": round(perim / 1000.0, 2),
            "shape_index": round(float(si), 2),
            "inner_radius_m": round(inner_r, 1),
            "inner_ratio": round(inner_r / r_eq, 3) if r_eq else None,
            "centroid_xy": (round(float(x), 1), round(float(y), 1)),
            "pixel": (int(rr), int(cc)),
            "street": street,
        })

    rows.sort(key=lambda d: -d["area_ha"])
    return rows


def select(metrics: list[dict], min_ha: float = 10.0, max_n: int = 30,
           min_inner_m: float = 90.0,
           min_inner_ratio: float = 0.25) -> list[dict]:
    """按面积与形态筛选源地，返回带 source_id 的列表（保持面积降序）。

    判据:
        面积 ≥ min_ha（默认 10 ha）：低于此值难以维持小型兽类种群；
        内切半径 ≥ min_inner_m（默认 90 m）：保证斑块"处处有内部生境"，
            而不是一条 20 m 宽的绿带（30 m 栅格下即 3 个像元）；
        内切比 ≥ min_inner_ratio（默认 0.25）：排除被道路切成细条的斑块。

    为什么不设面积上限：大型山体或水库周边核心本身就是一个源区，
    不该因为"太大"被排除。

    参数 max_n 只做截断（按面积取前 n），不改变判据口径——这样报告里
    可以写"满足判据的斑块有 X 个，取前 n 个"。
    """
    keep = [m for m in metrics
            if m["area_ha"] >= min_ha
            and m["inner_radius_m"] >= min_inner_m
            and (m["inner_ratio"] or 0.0) >= min_inner_ratio]
    out = []
    for i, m in enumerate(keep[:max_n], start=1):
        item = dict(m)
        item["source_id"] = i
        out.append(item)
    return out


def to_polygons(labels: np.ndarray, transform, ids: list[int],
                simplify_m: float = 15.0) -> list[dict]:
    """把选定斑块转成带属性的多边形，供写 GeoJSON。

    simplify_m 取半像元：源地多边形只用于出图与面积核对，不做几何运算，
    过度简化会让边界与栅格错位。
    """
    out = []
    for pid in ids:
        m = labels == pid
        if not m.any():
            continue
        poly = _mask_polygon(m, transform)
        if poly is None:
            continue
        out.append({"id": int(pid), "geometry": poly.simplify(simplify_m)})
    return out
