"""土地覆盖 → 绿地前景掩膜：分类重编码、碎斑剔除、形态学清理。

职责边界：只处理"哪些像元是生态空间"，不涉及格局分析与连通性计算。
输入是分类栅格，输出是布尔掩膜；类值语义由配置给出。

依赖：numpy, scipy.ndimage

对外 API：
  class_mask(landcover, class_ids)          按类值取子集
  remove_small_patches(mask, min_m2, res_m) 剔除小于阈值的孤岛
  fill_holes(mask, max_m2, res_m)           填补小于阈值的水面/裸地小孔
  green_mask(landcover, green_classes, res_m, min_m2)  一步得到绿地前景掩膜
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

_EIGHT = np.ones((3, 3), dtype=bool)


def class_mask(landcover: np.ndarray, class_ids: list[int]) -> np.ndarray:
    """返回土地覆盖栅格中属于指定类值集合的布尔掩膜。"""
    return np.isin(landcover, class_ids)


def remove_small_patches(mask: np.ndarray, min_m2: float, res_m: float) -> np.ndarray:
    """删除面积小于 min_m2 的前景连通域。

    GIS 制图中"最小上图面积"的对应做法。不剔除会产生大量单像元噪声，
    这些噪声在 MSPA 中会全部被识别为 Islet，污染核心斑块统计。
    """
    if not mask.any():
        return mask
    min_pix = max(1, int(round(min_m2 / (res_m * res_m))))
    lbl, n = ndi.label(mask, structure=_EIGHT)
    if n == 0:
        return mask
    sizes = ndi.sum(mask, lbl, index=np.arange(1, n + 1))
    keep = np.zeros(n + 1, dtype=bool)
    keep[1:] = sizes >= min_pix
    return keep[lbl]


def fill_holes(mask: np.ndarray, max_m2: float, res_m: float) -> np.ndarray:
    """填补前景内部面积小于 max_m2 的孔洞。

    绿地图斑内部常有水面、裸地形成的小孔（WorldCover 单独分成 80/60 类），
    这些孔会让 MSPA 把它们判成 Perforation，进而把一个大核心错误地
    切碎。只填小孔，大面积水体（如湖泊、海湾）保留不动。
    """
    filled = ndi.binary_fill_holes(mask)
    holes = filled & ~mask
    if not holes.any():
        return mask

    max_pix = max(1, int(round(max_m2 / (res_m * res_m))))
    lbl, n = ndi.label(holes, structure=_EIGHT)
    if n == 0:
        return mask
    sizes = ndi.sum(holes, lbl, index=np.arange(1, n + 1))
    small = np.zeros(n + 1, dtype=bool)
    small[1:] = sizes < max_pix
    return mask | small[lbl]


def green_mask(landcover: np.ndarray, green_classes: list[int], res_m: float,
               min_m2: float, fill_factor: float = 10.0) -> np.ndarray:
    """由分类栅格生成绿地前景掩膜。

    两步清理的顺序有讲究：先填小孔再剔碎斑。反序的话，一个小孔可能
    把本来完整的绿地切成两块，其中一块小于阈值被删掉，造成不可逆损失。

    参数:
        landcover:     分类栅格（类值体系由调用方给定）
        green_classes: 计入前景的类值列表
        res_m:         像元大小（米）
        min_m2:        碎斑剔除阈值（平方米）
        fill_factor:   填孔上限 = min_m2 × fill_factor
    """
    mask = class_mask(landcover, green_classes)
    mask = fill_holes(mask, max_m2=min_m2 * fill_factor, res_m=res_m)
    mask = remove_small_patches(mask, min_m2=min_m2, res_m=res_m)
    return mask


def summarize_classes(landcover: np.ndarray, res_m: float,
                      class_names: dict[int, str]) -> list[dict]:
    """统计各类的像元数与面积，供日志与报告表格使用。"""
    names = class_names
    vals, counts = np.unique(landcover, return_counts=True)
    rows = []
    for v, c in zip(vals.tolist(), counts.tolist()):
        if v == 0:
            continue  # 研究区外
        rows.append({
            "class": v,
            "name": names.get(v, "unknown"),
            "pixels": c,
            "area_ha": c * res_m * res_m / 10000.0,
        })
    rows.sort(key=lambda r: -r["area_ha"])
    return rows
