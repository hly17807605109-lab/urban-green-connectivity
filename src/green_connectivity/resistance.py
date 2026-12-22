"""生态阻力面构建：把土地覆盖 / 不透水面 / 道路 / 坡度因子合成为阻力栅格。

阻力面是电路理论的核心输入，阻力值的相对大小直接决定电流走哪里。
本模块只负责"按给定权重合成"，不负责权重求解——权重反演（遗传算法）
在 W3 阶段单独实现，届时替换这里的经验权重即可。

依赖：numpy

对外 API：
  from_landcover(landcover, table, names)  单因子：土地覆盖 → 阻力面
  ratio_factor(array, cap)         已是比例的因子（不透水率）→ [0,1]
  slope_factor(slope_deg, cap_deg) 坡度 → [0,1]（>cap 视为 1）
  density_factor(values, pct)      密度（人口）→ [0,1]，对数拉伸
  min_max_normalize(array, mask)   因子归一化到 [0,1]
  combine(factors, weights)        多因子加权合成
  correlation(factors, mask)       因子间 Spearman 相关矩阵
"""

from __future__ import annotations

import numpy as np


def from_landcover(landcover: np.ndarray, resistance_table: dict[str, float],
                   class_names: dict[int, str],
                   default_name: str | None = None) -> np.ndarray:
    """按配置中的类值—阻力对应表给每个像元赋阻力值。

    水体宜给最高阻力而非置为不可通行（nodata）：电路理论中完全断开的
    区域会让电流绕行整幅图，产生虚假的"超长路径"；给出高但有限的阻力
    更符合实际——水体并非绝对不可穿越（桥梁、涵洞、涉水）。

    参数:
        resistance_table: 类别名 → 阻力（相对单位）
        class_names:      类值 → 类别名
        default_name:     未列入表中的类使用的档位（默认取表中最大值）
    """
    tab = resistance_table
    names = class_names
    default = tab[default_name] if default_name else max(tab.values())

    out = np.zeros(landcover.shape, dtype=np.float32)
    for code, name in names.items():
        sel = landcover == code
        if sel.any():
            out[sel] = tab.get(name, default)

    # 研究区外（0）保持 0，作为无效区
    out[landcover == 0] = 0.0
    return out


def ratio_factor(array: np.ndarray, cap: float = 1.0) -> np.ndarray:
    """把本身就是 0~1 比例的因子（不透水面率）截断到 [0,1]。

    不做 min-max 归一化：0.3 就该是 0.3 的阻力贡献。若按样本极值拉伸，
    "全市最硬的一块地"会被拉成 1，其他城市来跑同一套参数时就失去可比性。
    """
    return np.clip(array.astype(np.float32) / float(cap), 0.0, 1.0)


def slope_factor(slope_deg: np.ndarray, cap_deg: float = 25.0) -> np.ndarray:
    """坡度因子：>cap_deg 一律记为 1，之下线性。

    25° 是通行性研究里常用的分界——超过 25° 后多数陆生动物绕行，阻力
    再增大对路径选择已无影响，继续线性放大只会让山区阻力虚高、把电流
    全逼到平地。
    """
    return np.clip(slope_deg.astype(np.float32) / float(cap_deg), 0.0, 1.0)


def density_factor(values: np.ndarray, pct: float = 99.0,
                   mask: np.ndarray | None = None,
                   log: bool = True) -> np.ndarray:
    """密度型因子（人口）→ [0,1]。

    对数拉伸的理由：人口密度是重尾分布，线性归一化会让多数城区挤在
    低值区、等于没有区分度；log1p 之后，低值与高值的差距被压到同一量级。

    上限取 pct 分位而非 max：个别超高层小区的极值会把整幅压平。
    """
    v = values.astype(np.float32)
    ref = v[mask] if mask is not None else v[v > 0]
    hi = float(np.percentile(ref, pct)) if ref.size else 1.0
    if hi <= 0:
        return np.zeros_like(v, dtype=np.float32)
    x = np.log1p(np.maximum(v, 0.0)) if log else np.maximum(v, 0.0)
    xh = np.log1p(hi) if log else hi
    return np.clip(x / xh, 0.0, 1.0)


def correlation(factors: dict[str, np.ndarray],
                mask: np.ndarray | None = None,
                sample: int = 60000) -> tuple[list[str], np.ndarray]:
    """因子间 Spearman 相关矩阵，用于检查共线性。

    为什么用 Spearman 而非 Pearson：阻力因子多为偏态分布（道路大部分为 0、
    人口重尾），Pearson 会被极值主导。秩相关只关心排序一致性。

    为什么抽样：全域 18 万像元两两计算秩相关要几十秒，因子只有 4~5 个，
    6 万随机样本的相关系数标准误已小于 0.005，足够判断是否共线。

    返回 (因子名列表, 矩阵)，矩阵对称、对角为 1。
    """
    from scipy.stats import spearmanr

    keys = list(factors)
    n = len(keys)
    if n < 2:
        return keys, np.ones((n, n), dtype=np.float32)

    valid = np.ones(next(iter(factors.values())).shape, dtype=bool)
    if mask is not None:
        valid &= mask
    flat = valid.ravel()
    idx = np.flatnonzero(flat)
    rng = np.random.default_rng(0)
    if idx.size > sample:
        idx = rng.choice(idx, sample, replace=False)

    cols = {k: factors[k].ravel()[idx] for k in keys}
    mat = np.eye(n, dtype=np.float32)
    for i in range(n):
        for j in range(i + 1, n):
            r = float(spearmanr(cols[keys[i]], cols[keys[j]]).statistic)
            mat[i, j] = mat[j, i] = r
    return keys, mat


def min_max_normalize(array: np.ndarray, mask: np.ndarray | None = None
                      ) -> np.ndarray:
    """把因子线性归一化到 [0,1]，便于与其它因子加权。

    mask 指定参与统计的有效像元；无效区输出保持 0。
    """
    valid = mask if mask is not None else (array > 0)
    if not valid.any():
        return np.zeros_like(array, dtype=np.float32)
    v = array[valid]
    lo, hi = float(np.min(v)), float(np.max(v))
    out = np.zeros_like(array, dtype=np.float32)
    if hi - lo < 1e-12:
        out[valid] = 0.0
    else:
        out[valid] = (array[valid] - lo) / (hi - lo)
    return out


def combine(factors: dict[str, np.ndarray], weights: dict[str, float],
            base: float = 1.0, valid: np.ndarray | None = None) -> np.ndarray:
    """多因子加权合成阻力面。

    公式: R = base * exp( sum(w_i * f_i) )
    用指数形式而非线性加权，原因：阻力是"通行代价"，其效应是乘性的，
    线性加总会让高阻力因子被低阻力因子稀释，导致建成区阻力偏低、
    电流穿城而过——这是常见但错误的做法。

    参数:
        factors: 已归一化到 [0,1] 的因子字典
        weights: 对应权重，无需和为 1，相对大小即可
        base:    基础阻力，对应所有因子均为 0 时的代价
        valid:   有效区掩膜。**必须显式传**：道路因子在无路处合法取 0，
                 若沿用"因子>0 即有效"的推断，无路像元会被整片判为无效区。

    返回:
        float32 阻力栅格，无效区为 0。
    """
    shape = next(iter(factors.values())).shape
    acc = np.zeros(shape, dtype=np.float32)
    for k, arr in factors.items():
        w = float(weights.get(k, 0.0))
        if w == 0.0:
            continue
        acc += w * arr.astype(np.float32)

    out = base * np.exp(acc)
    if valid is not None:
        out = np.where(valid, out, 0.0)
    return out.astype(np.float32)
