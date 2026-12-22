"""分类质量评估：重采样纯度、产品间一致性、分层抽样核对点。

为什么不用"精度评价"这个词
    精度评价要求与地面真值（实地调查或高分辨率人工解译）比较。本研究
    使用现成土地覆盖产品，没有本地地面样本，若自制一个"混淆
    矩阵"并报出 90% 的总体精度，那是把"跟另一版产品一致"包装成"跟
    真值一致"——两版若犯同样的错，一致率会虚高。

    这里给三样可以验证的东西：
      1. 重采样纯度：10 m → 30 m 众数化过程中，每个 30 m 格的类别纯度。
         它衡量的是"本研究的处理误差"，不是分类误差，但会直接进入 MSPA
         与阻力面，必须量化。
      2. 产品间一致性：同一产品的两个独立版本，二者的一致率与 Kappa 可作为"分类稳定性"的旁证。
      3. 分层抽样点：按类别抽 200 个点导出坐标与两版类别，供在 QGIS 中
         叠高分辨率影像人工核对。精度结论等人工核对完成后回填。

依赖：numpy, rasterio, scipy

对外 API：
  purity(lc10, src_transform, dst_transform, dst_shape, classes, crs)
      10 m → 30 m 的类别纯度与众数类别
  confusion(ref, pred, classes, mask)
      混淆矩阵与总体一致率、Kappa、各类 PA/UA
  stratified_sample(class_grid, mask, n_per_class, seed)
      按类别分层随机抽样，返回 (row, col, class) 三元组列表
"""

from __future__ import annotations

import numpy as np
from rasterio.warp import Resampling, reproject


def purity(lc10: np.ndarray, src_transform, dst_transform,
           dst_shape: tuple[int, int], classes: list[int],
           crs: str) -> tuple[np.ndarray, np.ndarray]:
    """把 10 m 分类聚合到 30 m 网格，同时给出类别纯度。

    做法：对每一类生成 0/1 掩膜，用**面积加权平均**重采样到目标网格，
    得到"该格内属于此类的比例"；取比例最大的类为众数类别，该比例即纯度。

    为什么不用 Resampling.mode：mode 只返回众数类别，丢掉了纯度信息，
    而纯度恰恰是要评估的东西——一个 30 m 格里 5 个林地、4 个建成，众数
    是林地但纯度只有 0.56，这种格在 MSPA 里会被当成完整核心，属于系统
    性的乐观偏差，必须能指出来。

    参数:
        classes: 参与统计的类别列表（WorldCover 类值）

    返回:
        (purity, mode)：float32 纯度 0~1；int 众数类别
    """
    props = []
    for c in classes:
        src = (lc10 == c).astype(np.float32)
        dst = np.zeros(dst_shape, dtype=np.float32)
        reproject(
            source=src, destination=dst,
            src_transform=src_transform, src_crs=crs,
            dst_transform=dst_transform, dst_crs=crs,
            # src_nodata=None：0 值（"不是这一类"）必须参与平均，
            # 否则比值退化成 0/1，纯度全部变成 1.0
            src_nodata=None, dst_nodata=0,
            resampling=Resampling.average, init_dest_nodata=False,
        )
        props.append(dst)

    stack = np.stack(props, axis=0)
    idx = stack.argmax(axis=0)
    mode = np.asarray(classes, dtype=np.int32)[idx]
    pur = stack.max(axis=0)
    return pur.astype(np.float32), mode


def confusion(ref: np.ndarray, pred: np.ndarray, classes: list[int],
              mask: np.ndarray | None = None) -> dict:
    """计算混淆矩阵与一致性指标。

    方向约定：矩阵第 i 行是参考类（ref），第 j 列是预测类（pred）。
      生产者精度 PA_i = M[i,i] / 行和（"真实为 i 的像元里有多少被判对"）
      用户精度   UA_j = M[j,j] / 列和（"被判为 j 的像元里有多少是真的"）
    两者不要写反，报告里最常见的错误就在这里。

    返回 dict：matrix、classes、overall_accuracy、kappa、pa、ua、n
    """
    classes = list(classes)
    k = len(classes)
    m = np.ones(ref.shape, dtype=bool) if mask is None else mask.copy()
    for c in classes:
        # 只保留两端都在 classes 内的像元，避免 0/未知类污染分母
        m &= np.isin(ref, classes) & np.isin(pred, classes)

    index = {c: i for i, c in enumerate(classes)}
    mat = np.zeros((k, k), dtype=np.int64)
    ri = np.zeros(ref.shape, dtype=np.int32)
    pi = np.zeros(pred.shape, dtype=np.int32)
    for c, i in index.items():
        ri[ref == c] = i
        pi[pred == c] = i
    flat = mat.ravel()
    np.add.at(flat, ri[m] * k + pi[m], 1)
    mat = flat.reshape(k, k)

    n = int(mat.sum())
    if n == 0:
        return {"matrix": mat.tolist(), "classes": classes, "n": 0}
    oa = float(np.trace(mat) / n)
    row = mat.sum(axis=1)
    col = mat.sum(axis=0)
    pe = float((row * col).sum() / (n * n))
    kappa = float((oa - pe) / (1 - pe)) if pe < 1 else 0.0
    pa = np.where(row > 0, np.diag(mat) / np.maximum(row, 1), np.nan)
    ua = np.where(col > 0, np.diag(mat) / np.maximum(col, 1), np.nan)
    return {
        "classes": classes,
        "matrix": mat.tolist(),
        "n": n,
        "overall_accuracy": round(oa, 4),
        "kappa": round(kappa, 4),
        "pa": [None if np.isnan(v) else round(float(v), 4) for v in pa],
        "ua": [None if np.isnan(v) else round(float(v), 4) for v in ua],
    }


def stratified_sample(class_grid: np.ndarray, mask: np.ndarray,
                      n_per_class: int = 30, seed: int = 42
                      ) -> list[dict]:
    """按类别分层随机抽样，用于人工核对。

    为什么分层而非纯随机：纯随机会让 80% 的点落在林地（占研究区近一半），
    面积很小的耕地、湿地几乎抽不到，而恰恰是这些类容易分错。

    返回 [{"row", "col", "class"}]，每个类的样本数取 min(n_per_class, 该类像元数)。
    """
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    for c in np.unique(class_grid[mask]):
        if c == 0:
            continue
        idx = np.flatnonzero((class_grid == c) & mask)
        if idx.size == 0:
            continue
        take = min(n_per_class, idx.size)
        chosen = rng.choice(idx, take, replace=False)
        h, w = class_grid.shape
        for flat in chosen:
            r, col = divmod(int(flat), w)
            rows.append({"row": r, "col": col, "class": int(c)})
    return rows
