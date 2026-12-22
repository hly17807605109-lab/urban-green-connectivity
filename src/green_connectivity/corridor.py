"""廊道与断点：廊道骨架、夹点/瓶颈、最小成本路径、断点窗口改善率（原 corridor.py 与 barrier.py 合并）。

先由累积电流读出廊道、夹点与瓶颈（原 corridor），再用移除后的改善率定位断点（原 barrier）；两者都建立在电路网络之上。

【一】廊道、夹点与最小成本路径：从累积电流中读出"哪里是骨架、哪里是卡口"。

三个概念的区别（写报告时最容易混）
  廊道 (corridor)  累积电流的高值带。它是**所有源地对的最优路径叠加**的
                   结果，因此是"网络骨架"而不是某一对源地之间的专属通道。
  夹点 (pinch point) 电流高、但阻力**低**的窄段。低阻说明此处生境质量
                   尚可，只是通道被两边的高阻挤压变窄——修复价值最高，
                   因为不需要改造土地，只要守住不开发。
  瓶颈 (bottleneck)  电流高、阻力也**高**的窄段。物种已被迫穿越劣质基质，
                   是"修复优先级最高但成本也最高"的位置。McRae (2012)
                   的 Barrier Mapper 找的正是这一类。

  把夹点与瓶颈分开，是本模块相对"电流阈值一划了之"的唯一增值：
  两者电流都高，但一个该保护、一个该改造，措施完全不同。

依赖：numpy, scipy.sparse.csgraph

对外 API：
  classify(current, breaks, valid)         电流 → 分级栅格
  pinch_and_bottleneck(current, resistance, ...)  夹点 / 瓶颈掩膜
  least_cost_path(net, src, snk)           组级最短路（节点序列）
  path_to_pixels(net, nodes)               节点序列 → 像元坐标序列


【二】断点识别（Barrier Mapper）：找出"移除后连通性改善最明显"的窄段。

McRae et al. (2012) 的核心结论，也是本模块存在的理由
    高阻力 ≠ 断点。一条横贯全区的高速公路处处高阻，但把它整段拆掉对
    连通性几乎没有帮助；真正有价值的是那些"卡在关键通道上、面积不大、
    移除后能让两个大源地直接连上"的窄段。因此断点必须用
    **移除后的改善率**排序，而不是按阻力值排序。

    McRae 的原始做法：在景观上以滑动窗口扫描，每次把窗口内的阻力降到
    最低，重算 least-cost distance（LCD），改善率 = ΔLCD/LCD ÷ 窗口面积。
    改善率高的窗口即断点，且**窗口尺度本身就是障碍类型的判据**——
    300 m 窗能识别的是市政道路级别的切割，900 m 窗才能识别快速路+立交。

本实现的两处改动（都写进报告）
  1) 用**等效电阻 R_eff** 代替 LCD。理由与 circuit.py 一致：LCD 只看一条
     最优路径，等效电阻包含多路径并联，能反映"拆掉这条路之后还有没有
     别的绕行"，因此对"是否真的改善连通性"判断更准。
  2) **不全图扫描**，只在"电流×阻力"高的位置取非极大抑制后的前 N 个
     作为候选。全图 18 万个像元逐窗重算需要 10 小时以上；而改善率高的
     窗口必然落在高电流带上（低电流处拆掉也没人走），剪枝不影响结论。

依赖：numpy, scipy.ndimage

对外 API：
  bottleneck_score(current, resistance)   电流 × 阻力
  pick_windows(score, n, min_dist_px)     非极大抑制取候选窗心
  removal_gain(resistance, src, snk, ...) 单窗移除后的等效电阻改善
  scan(resistance, pairs, windows, ...)   批量扫描

"""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from .circuit import Network


def classify(current: np.ndarray, breaks: list[float],
             valid: np.ndarray | None = None) -> np.ndarray:
    """按给定电流阈值分级。

    参数:
        current: 累积电流栅格
        breaks:  升序阈值列表，长度 k，输出等级 0..k（0 = 低于最小阈值）
        valid:   可选掩膜，False 处置 0

    返回 int8 栅格。等级越高电流越强。
    """
    out = np.zeros(current.shape, dtype=np.int8)
    for i, thr in enumerate(sorted(breaks), start=1):
        out[current >= thr] = i
    if valid is not None:
        out = np.where(valid, out, 0)
    return out


def pinch_and_bottleneck(current: np.ndarray, resistance: np.ndarray,
                         cur_pct: float = 95.0, res_low_pct: float = 50.0,
                         res_high_pct: float = 90.0,
                         valid: np.ndarray | None = None
                         ) -> tuple[np.ndarray, np.ndarray, dict]:
    """区分夹点与瓶颈。

    判据:
        电流 ≥ cur_pct 分位，且
        阻力 ≤ res_low_pct 分位 → 夹点（优质窄通道，保护优先）
        阻力 ≥ res_high_pct 分位 → 瓶颈（劣质必经段，改造优先）

    参数:
        current, resistance: 同形栅格；分位只在 valid & current>0 的像元上算，
            避免把大片"无电流"的背景（电流 0、阻力 1）算进低阻力分位，
            否则夹点阈值会被背景拉低到几乎没有筛选作用。
        valid: 参与统计的掩膜，默认 current > 0

    返回:
        (pinch, bottleneck, info)，info 含阈值与面积
    """
    if valid is None:
        valid = (current > 0) & np.isfinite(current)
    pool = valid & (current > 0)
    if not pool.any():
        z = np.zeros(current.shape, dtype=bool)
        return z, z, {}

    c_thr = float(np.percentile(current[pool], cur_pct))
    r_lo = float(np.percentile(resistance[pool], res_low_pct))
    r_hi = float(np.percentile(resistance[pool], res_high_pct))

    hot = pool & (current >= c_thr)
    pinch = hot & (resistance <= r_lo)
    bottle = hot & (resistance >= r_hi)
    info = {
        "current_thr": round(c_thr, 3),
        "res_low_thr": round(r_lo, 2),
        "res_high_thr": round(r_hi, 2),
        "n_hot": int(hot.sum()),
        "n_pinch": int(pinch.sum()),
        "n_bottleneck": int(bottle.sum()),
        "pct_pinch_of_hot": round(float(pinch.sum() / max(hot.sum(), 1)) * 100, 1),
    }
    return pinch, bottle, info


def _group_graph(net: Network) -> coo_matrix:
    """组级无向图，边权为电阻（= 1/电导）。

    dijkstra 求最小代价路径，代价用**电阻**而非电导：LCP 的定义是
    "沿路径累积的阻力最小"，而电阻正是阻力的累积量。
    """
    w = 1.0 / np.maximum(net.gcond, 1e-12)
    n = net.n_groups
    return coo_matrix((np.r_[w, w],
                       (np.r_[net.grows, net.gcols], np.r_[net.gcols, net.grows])),
                      shape=(n, n)).tocsr()


def least_cost_path(net: Network, src: int, snk: int) -> list[int]:
    """组级最小成本路径，返回组号序列（含首尾）。

    与电流密度的关系：LCP 是"最优的一条路"，电流高值带是所有路的叠加。
    LCP 落在高电流带内说明该带确实是最省力的通道；若 LCP 跑出高电流带，
    说明规划廊道与"生态实际流向"不一致，需要复核阻力参数。
    """
    g = _group_graph(net)
    _, pred = dijkstra(g, directed=False, indices=int(src),
                       return_predecessors=True)
    if int(snk) != int(src) and int(pred[int(snk)]) < 0:
        return []          # 不可达（pred 为 -9999）
    path = [int(snk)]
    cur = int(snk)
    guard = 0
    while cur != int(src):
        cur = int(pred[cur])
        if cur < 0 or guard > net.n_groups:
            return []
        path.append(cur)
        guard += 1
    return path[::-1]


def path_to_pixels(net: Network, nodes: list[int],
                   rep: np.ndarray | None = None) -> list[tuple[int, int]]:
    """组号序列 → 像元 (row, col) 序列。

    参数:
        rep: 可选，长度 n_groups 的代表像元节点号；None 时现场计算
             （每组取最小节点号，组内等电位，取哪个都一样）
    """
    if rep is None:
        rep = np.full(net.n_groups, -1, dtype=np.int64)
        order = np.arange(net.n_nodes)[::-1]
        rep[net.node_group[order]] = order
    # 节点号 → 栅格扁平索引（有效像元的行优先序号）
    flat = np.full(net.n_nodes, -1, dtype=np.int64)
    valid = net.index >= 0
    flat[net.index[valid]] = np.flatnonzero(valid.ravel())
    w = net.shape[1]
    pix: list[tuple[int, int]] = []
    for grp in nodes:
        nd = int(rep[int(grp)])
        if nd < 0:
            continue
        f = int(flat[nd])
        if f < 0:
            continue
        pix.append((f // w, f % w))
    return pix


import numpy as np
from scipy import ndimage as ndi

from . import circuit


def bottleneck_score(current: np.ndarray, resistance: np.ndarray) -> np.ndarray:
    """瓶颈指数 = 累积电流 × 阻力。

    只取电流或只取阻力都会误导：高电流低阻力处是"夹点"（该保护，
    拆了也没用）；低电流高阻力处是"无人区"（拆了也没人走）。两者的
    乘积才对应"物种被迫穿越劣质基质"这一断点定义。
    """
    c = np.nan_to_num(current, nan=0.0)
    return c * np.nan_to_num(resistance, nan=0.0)


def pick_windows(score: np.ndarray, n: int = 12, min_dist_px: int = 20,
                 valid: np.ndarray | None = None) -> list[tuple[int, int]]:
    """在瓶颈指数上取前 n 个相互间隔 ≥ min_dist_px 的像元作为窗心。

    用"取最大 → 抹掉邻域 → 再取最大"的贪心非极大抑制，而不是
    peak_local_max：后者返回的峰可能挤在同一个瓶颈的两端，浪费算力。
    """
    s = np.where(valid, score, 0.0) if valid is not None else score.copy()
    s = np.nan_to_num(s, nan=0.0)
    picked: list[tuple[int, int]] = []
    h, w = s.shape
    yy, xx = np.mgrid[-min_dist_px:min_dist_px + 1, -min_dist_px:min_dist_px + 1]
    disk = (yy ** 2 + xx ** 2) <= min_dist_px ** 2

    work = s.copy()
    for _ in range(n):
        idx = int(np.argmax(work))
        r, c = np.unravel_index(idx, work.shape)
        if work[r, c] <= 0:
            break
        picked.append((int(r), int(c)))
        r0, r1 = max(0, r - min_dist_px), min(h, r + min_dist_px + 1)
        c0, c1 = max(0, c - min_dist_px), min(w, c + min_dist_px + 1)
        sub = disk[(r0 - r + min_dist_px):(r1 - r + min_dist_px),
                   (c0 - c + min_dist_px):(c1 - c + min_dist_px)]
        work[r0:r1, c0:c1][sub] = 0.0
    return picked


def _window_mask(shape: tuple[int, int], rc: tuple[int, int], size_px: int
                 ) -> np.ndarray:
    """以 (r, c) 为中心、边长 size_px 的方形窗口（裁到栅格内）。"""
    r, c = rc
    half = size_px // 2
    m = np.zeros(shape, dtype=bool)
    m[max(0, r - half):r + half + 1, max(0, c - half):c + half + 1] = True
    return m


def removal_gain(resistance: np.ndarray, src_rc: tuple[int, int],
                 snk_rc: tuple[int, int], window: np.ndarray,
                 r_before: float | None = None,
                 floor: float = 1.0) -> dict:
    """把一个窗口内的阻力降到 floor，重算该对源点的等效电阻。

    参数:
        resistance: 原始阻力栅格（不改动）
        src_rc/snk_rc: 该对源点的像元坐标
        window:     布尔窗口掩膜
        r_before:   该对的原始等效电阻。传了就跳过原始网络的求解——
                    扫描 36 个窗口时，原始网络每次重算是纯浪费（省一半时间）
        floor:      移除后的阻力值，默认 1.0（与最低阻力同级）

    返回:
        {r_before, r_after, gain_abs, gain_rel}

    为什么重算整张网而不是局部：窗口被移除后，电流会改走窗口内，原本
    绕行的旁路不再被使用；只重算局部会保留旧旁路、低估改善幅度。
    整网重建 + LU 分解约 1 s，36 个窗口可接受。
    """
    if r_before is None:
        net0 = circuit.build_network(resistance)
        b0 = circuit.SolveBasis(net0)
        r0 = b0.reff(int(net0.node_group[net0.index[src_rc]]),
                     int(net0.node_group[net0.index[snk_rc]]))
    else:
        r0 = float(r_before)

    r2 = resistance.copy()
    r2[window] = np.minimum(r2[window], floor)
    net1 = circuit.build_network(r2)
    g1 = int(net1.node_group[net1.index[src_rc]])
    h1 = int(net1.node_group[net1.index[snk_rc]])
    b1 = circuit.SolveBasis(net1)
    r1 = b1.reff(g1, h1)

    return {
        "r_before": r0,
        "r_after": r1,
        "gain_abs": r0 - r1,
        "gain_rel": (r0 - r1) / r0 if r0 > 0 else 0.0,
    }
