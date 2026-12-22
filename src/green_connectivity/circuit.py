"""电路连通性：等效电阻网络、稀疏求解、累积电流、PC 与 dPC（原 circuit.py 与 pc.py 合并）。

原 circuit（网络构建、稀疏 LU、电流叠加）在前，原 pc（概率连通性指数与斑块重要性）在后；两者同属电路理论这一套方法，对外接口名保持不变。

【一】电路理论连通性求解：把阻力面当作电阻网络，计算电压、电流密度与等效电阻。

原理
    生态流（物种迁移、基因流）在异质景观中的稳态分布，等价于电流在电阻
    网络中的分布——二者都遵循"最小代价 + 多路径并行"，且电流密度高值区
    正是所有可能路径的汇聚处，即夹点（pinch point）。断点（barrier）则是
    移除后电流显著增大的窄段。

实现要点（为什么不用 Circuitscape 的 Julia 后端）
    只依赖 scipy 的稀疏直接解，可复现、可单测、无安装门槛。核心是两个
    技巧，缺一个都会慢到不可用：

    1) **向量化构网**。182k 像元的 4 邻域边若用 Python 循环追加列表，
       需要 36 万次 append，实测 20 s 以上；用布尔掩膜 + 索引切片一次
       拼出 edge 数组只要 0.02 s。

    2) **叠加原理批量求解**。朴素做法是每个源汇对解一次线性方程
       （182k 节点 SuperLU 分解约 0.8 s × 378 对 ≈ 5 min）。但注入电流
       是线性的：固定一个参考节点接地后，解出每个源地的"单位注入电压
       场" u_s = L_r^{-1} e_s，任意一对 (s, t) 的解就是 u_s - u_t。
       于是一次 LU 分解 + 28 次回代（≈1.8 s）就得到全部 378 对的精确解。
       这不是近似——它在参考点接地的系统里与直接求解逐位相同（可验证
       源点净流出 = 1 A）。

依赖：numpy, scipy.sparse, scipy.sparse.linalg

对外 API：
  build_network(resistance, diagonal=False, group=None) -> Network
      由阻力栅格构网。group 为整型栅格，同值像元短接为一个超节点
      （用于把整个源地斑块当作一个源区，而非取质心单点）。
  laplacian(net)                 组级拉普拉斯（带缓存）
  components(net)                连通分量
  SolveBasis(net, ref_group=None) 预分解求解器
      .voltage(groups)           若干组的单位注入电压场
      .pair_voltage(vi, vj)      一对源汇的节点电压
      .pair_current(v_node)      节点电流密度
      .reff(i, j) / .reff_matrix(groups)   等效电阻
  solve_pair(net, src, snk)      单对求解（兼容旧接口，内部走 SolveBasis）
  node_current(net, v_node)      节点电流（栅格还原见 to_grid）

口径说明（写报告可直接引用）
  * 边电导取两端阻力的**调和平均** C = 2/(R_i+R_j)。串联电阻应倒数相加，
    算术平均会系统性低估高阻力段的阻断作用。
  * 4 邻域而非 8 邻域：对角边会让路径"斜穿"两个高阻力像元的夹角，
    产生虚假的近路（Circuitscape 默认也是 4 邻域）。
  * 电流密度用**节点电流**：流入该节点的各支路电流绝对值之和的一半，
    单位与注入电流同（A）。一对源汇固定注入 1 A，故累积电流的量纲是
    "A·对数"，只做相对比较。


【二】概率连通性指数（PC / dPC）：以等效电阻为隔离度度量的斑块重要性排序。

为什么用等效电阻替代最短路径距离
    Saura & Pascual-Hortal (2006) 的 PC 定义为
        PC = Σ_i Σ_j a_i a_j p_ij / A_L²
    其中 p_ij 是斑块 i 与 j 之间的"直接扩散概率"，经典做法取
    p_ij = exp(-α·d_ij)，d_ij 是**最小代价路径**距离。但 LCP 只反映
    "最优的一条路"，同一条廊道上有多少条并行可行通道、路上有多大阻力
    累积，LCP 都看不见。

    电路理论给出更贴合扩散过程的度量：等效电阻 R_eff 是整个网络的
    "整体阻抗"，天然包含多路径并联效应（并行通道越多、R_eff 越低）。
    把 d_ij 换成 R_eff 后，p_ij = exp(-R_eff/R_scale) 保持 PC 的形式与
    可分解性，同时把 LCP 丢掉的冗余度信息补回来。这是电路生态学文献
    中对 PC 的标准改写。

    注意 R_eff 与 d_ij 量纲不同（前者是相对阻力单位的欧姆当量），
    因此 R_scale 不能直接沿用文献里的 α，必须由本区 R_eff 分布定标。
    本模块默认取非对角 R_eff 的中位数——使"中位隔离度"的斑块对
    p = 0.5，尺度可解释、跨情景可比。

依赖：numpy

对外 API：
  probability_matrix(reff, scale=None)   等效电阻 → 扩散概率矩阵
  pc(p, area)                            景观尺度 PC
  dpc(reff, area, scale=None)            逐斑块 dPC 及其分解
  rank(dpc_table)                        按 dPC 降序整理

分解口径（Saura & Pascual-Hortal 2006）
  dPC = dPC_intra + dPC_flux
  dPC_intra  斑块自身的内部连通贡献 = a_k² / A²；
  dPC_flux   斑块与其它斑块直接相连的流量贡献 = 2·a_k·Σ_{i≠k} a_i p_ik / A²。
  在"直接扩散概率"模型下两项之和**严格等于**移除法算出的 dPC（本模块
  保留 d_connector = dPC − intra − flux 作为自检项，应恒为 0）。

  注意别把 IIC 的 connector 分量混进来：IIC 的最优路径经过中间斑块，
  移除它会让别的斑块对断开，才有 connector；PC 用的是直接概率，拆不
  出这一项。要衡量"跳板作用"应另算中介中心性或移除后的 R_eff 增量。

"""

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu


# ====================================================================== 网络
@dataclass
class Network:
    """电阻网络容器（像元级图 + 可选的组级短接）。

    属性:
        shape:       原始栅格尺寸 (h, w)
        index:       节点编号栅格，-1 表示无效像元（阻力 <= 0）
        n_nodes:     有效节点数
        node_group:  长度 n_nodes，节点所属组号（0..n_groups-1）
        n_groups:    组数。未指定 group 时等于 n_nodes（每像元一组）
        rows, cols, cond:      像元级边（无向，只存一次）
        grows, gcols, gcond:   组级边（已剔除组内自环），求解用
        resistance:  原始阻力栅格（含无效值）
    """
    shape: tuple[int, int]
    index: np.ndarray
    n_nodes: int
    node_group: np.ndarray
    n_groups: int
    rows: np.ndarray
    cols: np.ndarray
    cond: np.ndarray
    grows: np.ndarray
    gcols: np.ndarray
    gcond: np.ndarray
    resistance: np.ndarray
    _lap: sp.csc_matrix | None = field(default=None, repr=False)
    _comp: np.ndarray | None = field(default=None, repr=False)


def build_network(resistance: np.ndarray, diagonal: bool = False,
                  group: np.ndarray | None = None) -> Network:
    """由阻力栅格构建电阻网络。

    参数:
        resistance: float 栅格，<=0 视为无效（不参与计算）
        diagonal:   是否加入对角邻接。默认关闭，与 Circuitscape 的 4 邻域
                    模式一致，避免对角路径产生虚假的"抄近路"。
        group:      可选整型栅格，同值像元短接为一个超节点。用于把源地
                    斑块整体当作源区（斑块内部无阻力），或把多个源地
                    合并成一个复合源区。负值/0 之外的无效像元不参与。
                    注意：同组像元若在空间上不连通，短接相当于凭空开
                    一条零阻力隧道，务必先用 check_group_connectivity 校验。

    返回:
        Network

    边电导 C = 2/(R_i+R_j)（调和平均的倒数形式，见模块 docstring）。
    """
    res = np.asarray(resistance, dtype=np.float64)
    h, w = res.shape
    valid = res > 0

    index = np.full((h, w), -1, dtype=np.int32)
    n = int(valid.sum())
    index[valid] = np.arange(n, dtype=np.int32)

    # ---- 边：水平 / 垂直 /（可选）两条对角，全部向量化
    vh = valid[:, :-1] & valid[:, 1:]
    vv = valid[:-1, :] & valid[1:, :]
    idx_h = index[:, :-1], index[:, 1:]
    res_h = res[:, :-1], res[:, 1:]
    idx_v = index[:-1, :], index[1:, :]
    res_v = res[:-1, :], res[1:, :]

    rows = [idx_h[0].ravel()[vh.ravel()], idx_v[0].ravel()[vv.ravel()]]
    cols = [idx_h[1].ravel()[vh.ravel()], idx_v[1].ravel()[vv.ravel()]]
    r0 = [res_h[0].ravel()[vh.ravel()], res_v[0].ravel()[vv.ravel()]]
    r1 = [res_h[1].ravel()[vh.ravel()], res_v[1].ravel()[vv.ravel()]]

    if diagonal:
        # 对角像元间实际间距 √2 倍，电导需除以 √2 才与欧氏几何一致；
        # 否则对角路径会以 1 倍长度穿越 √2 倍距离，等效于免费加速。
        d1 = valid[:-1, :-1] & valid[1:, 1:]
        d2 = valid[:-1, 1:] & valid[1:, :-1]
        rows.append(index[:-1, :-1].ravel()[d1.ravel()])
        cols.append(index[1:, 1:].ravel()[d1.ravel()])
        r0.append(res[:-1, :-1].ravel()[d1.ravel()])
        r1.append(res[1:, 1:].ravel()[d1.ravel()])
        rows.append(index[:-1, 1:].ravel()[d2.ravel()])
        cols.append(index[1:, :-1].ravel()[d2.ravel()])
        r0.append(res[:-1, 1:].ravel()[d2.ravel()])
        r1.append(res[1:, :-1].ravel()[d2.ravel()])

    rows = np.concatenate(rows).astype(np.int32)
    cols = np.concatenate(cols).astype(np.int32)
    cond = 2.0 / (np.concatenate(r0) + np.concatenate(r1))
    if diagonal:
        # 对角边数 = 两个对角掩膜之和，按顺序缩放（水平+垂直在前）
        n_hv = len(rows) - 2 * int(d1.sum()) - 2 * int(d2.sum())
        cond[n_hv:] /= np.sqrt(2.0)

    # ---- 分组
    if group is None:
        node_group = np.arange(n, dtype=np.int32)
        n_groups = n
        group_grid = index.copy()
    else:
        g = np.asarray(group)
        if g.shape != res.shape:
            raise ValueError(f"group 形状 {g.shape} 与阻力栅格 {res.shape} 不一致")
        gv = g[valid].astype(np.int64)
        uniq, inv = np.unique(gv, return_inverse=True)
        node_group = inv.astype(np.int32)
        n_groups = len(uniq)
        group_grid = np.full((h, w), -1, dtype=np.int32)
        group_grid[valid] = node_group

    # ---- 组级边：剔除组内自环（同组短接后自环对电势无贡献）
    gr = node_group[rows]
    gc = node_group[cols]
    keep = gr != gc
    grows, gcols, gcond = gr[keep], gc[keep], cond[keep]

    return Network(
        shape=(h, w), index=index, n_nodes=n, node_group=node_group,
        n_groups=n_groups, rows=rows, cols=cols, cond=cond,
        grows=grows, gcols=gcols, gcond=gcond, resistance=res,
    )


def check_group_connectivity(net: Network) -> list[int]:
    """检查每个组在 8 邻域下是否连通，返回不连通的组号列表。

    为什么用 8 邻域判定：地块栅格的连通性判据是"像元是否相接"，对角
    相接也算相接（MSPA 本身就按 8 邻域生成核心）。若用 4 邻域判定，
    凡是存在对角细颈的斑块都会被误报——本区 28 个源地里有 14 个属于
    这种情况（塘朗山主体就有 6 处对角相接），但它们几何上并未分离。

    真正需要报警的是**同一组包含空间上完全分离的两块**：短接会在两者
    之间凭空造一条零阻力隧道，等效电阻被严重低估。

    实现：把组内像元铺回栅格做 8 邻域连通域计数。比在结点图上做并查集
    直观，且不受 4/8 邻域边集差异干扰。
    """
    from scipy import ndimage as ndi

    ng = net.node_group
    valid = net.index >= 0
    node_of_pixel = net.index[valid]
    sizes = np.bincount(ng, minlength=net.n_groups)
    # 只检查含 >1 个像元的组：短接才可能产生隧道。逐组遍历 12 万个单像元
    # 组会让本函数从 1 s 涨到 19 s（每次 ng == gid 都是 O(n) 比较）。
    bad: list[int] = []
    for gid in np.where(sizes > 1)[0]:
        m = ng == gid
        grid = np.zeros(net.shape, dtype=np.int8)
        grid[valid] = m[node_of_pixel].astype(np.int8)
        _, ncc = ndi.label(grid, structure=np.ones((3, 3), dtype=int))
        if ncc > 1:
            bad.append(int(gid))
    return bad


def laplacian(net: Network) -> sp.csc_matrix:
    """组级拉普拉斯矩阵 L = D - A（CSR→CSC，供 SuperLU 分解）。"""
    if net._lap is None:
        n = net.n_groups
        a = sp.coo_matrix(
            (np.r_[net.gcond, net.gcond],
             (np.r_[net.grows, net.gcols], np.r_[net.gcols, net.grows])),
            shape=(n, n),
        ).tocsr()
        net._lap = (sp.diags(np.asarray(a.sum(axis=1)).ravel()) - a).tocsc()
    return net._lap


def components(net: Network) -> np.ndarray:
    """组级连通分量标签（长度 n_groups）。浮空小岛会各自成分量。"""
    if net._comp is None:
        _, net._comp = connected_components(laplacian(net), directed=False)
    return net._comp


# ====================================================================== 求解
class SolveBasis:
    """在一个连通分量上预分解的求解器，支持批量回代。

    参数:
        net:       Network
        ref_group: 接地参考组号。默认自动取最大分量中第一个组。
                   参考点只影响电压零点，不影响电流与等效电阻。
        component: 限定求解的分量标签（默认为参考点所在分量）。
                   其它分量的组与参考点不连通，等效电阻为 inf。

    用法:
        basis = SolveBasis(net)
        u = basis.voltage([3, 17])      # shape (2, n_nodes) 节点电压
        v = basis.pair_voltage(3, 17)   # 一对源汇的节点电压差
        i = basis.pair_current(v)       # 节点电流密度（像元级）
        r = basis.reff(3, 17)           # 等效电阻
    """

    def __init__(self, net: Network, ref_group: int | None = None,
                 component: int | None = None):
        self.net = net
        lap = laplacian(net)
        comp = components(net)
        self.comp = comp

        if component is None:
            if ref_group is None:
                # 最大分量
                comp = comp
                labels, counts = np.unique(comp, return_counts=True)
                component = int(labels[np.argmax(counts)])
            else:
                component = int(comp[ref_group])
        self.component = component

        inside = np.where(comp == component)[0]
        self.groups = inside                      # 分量内的组号（升序）
        self.n_inside = len(inside)
        # 本地编号：分量内组号 → 0..k-1
        self.loc = np.full(net.n_groups, -1, dtype=np.int64)
        self.loc[inside] = np.arange(self.n_inside)

        if ref_group is None:
            ref_group = int(inside[0])
        elif comp[ref_group] != component:
            raise ValueError(f"参考组 {ref_group} 不在指定分量 {component} 内")
        self.ref = int(ref_group)

        # 去掉参考组的缩减矩阵
        keep = self.loc[inside] != self.loc[self.ref]
        self.keep = keep
        sub = lap[inside][:, inside].tocsc()
        self._lu = splu(sub[keep][:, keep].tocsc())
        self._pos = np.full(self.n_inside, -1, dtype=np.int64)
        self._pos[keep] = np.arange(int(keep.sum()))

    # ------------------------------------------------------------------
    def _solve_one(self, group: int) -> np.ndarray:
        """单个组的单位注入电压场（分量本地坐标，参考组处为 0）。"""
        loc = self.loc[group]
        if loc < 0:
            raise ValueError(f"组 {group} 不在求解分量 {self.component} 内")
        rhs = np.zeros(self.n_inside - 1, dtype=np.float64)
        if self._pos[loc] >= 0:      # 参考组注入时右端全零
            rhs[self._pos[loc]] = 1.0
        out = np.zeros(self.n_inside, dtype=np.float64)
        out[self.keep] = self._lu.solve(rhs)
        return out

    def voltage(self, groups: list[int]) -> np.ndarray:
        """若干组的单位注入电压场。

        返回 shape (len(groups), net.n_nodes)，无效像元为 nan。
        第 k 行表示"1 A 从 groups[k] 注入、从参考组抽出"时的节点电压。
        """
        rows = [self._solve_one(int(g)) for g in groups]
        u = np.stack(rows)                       # (k, n_inside)
        # 分量本地电压 → 节点电压（组内等电位）
        node_u = np.full((len(groups), self.net.n_nodes), np.nan, dtype=np.float64)
        # 只对本分量内的节点赋值；其它分量（与源不连通）保持 nan
        inside_nodes = np.isin(self.net.node_group, self.groups)
        loc_of_node = self.loc[self.net.node_group[inside_nodes]]
        node_u[:, inside_nodes] = u[:, loc_of_node]
        return node_u

    def pair_voltage(self, a: int, b: int) -> np.ndarray:
        """一对源汇 (a, b) 的节点电压：u_a - u_b（注入 1 A 于 a、抽出 1 A 于 b）。"""
        v = self._solve_one(int(a)) - self._solve_one(int(b))
        out = np.full(self.net.n_nodes, np.nan, dtype=np.float64)
        inside_nodes = np.isin(self.net.node_group, self.groups)
        out[inside_nodes] = v[self.loc[self.net.node_group[inside_nodes]]]
        return out

    def pair_current(self, v_node: np.ndarray) -> np.ndarray:
        """由节点电压算节点电流密度（A）。

        节点电流 = Σ|i_edge| / 2。除以 2 是因为每条边被两个端点各计一次。
        组内边（源区内部）电压差为 0，自动贡献 0，符合"斑块内部无迁移流"
        的假设。

        用 np.bincount 而非 np.add.at 累加：378 对 × 36 万边的规模下，
        np.add.at 是逐元素 ufunc（约 50 ms/次），bincount 是 C 层直方图
        （约 2 ms/次），整体从 40 s 降到 2 s。
        """
        net = self.net
        iv = v_node[net.rows] - v_node[net.cols]
        i_edge = np.abs(net.cond * np.nan_to_num(iv))
        n = net.n_nodes
        out = (np.bincount(net.rows, weights=i_edge, minlength=n)
               + np.bincount(net.cols, weights=i_edge, minlength=n))
        return out * 0.5

    def reff(self, a: int, b: int) -> float:
        """等效电阻：注入 1 A 时两组的电压差，数值越小连通性越好。

        源组与汇组不在同一分量时返回 inf（物理上"断开"）。
        """
        ca, cb = self.comp[a], self.comp[b]
        if ca != cb:
            return float("inf")
        if ca != self.component:
            raise ValueError(f"组 {a}, {b} 在分量 {ca}，本求解器只覆盖 "
                             f"分量 {self.component}")
        ua = self._solve_one(int(a))
        ub = self._solve_one(int(b))
        la, lb = self.loc[a], self.loc[b]
        return float((ua[la] - ub[la]) - (ua[lb] - ub[lb]))

    def reff_matrix(self, groups: list[int]) -> np.ndarray:
        """等效电阻矩阵 (k×k)。不连通的元素为 inf。

        内部只在同一分量内求解；跨分量直接填 inf，不报错。
        """
        k = len(groups)
        m = np.full((k, k), np.inf, dtype=np.float64)
        # 按分量分组，各分量一次分解
        by_comp: dict[int, list[int]] = {}
        for i, g in enumerate(groups):
            by_comp.setdefault(int(self.comp[g]), []).append(i)
        for c, idxs in by_comp.items():
            basis = self if c == self.component else SolveBasis(
                self.net, component=c)
            u = basis.voltage([int(groups[i]) for i in idxs])   # (m, n_nodes)
            gl = [int(groups[i]) for i in idxs]
            for p, i in enumerate(idxs):
                for q, j in enumerate(idxs):
                    if p == q:
                        m[i, j] = 0.0
                        continue
                    # 组 g 处的电压即该组任一节点的电压
                    pi = self._representative(groups[i])
                    pj = self._representative(groups[j])
                    m[i, j] = float((u[p][pi] - u[q][pi]) - (u[p][pj] - u[q][pj]))
        return m

    def _representative(self, group: int) -> int:
        """取该组的一个代表节点（组内等电位，取哪个都一样）。"""
        if not hasattr(self, "_rep"):
            rep = np.full(self.net.n_groups, -1, dtype=np.int64)
            # 逆序写入，最终保留每组第一个出现的节点
            order = np.arange(self.net.n_nodes)[::-1]
            rep[self.net.node_group[order]] = order
            self._rep = rep
        return int(self._rep[group])


def solve_pair(net: Network, src: int, snk: int
               ) -> tuple[np.ndarray, np.ndarray, float]:
    """单对求解，返回 (电压栅格, 电流栅格, 等效电阻)。

    保留旧接口供 W1 样区脚本使用；内部走 SolveBasis，结果为精确解。
    参数 snk 是**节点**编号（net.index 的值），不是组号。
    """
    if src == snk:
        raise ValueError("源点与汇点不能相同")
    gsrc = int(net.node_group[src])
    gsnk = int(net.node_group[snk])
    if gsrc == gsnk:
        raise ValueError("两点属于同一组，电压差恒为 0")
    basis = SolveBasis(net)
    v = basis.pair_voltage(gsrc, gsnk)
    i = basis.pair_current(v)
    return to_grid(net, v), to_grid(net, i), basis.reff(gsrc, gsnk)


def to_grid(net: Network, values: np.ndarray) -> np.ndarray:
    """节点向量 → 栅格（无效像元为 nan）。"""
    out = np.full(net.shape, np.nan, dtype=np.float64)
    valid = net.index >= 0
    out[valid] = np.asarray(values, dtype=np.float64)[net.index[valid]]
    return out


def cumulative_current(net: Network, groups: list[int],
                       pairs: list[tuple[int, int]] | None = None,
                       weights: np.ndarray | None = None) -> np.ndarray:
    """多对源汇叠加的累积电流栅格。

    参数:
        groups: 源区组号列表
        pairs:  (i, j) 索引对（指向 groups）。None 表示全部两两组合
        weights: 每对的权重，默认 1 A

    返回:
        与栅格同形的累积电流（无效像元 0）
    """
    if pairs is None:
        pairs = [(i, j) for i in range(len(groups)) for j in range(i + 1, len(groups))]
    w = np.ones(len(pairs)) if weights is None else np.asarray(weights, float)

    basis = SolveBasis(net)
    acc = np.zeros(net.n_nodes, dtype=np.float64)
    for (i, j), wt in zip(pairs, w):
        v = basis.pair_voltage(groups[i], groups[j])
        acc += wt * basis.pair_current(v)
        # solve_pair 对不连通的两组返回全 nan，此处 acc 不受影响
    return to_grid(net, acc)


import numpy as np


def probability_matrix(reff: np.ndarray, scale: float | None = None
                       ) -> tuple[np.ndarray, float]:
    """等效电阻矩阵 → 扩散概率矩阵。

    参数:
        reff:  (n, n) 对称矩阵，不连通为 inf
        scale: 衰减尺度（与 R_eff 同量纲）。None 时取非对角有限值的中位数

    返回:
        (p, scale)，p 的对角为 1（斑块内部视为完全连通），inf 处为 0

    为什么用中位数定标：若用均值，少数"断崖式"高阻对（如跨海、跨快速路）
    会把尺度拉大，导致所有 p 都接近 1，dPC 排序退化为按面积排序。
    中位数让概率分布在中位隔离度处取 0.5——注意 exp(-R/scale) = 0.5 的
    解是 scale = R/ln2，故此处除以 ln2，使"中位隔离度的斑块对有 50%
    的扩散概率"。这个锚点比"p=0.368"更便于在报告里解释。
    """
    r = np.asarray(reff, dtype=np.float64)
    n = r.shape[0]
    if r.shape != (n, n):
        raise ValueError("reff 必须是方阵")
    if scale is None:
        off = r[~np.eye(n, dtype=bool)]
        finite = off[np.isfinite(off)]
        if finite.size == 0:
            raise ValueError("reff 无非对角有限值，无法定标")
        scale = float(np.median(finite)) / np.log(2.0)
    # exp(-inf) = 0，天然处理不连通对；溢出只在负 R 时出现，不应发生
    with np.errstate(over="ignore"):
        p = np.exp(-r / scale)
    p[~np.isfinite(p)] = 0.0
    np.fill_diagonal(p, 1.0)
    return p, float(scale)


def pc(p: np.ndarray, area: np.ndarray) -> float:
    """景观尺度 PC = ΣΣ a_i a_j p_ij / A²（含 i=j，p_ii=1）。

    参数:
        p:    扩散概率矩阵
        area: 斑块面积

    返回 (0, 1]，1 表示所有斑块完全连通且面积全在此网络内。

    分母 A 取归一化后的斑块面积和。**做移除实验时必须调用
    pc_removal() 而不是本函数**——本函数的分母随传入斑块自动变化，
    移除一个斑块会让分母变小、PC 反而上升，dPC 出现负值（S3 曾算出
    -0.135，即"删掉 454 ha 的源区景观连通性变好"，物理上荒谬）。
    """
    a = np.asarray(area, dtype=np.float64)
    total = a.sum()
    if total <= 0:
        raise ValueError("面积总和必须为正")
    return float(a @ p @ a / (total ** 2))


def pc_removal(p: np.ndarray, area: np.ndarray, drop: int,
               total: float | None = None) -> float:
    """移除第 drop 个斑块后的 PC，分母固定为**原始**总面积 A_L。

    这是 Saura & Pascual-Hortal (2006) 的定义：A_L 是整个研究区的生境
    总面积，移除实验只改变参与求和的斑块集合，不改变景观尺度。分母固定
    后 PC_{-k} ≤ PC 恒成立，dPC 非负且可解释为"该斑块对景观连通性的
    绝对贡献比例"。
    """
    a = np.asarray(area, dtype=np.float64)
    keep = np.arange(len(a)) != drop
    a2 = a[keep]
    total = a.sum() if total is None else float(total)
    return float(a2 @ p[np.ix_(keep, keep)] @ a2 / (total ** 2))


def dpc(reff: np.ndarray, area: np.ndarray,
        scale: float | None = None) -> dict:
    """逐斑块的 dPC 及 intra / flux / connector 分解。

    参数:
        reff:  (n, n) 等效电阻矩阵
        area:  (n,) 斑块面积（任意同量纲单位，如 ha）
        scale: 见 probability_matrix

    返回 dict:
        scale, pc         定标参数与景观 PC
        dpc               (n,) (PC − PC_{-k}) / PC
        d_intra           (n,) a_k² / A²（占 dPC 的比重见 d_intra_share）
        d_flux            (n,) 2·a_k·Σ_{i≠k} a_i p_ik / A²
        d_connector       dPC − intra − flux（可为负，表示该斑块对
                          其它斑块对的连通是净阻碍）
        d_intra_share     各分量的占比（占各自 dPC），便于讨论"大而孤"
        pc_without        (n,) 移除该斑块后的 PC

    数值说明:
        dPC 用**移除法**精确计算（逐个把斑块从矩阵中删掉重算 PC），
        而不是用"dPC = 流量和"的近似式。28 个斑块的规模下循环成本可忽略，
        而且移除法自动包含 connector 分量，不需要额外推导。

        分母 A_L 固定在原始总面积上（见 pc_removal 的说明）。若改用
        "剩余斑块面积和"作分母，大斑块移除后 PC 会不降反升，dPC 出现
        负值——本区 S3 曾算出 −0.135，明显违背物理直觉。
    """
    r = np.asarray(reff, dtype=np.float64)
    a = np.asarray(area, dtype=np.float64)
    n = len(a)
    if r.shape != (n, n):
        raise ValueError(f"reff {r.shape} 与 area 长度 {n} 不匹配")

    p, s = probability_matrix(r, scale)
    base = pc(p, a)
    total = a.sum()

    pc_wo = np.array([pc_removal(p, a, k, total) for k in range(n)])
    d = (base - pc_wo) / base if base > 0 else np.zeros(n)

    # 分解项也要除以基准 PC 才与 dPC 同量纲：
    #   ΔPC = (a_k² + 2·a_k·Σ a_i p_ik) / A_L²   ← 绝对下降量
    #   dPC = ΔPC / PC                            ← 占景观连通性的比例
    # 直接拿 a_k²/A² 当作 d_intra 会与 dPC 差一个 PC 因子，三项对不上
    # （实测 PC=0.64 时，intra+flux 只有 dPC 的 64%）。
    denom = base if base > 0 else 1.0
    d_intra = a ** 2 / total ** 2 / denom
    w = p * a[None, :]                       # a_i p_ik
    flux_sum = np.zeros(n, dtype=np.float64)
    for k in range(n):
        flux_sum[k] = a[k] * (w[k].sum() - a[k])   # 扣掉 i=k 项
    d_flux = 2.0 * flux_sum / total ** 2 / denom

    d_conn = d - d_intra - d_flux     # 自检项，理论上恒为 0
    share = np.divide(d_intra, d, out=np.zeros(n), where=d > 0)

    return {
        "scale": s,
        "pc": base,
        "dpc": d,
        "d_intra": d_intra,
        "d_flux": d_flux,
        "d_connector": d_conn,
        "d_intra_share": share,
        "pc_without": pc_wo,
    }


def rank(table: dict, ids: list[int] | None = None) -> list[dict]:
    """把 dpc 结果整理成按 dPC 降序的列表（供写 CSV / 报告表格）。

    参数:
        table: dpc() 的返回值
        ids:   源区编号，默认 1..n

    每行字段：rank, id, dPC, dPC_intra, dPC_flux, dPC_connector, intra_share
    """
    d = table["dpc"]
    n = len(d)
    ids = list(range(1, n + 1)) if ids is None else list(ids)
    order = np.argsort(-d)
    out = []
    for r, k in enumerate(order, start=1):
        out.append({
            "rank": r,
            "id": int(ids[k]),
            "dPC": float(d[k]),
            "d_intra": float(table["d_intra"][k]),
            "d_flux": float(table["d_flux"][k]),
            "d_connector": float(table["d_connector"][k]),
            "intra_share": float(table["d_intra_share"][k]),
        })
    return out
