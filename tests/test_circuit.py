"""电路求解：等效电阻、组短接、PC/dPC 的解析解校验。"""

import numpy as np

from green_connectivity import circuit


def test_series_resistance():
    r = np.ones((1, 3), dtype=float)
    net = circuit.build_network(r)
    basis = circuit.SolveBasis(net)
    # 每边电导 C = 2/(1+1)=1；两段串联 R=2
    assert np.isclose(basis.reff(0, 2), 2.0)
    assert np.isclose(basis.reff(0, 1), 1.0)


def test_parallel_resistance():
    r = np.ones((2, 2), dtype=float)
    net = circuit.build_network(r)
    basis = circuit.SolveBasis(net)
    # 对角两点：两条并行两段边，每条 1+1=2，并联后 1
    assert np.isclose(basis.reff(0, 3), 1.0)


def test_group_shortcuts_patch():
    r = np.ones((1, 4), dtype=float)
    group = np.array([[0, 0, 1, 2]], dtype=np.int32)
    net = circuit.build_network(r, group=group)
    basis = circuit.SolveBasis(net)
    # 组0是前两像元短接，组1是第三像元：只剩一条边
    assert np.isclose(basis.reff(0, 1), 1.0)
    assert circuit.check_group_connectivity(net) == []


def test_pc_dpc_properties():
    # 三斑块：完美连通时 PC=1，dPC 非负
    reff = np.array([[0.0, 1.0, 2.0],
                     [1.0, 0.0, 1.0],
                     [2.0, 1.0, 0.0]])
    area = np.array([10.0, 5.0, 2.0])
    tab = circuit.dpc(reff, area, scale=1.0)
    assert 0 < tab["pc"] <= 1
    assert tab["dpc"].min() >= -1e-12
    assert abs(float(tab["d_connector"].sum())) < 1e-9
    # 大斑块贡献最大
    assert int(np.argmax(tab["dpc"])) == 0
    ranked = circuit.rank(tab, [1, 2, 3])
    assert ranked[0]["rank"] == 1 and ranked[0]["id"] == 1


def test_cumulative_current_nonnegative():
    r = np.ones((1, 3), dtype=float)
    net = circuit.build_network(r)
    cur = circuit.cumulative_current(net, [0, 1, 2])
    assert np.nanmin(cur) >= 0
    assert cur.shape == r.shape
