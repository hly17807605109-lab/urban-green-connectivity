"""修复与情景：断点修复措施清单、单点/累积/反事实情景重算（原 remedy.py 与 scenario.py 合并）。

原 remedy 把断点翻译成工程措施，原 scenario 把措施写回阻力面重算连通性；措施与情景评估本就是同一条工作线的两步。

【一】断点修复措施设计：把"这里阻力高"翻译成"这里该建什么"。

为什么需要这个模块
    Barrier Mapper 只能回答"移除哪块阻力改善最大"。规划者拿到的是
    一个方框，不是一份工程清单。本模块读出方框内实际压着什么等级的道路、
    多长，再按"道路等级 → 工程措施"的对应关系生成可落地的措施条目：
    跨越什么、用什么形式、多少工程量、成本量级。

对应关系（为什么这样定）
    措施形式由**道路断面的物理宽度**决定，不是凭经验拍脑袋：
      motorway / trunk  断面 56–60 m，加立交匝道可达百米级。下穿或涵洞
                        在结构上不可行（埋深不足、地下管线密集），只能
                        上跨——即生态绿桥。
      primary           断面 48 m 左右，可做箱涵（4×3 m）或下穿箱廊，
                        造价远低于绿桥。
      secondary         断面 36 m，常规下穿通道或路侧绿带连通。
      tertiary 及以下    断面 20–30 m，不需要结构物，路面减速 + 绿篱
                        连通即可，属"低成本、高频次"的一类。
    这套映射与《深圳市生态廊道规划建设指引》的分级思路一致：按穿越
    对象的等级决定工程形态，避免"在支路上修绿桥"这类过度设计。

为什么一个窗口只出一座桥
    OSM 把一条高速切成很多 way，立交区还有一堆无名匝道。逐段生成会得到
    "京港澳高速 686 m 一座 + 无名 593 m 一座"——同一处立交被算成两座桥，
    工程量翻倍。物理上一个 300 m 窗口只可能布一座跨越结构，本模块因此
    按"结构物"计数：桥 1 座/窗，涵洞与通道按道路长度折算处数。无名段
    （多为匝道、辅路）并入同等级最长的那条，避免重复计数。

成本口径
    本模块只给**相对成本等级**（低/中/中高/高）与工程量（桥面面积、
    涵洞处数、改造长度），不给货币估算。原因：市政工程单价随地质、
    拆迁、管线迁改浮动数倍，没有地勘与概算依据的报价是编造。报告里
    明确写"造价须按当地市政工程定额另行核算"。

依赖：shapely（仅用几何求交与长度）

对外 API：
  ROAD_MEASURE          道路等级 → 措施规格
  FAMILY                道路等级 → 结构物族（bridge/culvert/underpass/eco）
  window_measures(poly, roads, road_rules)  窗口内措施清单（按结构物聚合）
  road_detail(poly, roads)      窗口内道路明细（逐路段，供附录）
  summarize(measures)           压成可排序的摘要
  COST_ORDER                    成本等级排序（用于排序与配色）


【二】修复情景模拟：改动局部阻力，重算全域连通性，量化"修了到底值多少"。

为什么必须重算而不是拍数
    "修完就变好"是常识，但好在多少、值不值得，只能靠同一个模型前后对比。
    本模块把修复措施翻译成对阻力栅格的具体改动，重建电路网络、重算 28×28
    等效电阻矩阵与 PC，得到同一口径下的前后差。它同时允许反向情景——
    夹点被开发，用于回答"不保护会损失多少"。

三种干预方式（对应不同的工程语义）
  mode="road"   只把窗口内**道路像元**的阻力降到 floor。对应"在既有道路
                上方架桥/下方开涵洞"：土地性质没变，只新增一条通行结构。
                这是主修复情景。
  mode="window" 把整个窗口的阻力都降到 floor。对应"整片土地退建还绿"，
                是整窗移除口径（它衡量的是障碍本身的大小）。
  mode="pinch"  把夹点像元的阻力抬到建成区水平。这是**反事实**情景：
                假设夹点被开发，用来量化"保护的机会成本"。

一个必须说清的局限
    单点修复对全域 PC 的影响一定很小：一处 9 ha 的绿桥相对于 164 km² 的
    陆域微不足道，PC 的分子只包含经过该处的少数源地对。所以本模块同时
    报告"目标对的 R 降幅"与"高阻对数量的变化"，这两个指标对局部改动敏感，
    才是有决策价值的量；PC 的变化如实列出，不夸大。

依赖：numpy（网络求解委托 电路连通性，PC 委托 电路连通性）

对外 API：
  group_from_sources(resistance, sources)   构造组编号（源地短接 + 其余逐像元）
  apply_road(resistance, windows, barriers, floor)    道路像元降阻
  apply_window(resistance, windows, floor)            整窗降阻
  apply_encroach(resistance, mask, level)             反事实抬阻
  evaluate(resistance, group, ids, area_ha)           重算连通性
  pair_threshold(scale)                              功能连通阈值（m 概率 0.5）

"""

from collections import defaultdict

# 每条措施规格：
#   name     措施名称
#   unit     计量单位
#   cost     相对成本等级
#   form     工程形态说明（写进报告）
#   note     适用条件与限制
ROAD_MEASURE: dict[str, dict] = {
    "motorway": {
        "name": "上跨式生态廊道（绿桥）",
        "unit": "m² 桥面",
        "cost": "高",
        "form": "桥面宽 40 m、覆土 1.0–1.5 m，两端接现状林地",
        "note": "高速路基深、管线密，下穿不可行；需与高速管理单位协调",
    },
    "trunk": {
        "name": "上跨式生态廊道（绿桥）",
        "unit": "m² 桥面",
        "cost": "高",
        "form": "桥面宽 40 m、覆土 1.0 m，跨越快速路主线与辅道",
        "note": "快速路车速高，需设诱导设施防动物上路",
    },
    "primary": {
        "name": "生态箱涵",
        "unit": "处",
        "cost": "中高",
        "form": "箱涵净空 4.0×3.0 m，间距 400–600 m",
        "note": "需保证涵底不积水、进出口有向导绿篱",
    },
    "secondary": {
        "name": "下穿式生态通道",
        "unit": "处",
        "cost": "中",
        "form": "通道净宽 6 m、净高 3 m，或利用桥下空间改造",
        "note": "优先利用既有桥下净空，成本可降一半",
    },
    "tertiary": {
        "name": "路面生态化改造",
        "unit": "m",
        "cost": "低",
        "form": "限速 30 km/h、增设减速带与绿篱断口连通",
        "note": "不需结构物，适合成片推进",
    },
    "residential": {
        "name": "路面生态化改造",
        "unit": "m",
        "cost": "低",
        "form": "限速 30 km/h、绿化带断口连通",
        "note": "与社区微改造捆绑实施，边际成本极低",
    },
    "unclassified": {
        "name": "路面生态化改造",
        "unit": "m",
        "cost": "低",
        "form": "绿化带断口连通",
        "note": "等级不明，按支路处理",
    },
}

# 结构物族：同一族在一个窗口内只出一类措施
FAMILY = {
    "motorway": "bridge",
    "trunk": "bridge",
    "primary": "culvert",
    "secondary": "underpass",
    "tertiary": "eco",
    "residential": "eco",
    "unclassified": "eco",
}

COST_ORDER = {"低": 1, "中": 2, "中高": 3, "高": 4}

# 绿桥桥面沿道路方向的宽度（m）。40 m 是工程实践中较常见的桥面宽度，
# 小于 30 m 时林缘种难以穿越，大于 60 m 则造价陡增而效益不再线性增长。
DECK_WIDTH_M = 40.0
# 跨越长度 = 最宽道路全宽 + 余量（路肩、边坡、绿化退界）
CROSS_MARGIN_M = 40.0
# 复合断面系数：窗口内同时有 ≥2 条快速路/高速时，跨越长度按此放大
COMPOSITE_FACTOR = 1.4
# 箱涵间距（m）与下穿通道间距（m）
CULVERT_SPACING_M = 500.0
UNDERPASS_SPACING_M = 400.0


def _base_class(highway: str) -> str:
    """把 motorway_link / trunk_link 等匝道归并到主路等级。

    匝道与主线同属一个硬质切割面，单独统计会低估跨越宽度。
    """
    hw = str(highway)
    return hw[:-5] if hw.endswith("_link") else hw


def _segment_lengths(window_poly, roads: list[dict],
                     min_length_m: float = 40.0) -> list[dict]:
    """窗口内每条道路（按 way 计）的相交长度。"""
    out = []
    for r in roads:
        g = r["geom"]
        if not g.intersects(window_poly):
            continue
        seg = g.intersection(window_poly)
        if seg.is_empty:
            continue
        ln = float(seg.length)
        if ln < min_length_m:
            continue
        cls = _base_class(r["highway"])
        if cls not in ROAD_MEASURE:
            continue
        out.append({
            "road_class": cls,
            "road_name": (r["props"].get("name") or "").strip(),
            "length_m": round(ln, 0),
        })
    return out


def _merge_anon(segments: list[dict]) -> list[dict]:
    """把无名路段并入同等级最长的那条具名路段。

    无名段绝大多数是匝道、辅路与小区内部路，与主路属同一处断面。若各自
    成条，同一处立交会被算成两座桥。没有同名具名段的等级，保留"（未命名）"。
    """
    named: dict[tuple[str, str], float] = defaultdict(float)
    anon: dict[str, float] = defaultdict(float)
    for s in segments:
        if s["road_name"]:
            named[(s["road_class"], s["road_name"])] += s["length_m"]
        else:
            anon[s["road_class"]] += s["length_m"]

    merged = [{"road_class": c, "road_name": n, "length_m": ln}
              for (c, n), ln in named.items()]
    for c, ln in anon.items():
        same = [m for m in merged if m["road_class"] == c]
        if same:
            # 并到该等级最长的具名路段上（视为其延续）
            max(same, key=lambda m: m["length_m"])["length_m"] += ln
        else:
            merged.append({"road_class": c, "road_name": "（未命名）",
                           "length_m": ln})
    return merged


def window_measures(window_poly, roads: list[dict], road_rules: dict,
                    min_length_m: float = 40.0) -> list[dict]:
    """生成一个断点窗口内的措施清单（按结构物聚合，一个族一条）。

    参数:
        window_poly: shapely 面（断点窗口）
        roads:       roads.load_roads() 的输出，每项含 geom / highway / props
        road_rules:  {highway: {"strength": ..., "half_width_m": ...}}
        min_length_m: 短于该长度的路段忽略（多为路口碎段）

    返回:
        [{family, measure, unit, quantity, quantity_txt, cost, form, note,
          roads: [{road_class, road_name, length_m}], length_m, span_m}, ...]
        按成本等级从高到低排序。
    """
    merged = _merge_anon(_segment_lengths(window_poly, roads, min_length_m))
    if not merged:
        return []

    by_family: dict[str, list[dict]] = defaultdict(list)
    for m in merged:
        by_family[FAMILY[m["road_class"]]].append(m)

    out: list[dict] = []
    for fam, items in by_family.items():
        # 该族内取等级最高的那类作为措施规格（bridge 用 motorway > trunk）
        top_cls = max(items, key=lambda d: _rank_class(d["road_class"]))["road_class"]
        spec = ROAD_MEASURE[top_cls]
        total_len = sum(d["length_m"] for d in items)

        if fam == "bridge":
            widths = [road_rules.get(d["road_class"], {})
                      .get("half_width_m", 30.0) * 2.0 for d in items]
            span = max(widths) + CROSS_MARGIN_M
            n_distinct = len({d["road_name"] for d in items if d["road_name"]})
            if n_distinct >= 2:
                span *= COMPOSITE_FACTOR
            qty = span * DECK_WIDTH_M
            txt = f"1 座，跨度 {span:.0f} m × 桥面 {DECK_WIDTH_M:.0f} m"
        elif fam == "culvert":
            n = max(1, int(round(total_len / CULVERT_SPACING_M)))
            span, qty = 0.0, float(n)
            txt = f"{n} 处，沿线 {total_len:.0f} m"
        elif fam == "underpass":
            n = max(1, int(round(total_len / UNDERPASS_SPACING_M)))
            span, qty = 0.0, float(n)
            txt = f"{n} 处，沿线 {total_len:.0f} m"
        else:
            span, qty = 0.0, total_len
            txt = f"{total_len:.0f} m"

        out.append({
            "family": fam,
            "measure": spec["name"],
            "unit": spec["unit"],
            "quantity": round(qty, 1),
            "quantity_txt": txt,
            "cost": spec["cost"],
            "form": spec["form"],
            "note": spec["note"],
            "length_m": round(total_len),
            "span_m": round(span),
            "roads": sorted(items, key=lambda d: -d["length_m"]),
        })

    out.sort(key=lambda d: (-COST_ORDER[d["cost"]], -d["length_m"]))
    return out


def _rank_class(cls: str) -> int:
    """道路等级排序值（越大越重要），用于族内选代表规格。"""
    return {"motorway": 7, "trunk": 6, "primary": 5, "secondary": 4,
            "tertiary": 3, "residential": 2, "unclassified": 1}.get(cls, 0)


def road_detail(window_poly, roads: list[dict],
                min_length_m: float = 40.0) -> list[dict]:
    """窗口内逐路段明细（未合并），供附录表格核查。"""
    seg = _segment_lengths(window_poly, roads, min_length_m)
    seg.sort(key=lambda d: (-_rank_class(d["road_class"]), -d["length_m"]))
    return seg


def summarize(measures: list[dict]) -> dict:
    """把一个窗口的措施清单压成可排序的摘要。

    返回:
        {n_measures, deck_m2, n_culvert, n_underpass, eco_length_m,
         max_cost, cost_sum, measures_txt}
        cost_sum 是成本等级数值之和，仅用于**同类型措施之间的相对比较**，
        不能当货币用。
    """
    if not measures:
        return {"n_measures": 0, "max_cost": "—", "cost_sum": 0}
    costs = [COST_ORDER.get(m["cost"], 0) for m in measures]
    inv = {v: k for k, v in COST_ORDER.items()}
    return {
        "n_measures": len(measures),
        "deck_m2": round(sum(m["quantity"] for m in measures
                             if m["family"] == "bridge")),
        "n_culvert": int(sum(m["quantity"] for m in measures
                             if m["family"] == "culvert")),
        "n_underpass": int(sum(m["quantity"] for m in measures
                               if m["family"] == "underpass")),
        "eco_length_m": round(sum(m["quantity"] for m in measures
                                  if m["family"] == "eco")),
        "max_cost": inv[max(costs)],
        "cost_sum": sum(costs),
        "measures_txt": "；".join(m["measure"] for m in measures),
    }


import numpy as np

from . import circuit
from . import circuit as pc


def group_from_sources(resistance: np.ndarray, sources: np.ndarray) -> np.ndarray:
    """构造组编号栅格：每个源地一个组（组内短接），其余每个像元独立成组。

    与 W3 主结果口径完全一致，这样情景之间的差只来自阻力改动，不来自
    口径变化。
    """
    n = int(sources.max())
    g = np.full(resistance.shape, -1, dtype=np.int32)
    is_src = (sources > 0) & (resistance > 0)
    free = (resistance > 0) & ~is_src
    g[is_src] = sources[is_src] - 1
    g[free] = n + np.arange(int(free.sum()), dtype=np.int32)
    return g


def _window_pixels(resistance: np.ndarray, transform, windows: list[dict]
                   ) -> list[np.ndarray]:
    """把窗口（中心坐标 + 边长）转成布尔掩膜列表。"""
    h, w = resistance.shape
    out = []
    for win in windows:
        x, y, sz = float(win["x"]), float(win["y"]), float(win["size_m"])
        c0 = int(np.floor((x - sz / 2 - transform.c) / transform.a))
        c1 = int(np.ceil((x + sz / 2 - transform.c) / transform.a))
        r0 = int(np.floor((y + sz / 2 - transform.f) / transform.e))
        r1 = int(np.ceil((y - sz / 2 - transform.f) / transform.e))
        m = np.zeros((h, w), dtype=bool)
        m[max(0, r0):min(h, r1 + 1), max(0, c0):min(w, c1 + 1)] = True
        out.append(m)
    return out


def apply_road(resistance: np.ndarray, transform, windows: list[dict],
               barriers: np.ndarray, floor: float = 1.0) -> np.ndarray:
    """只降低窗口内**道路像元**的阻力（架桥 / 开涵洞的物理含义）。

    为什么只改道路像元：
        绿桥不是在整片 300 m 见方里铺绿地，而是在道路断面上开一个口子。
        若整窗降阻，等于假设"拆掉整片建成区"，改善率会被高估数倍。
    """
    r2 = resistance.copy()
    for m in _window_pixels(resistance, transform, windows):
        sel = m & (barriers > 0) & (r2 > 0)
        r2[sel] = np.minimum(r2[sel], floor)
    return r2


def apply_window(resistance: np.ndarray, transform, windows: list[dict],
                 floor: float = 1.0) -> np.ndarray:
    """整窗降阻（W3 口径）：衡量障碍本身的规模，不代表可实施的工程。"""
    r2 = resistance.copy()
    for m in _window_pixels(resistance, transform, windows):
        sel = m & (r2 > 0)
        r2[sel] = np.minimum(r2[sel], floor)
    return r2


def apply_encroach(resistance: np.ndarray, mask: np.ndarray,
                   level: float = 25.0) -> np.ndarray:
    """反事实：把 mask 处阻力抬到建成区水平（夹点被开发）。

    level=25 对应本项目阻力面里"高强度建成区"的量级（实测建成区中位约 20，
    p90 约 30），代表把绿地改成硬质铺装后的状态。
    """
    r2 = resistance.copy()
    sel = mask & (r2 > 0)
    r2[sel] = np.maximum(r2[sel], level)
    return r2


def pair_threshold(scale: float) -> float:
    """功能连通阈值：使移动概率 p = exp(-R/scale) 恰为 0.5 的 R。"""
    return float(scale * np.log(2.0))


def evaluate(resistance: np.ndarray, group: np.ndarray, ids: list[int],
             area_ha: np.ndarray, scale: float | None = None,
             high_thr: float | None = None) -> dict:
    """给定阻力面，重算等效电阻矩阵、PC 与功能连通对数。

    参数:
        group: group_from_sources 的输出。**必须与基线用同一份**——阻力
               只降不升时有效像元不变，组编号天然一致。
        scale: dPC 的概率尺度；None 时由 pc.dpc 按中位数自动定标。情景
               对比必须传同一个 scale，否则 PC 不可比。
        high_thr: "高阻对"的阈值。**必须是基线的中位数 ×2 并原样传下来**，
               不能每次按各自中位数重算——中位数本身会随情景移动，用
               动态阈值会出现"修完之后高阻对反而变多"的假象（实测踩过）。

    返回:
        {reff(ndarray), pc, scale, n_connected, thr, mean_reff,
         median_reff, high_thr, n_high, dpc, pc_without}
    """
    net = circuit.build_network(resistance, group=group)
    basis = circuit.SolveBasis(net)
    n = len(ids)
    rb = basis.reff_matrix(list(range(n)))

    tab = pc.dpc(rb, area_ha, scale=scale)
    s = float(tab["scale"])
    thr = pair_threshold(s)
    iu = np.triu_indices(n, 1)
    off = rb[iu]
    finite = off[np.isfinite(off)]
    med = float(np.median(finite)) if finite.size else float("nan")
    if high_thr is None:
        high_thr = 2.0 * med
    return {
        "reff": rb,
        "pc": float(tab["pc"]),
        "scale": s,
        "thr": thr,
        "n_connected": int((finite <= thr).sum()),
        "n_pairs": int(finite.size),
        "mean_reff": float(finite.mean()) if finite.size else float("nan"),
        "median_reff": med,
        "high_thr": float(high_thr),
        "n_high": int((finite >= high_thr).sum()) if finite.size else 0,
        "dpc": tab["dpc"],
        "pc_without": tab["pc_without"],
    }
