"""端到端合成数据测试：不依赖外部数据，验证九个阶段可串联并产出成果。"""

import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin

from 蓝绿连通性.流水线 import Pipeline


def _write_tif(path: Path, arr: np.ndarray, transform, crs="EPSG:32650"):
    with rasterio.open(path, "w", driver="GTiff", height=arr.shape[0], width=arr.shape[1],
                       count=1, dtype=str(arr.dtype), crs=crs, transform=transform,
                       nodata=0, compress="lzw") as ds:
        ds.write(arr, 1)


def test_full_pipeline_synthetic(tmp_path):
    res = 30.0
    h = w = 100
    transform = from_origin(0, h * res, res, res)
    crs = "EPSG:32650"

    # 土地覆盖：左右两片林地（源地），中间建成带与一条纵向主干道
    lc = np.full((h, w), 3, dtype=np.int32)       # 3 built
    lc[20:80, 8:44] = 1                           # 1 forest 左
    lc[20:80, 56:92] = 1                          # 1 forest 右
    lc[15:85, 5:8] = 2                            # 2 grass
    lc[15:85, 92:95] = 2
    lc[0:10, :] = 4                               # 4 water
    mask = np.ones((h, w), dtype=np.float32)
    mask[0:5, :] = 0                              # 北部无效
    pop = np.where(mask > 0, 1.0, 0.0).astype(np.float32)

    data = tmp_path / "data"
    data.mkdir()
    _write_tif(data / "lc.tif", lc, transform, crs)
    _write_tif(data / "mask.tif", mask, transform, crs)
    _write_tif(data / "pop.tif", pop, transform, crs)

    # 道路：工作坐标系（geographic 配成与 work 相同，load_roads 变换为恒等）
    road = {
        "type": "FeatureCollection",
        "features": [{
            "type": "Feature",
            "properties": {"highway": "primary", "name": "Test Road"},
            "geometry": {"type": "LineString",
                         "coordinates": [[1500.0, 200.0], [1500.0, 2800.0]]},
        }],
    }
    (data / "roads.geojson").write_text(json.dumps(road), encoding="utf-8")

    cfg = {
        "project": {"name": "synthetic"},
        "paths": {"output_dir": str(tmp_path / "out"),
                  "landcover": str(data / "lc.tif"),
                  "study_mask": str(data / "mask.tif"),
                  "population": str(data / "pop.tif"),
                  "roads": str(data / "roads.geojson")},
        "crs": {"work": crs, "geographic": crs},
        "grid": {"res_m": res},
        "landcover": {"classes": {1: "forest", 2: "grass", 3: "built", 4: "water"},
                      "green": [1, 2], "built": [3], "water": [4], "barren": []},
        "mspa": {"edge_width_m": 30.0, "min_patch_m2": 900.0, "fill_factor": 10.0,
                 "min_core_m2": 9000.0},
        "sources": {"min_area_ha": 10.0, "min_inner_radius_m": 60.0,
                    "min_inner_ratio": 0.2, "max_n": 10},
        "resistance": {"mode": "factors", "base": 1.0,
                       "factors": {"impervious": 2.0, "road": 1.5},
                       "road_rules": {"primary": {"strength": 0.85, "half_width_m": 20.0}}},
        "circuit": {"diagonal": False, "source_caliber": "patch", "r_scale": None},
        "corridor": {"current_breaks_pct": [75, 90, 95, 99],
                     "pinch_current_pct": 90.0, "pinch_res_low_pct": 40.0,
                     "pinch_res_high_pct": 90.0},
        "barrier": {"n_windows": 3, "min_dist_px": 5,
                    "window_sizes_m": [120.0, 240.0], "removal_floor": 1.0, "top_k": 2},
        "width": {"chunk_step_m": 300.0,
                  "tiers": [{"name": "A", "min_class": 2, "width_m": 60.0, "buffer_m": 10.0},
                            {"name": "B", "min_class": 0, "width_m": 30.0, "buffer_m": 0.0}]},
        "service": {"radius_m": 150.0},
        "scenario": {"repair_floor": 1.0, "encroach_resistance": 25.0},
    }

    pipe = Pipeline(cfg, output_dir=tmp_path / "out")
    summary = pipe.run()
    out = tmp_path / "out"
    logs = out / "日志"

    # 各阶段均产出摘要（日志文件名按阶段对应）
    stage_logs = {
        "prepare": "数据准备.json", "mspa": "形态格局.json",
        "resistance": "阻力面.json", "circuit": "电路求解.json",
        "corridor": "廊道断点.json", "barrier": "断点摘要.json",
        "plan": "修复方案.json", "scenario": "情景汇总.json",
        "service": "服务人口.json",
    }
    for stage in Pipeline.STAGES:
        assert stage in summary["results"], stage
        assert (logs / stage_logs[stage]).exists(), stage
    # 源地应为左右两片林地
    mspa_stats = summary["results"]["mspa"]
    assert mspa_stats["n_sources"] == 2
    c = summary["results"]["circuit"]
    assert 0 < c["pc"] <= 1
    assert c["n_sources"] == 2 and c["n_pairs"] == 1
    # 规划廊道 1 条
    assert summary["results"]["corridor"]["lcp"]["n"] == 1
    # 断点至少选出 2 处
    assert len(summary["results"]["barrier"]["top"]) == 2
    # 修复后 PC 不低于基线
    scen = summary["results"]["scenario"]
    base_pc = scen["base"]["pc"]
    assert any(s["pc"] >= base_pc for s in scen["cumulative"])
    # 服务评估有覆盖
    assert summary["results"]["service"]["coverage"]["pop_covered"] > 0
    # 关键文件存在
    for name in ("处理结果/等效电阻矩阵.npy", "矢量/廊道轴线.geojson",
                 "矢量/断点窗口.geojson", "矢量/修复带宽面.geojson",
                 "日志/配置记录.yaml", "日志/斑块重要性.csv", "日志/断点窗口.csv"):
        assert (out / name).exists(), name
