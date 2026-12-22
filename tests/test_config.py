"""配置模板与校验逻辑测试。"""

from pathlib import Path

from green_connectivity import cli
from green_connectivity.config import (load_config, validate_config,
                                       require_complete, ConfigError)
from green_connectivity.config import _get, _is_blank


ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "configs" / "config.template.yaml"


def test_template_is_blank():
    cfg = load_config(TEMPLATE)
    assert _is_blank(_get(cfg, "paths.landcover"))
    assert _is_blank(_get(cfg, "crs.work"))
    assert _is_blank(_get(cfg, "mspa.edge_width_m"))


def test_template_lists_missing_fields():
    cfg = load_config(TEMPLATE)
    res = validate_config(cfg)
    assert not res["ok"]
    assert "paths.landcover" in res["missing"]
    assert "mspa.edge_width_m" in res["missing"]
    # 模板本身不应有非法取值
    assert not res["errors"]


def _minimal_cfg():
    return {
        "paths": {"output_dir": "out", "landcover": "lc.tif"},
        "crs": {"work": "EPSG:32650"},
        "grid": {"res_m": 30.0},
        "landcover": {"classes": {"1": "forest"}, "green": [1]},
        "mspa": {"edge_width_m": 30.0, "min_patch_m2": 1000.0,
                 "fill_factor": 10.0, "min_core_m2": 10000.0},
        "sources": {"min_area_ha": 10.0, "min_inner_radius_m": 90.0,
                    "min_inner_ratio": 0.25, "max_n": 30},
        "resistance": {"mode": "landcover", "base": 1.0,
                       "landcover_table": {"forest": 1.0}},
        "circuit": {"source_caliber": "patch"},
        "corridor": {"current_breaks_pct": [75, 90, 97, 99],
                     "pinch_current_pct": 97.0, "pinch_res_low_pct": 25.0,
                     "pinch_res_high_pct": 90.0},
        "barrier": {"n_windows": 5, "min_dist_px": 10,
                    "window_sizes_m": [300, 600], "removal_floor": 1.0,
                    "top_k": 3},
        "width": {"chunk_step_m": 1000.0,
                  "tiers": [{"name": "A", "min_class": 3, "width_m": 100,
                             "buffer_m": 20}]},
        "service": {"radius_m": 500.0},
        "scenario": {"repair_floor": 1.0, "encroach_resistance": 25.0},
    }


def test_complete_config_passes():
    cfg = _minimal_cfg()
    res = validate_config(cfg)
    assert res["ok"], res


def test_invalid_values_reported():
    cfg = _minimal_cfg()
    cfg["resistance"]["mode"] = "something"
    cfg["mspa"]["edge_width_m"] = -1
    cfg["corridor"]["current_breaks_pct"] = [90, 75]
    res = validate_config(cfg)
    assert not res["ok"]
    assert any("resistance.mode" in e for e in res["errors"])
    assert any("edge_width_m" in e for e in res["errors"])
    assert any("升序" in e for e in res["errors"])


def test_require_complete_raises_with_missing():
    cfg = _minimal_cfg()
    cfg["paths"]["landcover"] = ""
    try:
        require_complete(cfg)
    except ConfigError as e:
        assert "paths.landcover" in e.missing
    else:
        raise AssertionError("应抛出 ConfigError")


def test_cli_check_template():
    assert cli.main(["check", "-c", str(TEMPLATE)]) == 0
    assert cli.main(["check", "-c", str(TEMPLATE), "--strict"]) == 2
