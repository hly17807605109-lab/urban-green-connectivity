"""配置加载与校验：所有路径、数据语义、算法参数均来自 YAML 配置文件。

设计原则
--------
1. 本包不含任何具体研究区的常量。数据在哪、类值如何解释、阈值取多少，
   一律由调用方通过配置文件给出；同一份代码可直接换研究区、换分辨率。
2. 模板配置（configs/config.template.yaml）中数据路径与参数全部留空。
   `validate_config()` 会列出所有尚未填写的必填项，`run` 子命令在配置
   不完整时拒绝启动，避免用默认值静默跑出一套不可比的结果。
3. 只依赖标准库与 PyYAML。校验错误聚合为 ConfigError，一次列出全部缺失项。

对外 API
--------
  ConfigError                    配置错误（含缺失项清单）
  load_config(path)              读取 YAML → dict
  validate_config(cfg)           返回校验结果（missing / errors / warnings）
  require_complete(cfg)          校验不通过时抛 ConfigError
  save_config(cfg, path)         写回 YAML（便于记录本次运行的参数快照）
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    """配置文件不完整或取值不合法。"""

    def __init__(self, message: str, missing: list[str] | None = None,
                 errors: list[str] | None = None):
        super().__init__(message)
        self.missing = missing or []
        self.errors = errors or []


# 必填项：路径为点号分隔的键。模板中全部留空。
REQUIRED_FIELDS: list[str] = [
    "paths.output_dir",
    "paths.landcover",
    "crs.work",
    "grid.res_m",
    "landcover.classes",
    "landcover.green",
    "mspa.edge_width_m",
    "mspa.min_patch_m2",
    "mspa.fill_factor",
    "mspa.min_core_m2",
    "sources.min_area_ha",
    "sources.min_inner_radius_m",
    "sources.min_inner_ratio",
    "sources.max_n",
    "resistance.mode",
    "resistance.base",
    "circuit.source_caliber",
    "corridor.current_breaks_pct",
    "corridor.pinch_current_pct",
    "corridor.pinch_res_low_pct",
    "corridor.pinch_res_high_pct",
    "barrier.n_windows",
    "barrier.min_dist_px",
    "barrier.window_sizes_m",
    "barrier.removal_floor",
    "barrier.top_k",
    "width.chunk_step_m",
    "width.tiers",
    "service.radius_m",
    "scenario.repair_floor",
    "scenario.encroach_resistance",
]

# 条件必填：由其它字段的取值决定
MODE_REQUIRED: dict[str, list[str]] = {
    "landcover": ["resistance.landcover_table"],
    "factors": ["resistance.factors"],
}


def _get(cfg: dict, dotted: str, default: Any = None) -> Any:
    cur: Any = cfg
    for key in dotted.split("."):
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur


def _is_blank(value: Any) -> bool:
    """空字符串、None、空列表、空字典均视为"未填写"。"""
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    if isinstance(value, (list, tuple, dict)):
        return len(value) == 0
    return False


def load_config(path: str | Path) -> dict:
    """读取 YAML 配置；保留原始结构，不做任何默认值填充。"""
    p = Path(path)
    if not p.exists():
        raise ConfigError(f"配置文件不存在：{p}")
    with p.open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ConfigError(f"配置文件顶层必须是映射：{p}")
    return cfg


def validate_config(cfg: dict) -> dict:
    """校验配置完整性。

    返回:
        {"missing": [键...], "errors": [说明...], "warnings": [说明...],
         "ok": bool}
    """
    missing: list[str] = []
    errors: list[str] = []
    warnings: list[str] = []

    for key in REQUIRED_FIELDS:
        if _is_blank(_get(cfg, key)):
            missing.append(key)

    # 条件必填
    mode = _get(cfg, "resistance.mode", "")
    if mode:
        if mode not in MODE_REQUIRED:
            errors.append("resistance.mode 仅支持 'landcover' 或 'factors'，"
                          f"当前为 {mode!r}")
        else:
            for key in MODE_REQUIRED[mode]:
                if _is_blank(_get(cfg, key)):
                    missing.append(key)

    # 数值范围与类型检查（仅在已填时做）
    def _num(key: str, positive: bool = True, minimum: float | None = None):
        v = _get(cfg, key)
        if v is None or isinstance(v, bool) or not isinstance(v, (int, float)):
            if not _is_blank(v):
                errors.append(f"{key} 应为数值，当前为 {v!r}")
            return
        if positive and v <= 0:
            errors.append(f"{key} 应大于 0，当前为 {v}")
        if minimum is not None and v < minimum:
            errors.append(f"{key} 应不小于 {minimum}，当前为 {v}")

    for key in ("grid.res_m", "mspa.edge_width_m", "mspa.min_patch_m2",
                "mspa.fill_factor", "mspa.min_core_m2", "sources.min_area_ha",
                "sources.min_inner_radius_m", "barrier.removal_floor",
                "width.chunk_step_m", "service.radius_m",
                "scenario.repair_floor", "scenario.encroach_resistance"):
        _num(key)
    for key in ("sources.max_n", "barrier.n_windows", "barrier.min_dist_px",
                "barrier.top_k"):
        v = _get(cfg, key)
        if v is not None and (not isinstance(v, int) or isinstance(v, bool) or v <= 0):
            if not _is_blank(v):
                errors.append(f"{key} 应为正整数，当前为 {v!r}")

    # 分位阈值范围
    def _pct(key: str):
        v = _get(cfg, key)
        if v is None or _is_blank(v):
            return
        if isinstance(v, (int, float)) and not (0 <= v <= 100):
            errors.append(f"{key} 应在 0–100 之间，当前为 {v}")
        if isinstance(v, list) and any(not (0 <= x <= 100) for x in v):
            errors.append(f"{key} 的元素应在 0–100 之间，当前为 {v}")

    for key in ("corridor.pinch_current_pct", "corridor.pinch_res_low_pct",
                "corridor.pinch_res_high_pct"):
        _pct(key)
    if isinstance(_get(cfg, "corridor.current_breaks_pct"), list):
        _pct("corridor.current_breaks_pct")
        brk = _get(cfg, "corridor.current_breaks_pct")
        if brk and brk != sorted(brk):
            errors.append("corridor.current_breaks_pct 必须升序排列")

    # 权重与阻力表
    factors = _get(cfg, "resistance.factors")
    if isinstance(factors, dict) and factors:
        for k, v in factors.items():
            if not isinstance(v, (int, float)) or isinstance(v, bool) or v < 0:
                errors.append(f"resistance.factors.{k} 应为非负数值，当前为 {v!r}")
        allowed = {"impervious", "road", "population", "slope"}
        extra = set(factors) - allowed
        if extra:
            errors.append(f"resistance.factors 含未知因子：{sorted(extra)}；"
                          f"可选 {sorted(allowed)}")

    table = _get(cfg, "resistance.landcover_table")
    if isinstance(table, dict) and table:
        for k, v in table.items():
            if not isinstance(v, (int, float)) or isinstance(v, bool) or v <= 0:
                errors.append(f"resistance.landcover_table.{k} 应为正数，当前为 {v!r}")

    widths = _get(cfg, "width.tiers")
    if isinstance(widths, list) and widths:
        for i, tier in enumerate(widths):
            if not isinstance(tier, dict):
                errors.append(f"width.tiers[{i}] 应为映射")
                continue
            for k in ("name", "min_class", "width_m", "buffer_m"):
                if k not in tier or _is_blank(tier[k]):
                    errors.append(f"width.tiers[{i}] 缺少字段 {k}")
            for k in ("width_m", "buffer_m"):
                v = tier.get(k)
                if v is not None and (not isinstance(v, (int, float)) or v < 0):
                    errors.append(f"width.tiers[{i}].{k} 应为非负数，当前为 {v!r}")

    if _get(cfg, "circuit.source_caliber") not in (None, "", "patch"):
        errors.append("circuit.source_caliber 当前仅支持 'patch'（整块短接口径）")

    if mode == "factors":
        fac = _get(cfg, "resistance.factors") or {}
        if "road" in fac:
            for key in ("resistance.road_rules", "paths.roads"):
                if _is_blank(_get(cfg, key)):
                    missing.append(key)
        if "slope" in fac:
            for key in ("resistance.slope_cap_deg", "resistance.slope_median_size", "paths.dem"):
                if _is_blank(_get(cfg, key)):
                    missing.append(key)
        if "population" in fac:
            for key in ("resistance.population_percentile", "paths.population"):
                if _is_blank(_get(cfg, key)):
                    missing.append(key)
        if "impervious" in fac and _is_blank(_get(cfg, "paths.impervious_ratio")):
            warnings.append("未提供 paths.impervious_ratio，将用 landcover 中 built 类像元比例代替")

    if _is_blank(_get(cfg, "paths.boundary")) and _is_blank(_get(cfg, "paths.study_mask")):
        warnings.append("未提供边界或有效区掩膜，将默认以 landcover>0 作为研究区")

    return {"missing": missing, "errors": errors, "warnings": warnings,
            "ok": not missing and not errors}


def require_complete(cfg: dict) -> None:
    """配置不完整或不合法时抛出 ConfigError（一次列出全部问题）。"""
    result = validate_config(cfg)
    if not result["ok"]:
        lines: list[str] = []
        if result["missing"]:
            lines.append("以下必填项尚未填写：\n  - " + "\n  - ".join(result["missing"]))
        if result["errors"]:
            lines.append("以下取值不合法：\n  - " + "\n  - ".join(result["errors"]))
        raise ConfigError("\n".join(lines), missing=result["missing"],
                          errors=result["errors"])


def snapshot(cfg: dict) -> dict:
    """返回配置的深拷贝，供流水线写入运行快照。"""
    return copy.deepcopy(cfg)


def save_config(cfg: dict, path: str | Path) -> None:
    """把配置写回 YAML（运行时会连参数快照一起落盘，便于复现）。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)


def resolve_path(cfg: dict, dotted: str) -> Path | None:
    """读取配置中的路径项并返回 Path；未填返回 None。"""
    v = _get(cfg, dotted)
    if _is_blank(v):
        return None
    return Path(str(v)).expanduser().resolve()


def get(cfg: dict, dotted: str, default: Any = None) -> Any:
    """按点号路径取值（对外导出，便于流水线读取嵌套配置）。"""
    return _get(cfg, dotted, default)
