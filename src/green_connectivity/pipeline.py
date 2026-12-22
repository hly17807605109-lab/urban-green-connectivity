"""配置驱动的流水线：把各分析模块串成可复现的七步链路。

流程
----
  01 prepare     读取并统一网格：分类栅格、研究区掩膜、不透水面率、
                 道路阻隔、坡度、人口；写出 processed/ 下的标准输入。
  02 mspa        绿地前景 → MSPA → 核心斑块 → 源地筛选与形态指标。
  03 resistance  按配置合成阻力面（地类表或四因子指数模型）。
  04 circuit     整块短接口径构网、等效电阻矩阵、累积电流、PC 与 dPC。
  05 corridor    电流分级、夹点/瓶颈、最小生成树 + 最小成本路径廊道。
  06 barrier     瓶颈指数取窗心，逐窗移除并重算等效电阻，按单位面积
                 改善率排序断点。
  07 plan        按电流等级给廊道分档定宽、落位带宽面、统计用地构成与
                 可腾退用地。
  08 scenario    修复措施清单、单点/累积/敏感性/反事实情景重算、可加性。
  09 service     廊道缓冲服务人口与分区覆盖率（需人口与分区栅格）。

所有阈值、路径、类值语义均来自配置；本模块不含任何具体研究区的常量。
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.warp import Resampling
from scipy.sparse.csgraph import minimum_spanning_tree
from shapely.geometry import LineString, Point, box, mapping, shape
from shapely.ops import unary_union

from . import (
    circuit,
    corridor,
    design,
    geo_io,
    landcover as lc_mod,
    mspa as mspa_mod,
    qa,
    resistance as res_mod,
    roads as roads_mod,
    scenario as scen_mod,
    service as svc_mod,
    sources as src_mod,
    terrain,
)
from .config import ConfigError, get, resolve_path, save_config, snapshot


class Pipeline:
    """按配置文件执行各阶段；每个 stage 都可独立调用。"""

    def __init__(self, cfg: dict, output_dir: str | Path | None = None):
        self.cfg = cfg
        out = output_dir if output_dir is not None else get(cfg, "paths.output_dir")
        if not out:
            raise ConfigError("未指定输出目录（paths.output_dir）")
        self.out = Path(str(out)).expanduser().resolve()
        self.dir_processed = self.out / "processed"
        self.dir_logs = self.out / "logs"
        self.dir_vectors = self.out / "vectors"
        for d in (self.dir_processed, self.dir_logs, self.dir_vectors):
            d.mkdir(parents=True, exist_ok=True)
        self.crs = str(get(cfg, "crs.work"))
        self.crs_geog = str(get(cfg, "crs.geographic", "EPSG:4326"))
        self.res = float(get(cfg, "grid.res_m"))
        self._grid_info: dict | None = None

    # ------------------------------------------------------------------ 基础
    def _log(self, name: str, data: dict) -> Path:
        p = self.dir_logs / name
        p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        return p

    def _write(self, name: str, arr: np.ndarray, transform, nodata: float = 0.0) -> Path:
        p = self.dir_processed / name
        geo_io.write_geotiff(str(p), arr, transform, crs=self.crs, nodata=nodata)
        return p

    def _read(self, name: str) -> tuple[np.ndarray, rasterio.Affine, rasterio.CRS]:
        with rasterio.open(self.dir_processed / name) as ds:
            return ds.read(1), ds.transform, ds.crs

    def _geo_path(self, key: str) -> Path:
        p = resolve_path(self.cfg, key)
        if p is None or not p.exists():
            raise ConfigError(f"输入文件不存在：{key} = {p}")
        return p

    def grid(self) -> dict:
        """确定分析网格（以参考栅格为准）并校验分辨率。"""
        if self._grid_info is not None:
            return self._grid_info
        ref = resolve_path(self.cfg, "grid.reference") or self._geo_path("paths.landcover")
        with rasterio.open(ref) as ds:
            transform, shape_, crs = ds.transform, (ds.height, ds.width), ds.crs
        res_x = abs(float(transform.a))
        res_y = abs(float(transform.e))
        if abs(res_x - self.res) > max(1e-6, self.res * 1e-4) or abs(res_y - self.res) > max(1e-6, self.res * 1e-4):
            raise ConfigError(
                f"参考栅格分辨率 {res_x:.3f}×{res_y:.3f} m 与 grid.res_m={self.res} 不一致；"
                "请先把参考栅格重采样到目标分辨率，或在 grid.reference 指定对齐的栅格。")
        self._grid_info = {
            "transform": transform, "shape": shape_,
            "crs": crs.to_string() if crs else self.crs,
            "res_m": self.res,
            "width": shape_[1], "height": shape_[0],
        }
        return self._grid_info

    def _resample(self, path: Path, resampling=Resampling.nearest,
                  src_nodata: float | None = 0.0) -> np.ndarray:
        g = self.grid()
        with rasterio.open(path) as ds:
            arr = ds.read(1).astype(np.float32)
            src_tr, src_crs = ds.transform, ds.crs
        src_s = src_crs.to_string() if src_crs else self.crs
        if (arr.shape == g["shape"] and src_tr.almost_equals(g["transform"])
                and src_s == g["crs"]):
            return arr
        return geo_io.crop_to_grid(
            arr, src_tr, g["transform"], g["shape"], src_crs=src_s,
            dst_crs=g["crs"], src_nodata=src_nodata, resampling=resampling)

    def boundary_geom(self):
        """研究区边界几何（配置了 paths.boundary 时）；否则返回 None。"""
        p = resolve_path(self.cfg, "paths.boundary")
        if p is None:
            return None
        datum = str(get(self.cfg, "paths.boundary_datum", "") or "wgs84").lower()
        return geo_io.load_boundary(str(p), self.crs, datum=datum,
                                    crs_geog=self.crs_geog)

    # ================================================================== 01
    def prepare(self) -> dict:
        """统一输入网格，生成后续各步共用的标准栅格。"""
        t0 = time.time()
        g = self.grid()
        transform, shape_ = g["transform"], g["shape"]
        lc_path = self._geo_path("paths.landcover")
        lc = np.rint(self._resample(lc_path, Resampling.nearest, src_nodata=0)).astype(np.int32)

        # 研究区掩膜：优先级 study_mask > boundary > landcover>0
        mask_path = resolve_path(self.cfg, "paths.study_mask")
        if mask_path is not None and mask_path.exists():
            land = self._resample(mask_path, Resampling.nearest, src_nodata=0) > 0
        else:
            geom = self.boundary_geom()
            if geom is not None:
                land = rasterize([(geom, 1)], out_shape=shape_, transform=transform,
                                 fill=0, dtype="uint8").astype(bool)
            else:
                land = lc > 0
        lc = np.where(land, lc, 0).astype(np.int32)

        self._write("landcover.tif", lc.astype(np.float32), transform, nodata=0.0)
        self._write("study_mask.tif", land.astype(np.float32), transform, nodata=0.0)

        # 不透水面率：优先外部栅格；否则用 built 类像元的 0/1 掩膜
        built = list(get(self.cfg, "landcover.built", []) or [])
        ir_path = resolve_path(self.cfg, "paths.impervious_ratio")
        if ir_path is not None and ir_path.exists():
            imperv = self._resample(ir_path, Resampling.average, src_nodata=None)
        else:
            imperv = np.isin(lc, built).astype(np.float32)
        imperv = np.where(land, np.clip(imperv, 0, 1), 0.0).astype(np.float32)
        self._write("impervious_ratio.tif", imperv, transform, nodata=0.0)

        left, top = float(transform.c), float(transform.f)
        right = left + self.res * g["width"]
        bottom = top - self.res * g["height"]
        stats: dict = {
            "grid": {"width": g["width"], "height": g["height"], "res_m": self.res,
                     "bounds": [left, bottom, right, top]},
            "land_km2": round(float(land.sum()) * self.res ** 2 / 1e6, 3),
        }
        names = {int(k): str(v) for k, v in (get(self.cfg, "landcover.classes", {}) or {}).items()}
        if not names:
            raise ConfigError("landcover.classes 为空，无法解释分类栅格类值")
        stats["landcover"] = lc_mod.summarize_classes(lc[land], self.res, names) if land.any() else []

        # 道路阻隔
        roads_path = resolve_path(self.cfg, "paths.roads")
        rules = get(self.cfg, "resistance.road_rules", {}) or {}
        if roads_path is not None and roads_path.exists():
            roads = roads_mod.load_roads(str(roads_path), self.crs, self.crs_geog)
            geom = self.boundary_geom()
            if geom is not None:
                roads = roads_mod.clip_to(roads, geom)
            bar = roads_mod.barrier_grid(roads, transform, shape_, rules)
            self._write("road_barrier.tif", bar.astype(np.float32), transform, nodata=0.0)
            stats["roads"] = {
                "n_features": len(roads),
                "length_km": round(sum(r["geom"].length for r in roads) / 1000, 1),
                "by_class": roads_mod.length_by_class(roads, rules),
                "coverage_pct": roads_mod.coverage_stats(bar, land),
            }
        else:
            self._write("road_barrier.tif", np.zeros(shape_, dtype=np.float32), transform, nodata=0.0)
            stats["roads"] = None
        if "road" in (get(self.cfg, "resistance.factors", {}) or {}) and not rules:
            raise ConfigError("resistance.factors 含 road，但 resistance.road_rules 为空")

        # 坡度
        dem_path = resolve_path(self.cfg, "paths.dem")
        if dem_path is not None and dem_path.exists():
            dem = self._resample(dem_path, Resampling.bilinear, src_nodata=None)
            dem = np.nan_to_num(dem, nan=0.0).astype(np.float32)
            med = int(get(self.cfg, "resistance.slope_median_size", 1) or 1)
            slope = terrain.slope_smoothed(dem, self.res, self.res, median_size=med)
            slope = np.nan_to_num(slope, nan=0.0).astype(np.float32)
            self._write("slope_deg.tif", slope, transform, nodata=0.0)
            stats["slope_deg"] = {
                "median": round(float(np.median(slope[land])), 2) if land.any() else None,
                "p90": round(float(np.percentile(slope[land], 90)), 2) if land.any() else None,
                "median_filter": med,
            }
        else:
            self._write("slope_deg.tif", np.zeros(shape_, dtype=np.float32), transform, nodata=0.0)

        # 人口
        pop_path = resolve_path(self.cfg, "paths.population")
        if pop_path is not None and pop_path.exists():
            pop = self._resample(pop_path, Resampling.bilinear, src_nodata=None)
            pop = np.nan_to_num(pop, nan=0.0).astype(np.float32)
            pop = np.where(land, pop, 0.0)
            self._write("population.tif", pop, transform, nodata=0.0)
            stats["population"] = {"total": round(float(pop.sum()), 1)}
        else:
            self._write("population.tif", np.zeros(shape_, dtype=np.float32), transform, nodata=0.0)

        # 分区栅格
        sub_path = resolve_path(self.cfg, "paths.subdistrict")
        if sub_path is not None and sub_path.exists():
            sub = np.rint(self._resample(sub_path, Resampling.nearest, src_nodata=0)).astype(np.int32)
            self._write("subdistrict.tif", sub.astype(np.float32), transform, nodata=0.0)
            stats["subdistrict"] = {"n_zones": int(len(np.unique(sub[sub > 0])))}

        if land.any() and lc[land].max() > 0:
            stats["landcover_share_pct"] = {
                r["name"]: round(r["area_ha"] / 1e4 / max(stats["land_km2"], 1e-9) * 100, 2)
                for r in stats["landcover"]
            }
        stats["total_sec"] = round(time.time() - t0, 2)
        self._log("prepare.json", stats)
        return stats

    # ================================================================== 02
    def mspa(self) -> dict:
        """MSPA 格局、核心斑块与源地清单。"""
        t0 = time.time()
        lc, transform, _ = self._read("landcover.tif")
        land = self._read("study_mask.tif")[0] > 0
        lc = lc.astype(np.int32)
        names = {int(k): str(v) for k, v in (get(self.cfg, "landcover.classes", {}) or {}).items()}
        green_ids = [int(x) for x in get(self.cfg, "landcover.green", [])]
        min_patch = float(get(self.cfg, "mspa.min_patch_m2"))
        fill_factor = float(get(self.cfg, "mspa.fill_factor"))
        fg = lc_mod.green_mask(lc, green_ids, self.res, min_patch, fill_factor) & land

        ms = mspa_mod.run_mspa(fg, self.res, float(get(self.cfg, "mspa.edge_width_m")))
        self._write("mspa.tif", ms.astype(np.float32), transform, nodata=0.0)
        labels, n_core = mspa_mod.core_labels(ms, float(get(self.cfg, "mspa.min_core_m2")), self.res)

        # 可选：分区归属
        sub_names: dict[int, str] = {}
        street_grid = None
        try:
            sub = self._read("subdistrict.tif")[0].astype(np.int32)
            raw_names = get(self.cfg, "paths.subdistrict_names", {}) or {}
            sub_names = {int(k): str(v) for k, v in raw_names.items()}
            if sub_names and (sub > 0).any():
                street_grid = sub
        except (FileNotFoundError, rasterio.errors.RasterioIOError):
            pass

        metrics = src_mod.patch_metrics(labels, transform, self.res, street_grid, sub_names)
        sel = src_mod.select(
            metrics,
            min_ha=float(get(self.cfg, "sources.min_area_ha")),
            max_n=int(get(self.cfg, "sources.max_n")),
            min_inner_m=float(get(self.cfg, "sources.min_inner_radius_m")),
            min_inner_ratio=float(get(self.cfg, "sources.min_inner_ratio")),
        )
        if not sel:
            raise ValueError("按当前阈值筛不出源地，请检查 sources.* 参数")

        src = np.zeros(labels.shape, dtype=np.int32)
        pid_to_sid: dict[int, int] = {}
        for row in sel:
            pid_to_sid[int(row["id"])] = int(row["source_id"])
            src[labels == int(row["id"])] = int(row["source_id"])
        self._write("sources.tif", src.astype(np.float32), transform, nodata=0.0)

        # 源地多边形
        polys = src_mod.to_polygons(labels, transform, [int(r["id"]) for r in sel])
        feats = []
        by_pid = {int(r["id"]): r for r in sel}
        for item in polys:
            r = by_pid[int(item["id"])]
            feats.append({
                "type": "Feature",
                "geometry": mapping(item["geometry"]),
                "properties": {
                    "source_id": int(r["source_id"]), "patch_id": int(r["id"]),
                    "area_ha": r["area_ha"], "inner_radius_m": r["inner_radius_m"],
                    "inner_ratio": r["inner_ratio"], "street": r["street"],
                },
            })
        (self.dir_vectors / "sources.geojson").write_text(json.dumps(
            {"type": "FeatureCollection", "features": feats}, ensure_ascii=False),
            encoding="utf-8")

        # 源地清单 CSV
        cols = ["source_id", "patch_id", "area_ha", "perimeter_km", "shape_index",
                "inner_radius_m", "inner_ratio", "centroid_x", "centroid_y", "street"]
        with (self.dir_logs / "sources.csv").open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(cols)
            for r in sel:
                w.writerow([r["source_id"], r["id"], r["area_ha"], r["perimeter_km"],
                            r["shape_index"], r["inner_radius_m"], r["inner_ratio"],
                            r["centroid_xy"][0], r["centroid_xy"][1], r["street"] or ""])

        n_pix = self.res ** 2
        stats = {
            "green_km2": round(float(fg.sum()) * n_pix / 1e6, 3),
            "mspa_km2": {mspa_mod.MSPA_CLASSES[c]: round(float((ms == c).sum()) * n_pix / 1e6, 3)
                         for c in (1, 2, 3, 4, 7)},
            "n_core_ge_min": int(n_core),
            "n_sources": len(sel),
            "source_km2": round(float(src.astype(bool).sum()) * n_pix / 1e6, 3),
            "sources": [{"source_id": r["source_id"], "patch_id": r["id"],
                         "area_ha": r["area_ha"], "inner_radius_m": r["inner_radius_m"],
                         "inner_ratio": r["inner_ratio"]} for r in sel],
        }
        stats["total_sec"] = round(time.time() - t0, 2)
        self._log("mspa.json", stats)
        return stats

    # ================================================================== 03
    def resistance(self) -> dict:
        """合成综合阻力面（地类表或四因子指数模型）。"""
        t0 = time.time()
        lc, transform, _ = self._read("landcover.tif")
        lc = lc.astype(np.int32)
        land = self._read("study_mask.tif")[0] > 0
        names = {int(k): str(v) for k, v in (get(self.cfg, "landcover.classes", {}) or {}).items()}
        mode = str(get(self.cfg, "resistance.mode"))
        cfg_r = self.cfg["resistance"]
        factors_used: dict[str, np.ndarray] = {}
        corr = None

        if mode == "landcover":
            table = {str(k): float(v) for k, v in (cfg_r.get("landcover_table") or {}).items()}
            default = cfg_r.get("default_landcover_class") or None
            R = res_mod.from_landcover(lc, table, names, default_name=default)
            R = np.where(land, R, 0.0).astype(np.float32)
        elif mode == "factors":
            weights = {str(k): float(v) for k, v in (cfg_r.get("factors") or {}).items()}
            if "impervious" in weights:
                arr = self._read("impervious_ratio.tif")[0]
                factors_used["impervious"] = res_mod.ratio_factor(arr, 1.0)
            if "road" in weights:
                arr = self._read("road_barrier.tif")[0]
                factors_used["road"] = res_mod.ratio_factor(arr, 1.0)
            if "population" in weights:
                arr = self._read("population.tif")[0].astype(np.float32)
                factors_used["population"] = res_mod.density_factor(
                    arr, pct=float(get(self.cfg, "resistance.population_percentile", 99.0)),
                    mask=land)
            if "slope" in weights:
                arr = self._read("slope_deg.tif")[0].astype(np.float32)
                factors_used["slope"] = res_mod.slope_factor(
                    arr, cap_deg=float(get(self.cfg, "resistance.slope_cap_deg", 25.0)))
            R = res_mod.combine(factors_used, weights,
                                base=float(get(self.cfg, "resistance.base")), valid=land)
            if len(factors_used) >= 2:
                keys, mat = res_mod.correlation(factors_used, mask=land)
                corr = {"keys": keys, "matrix": [[round(float(x), 3) for x in row] for row in mat]}
        else:
            raise ConfigError(f"未知 resistance.mode: {mode}")

        valid_R = R[land]
        self._write("resistance.tif", R.astype(np.float32), transform, nodata=0.0)
        stats = {
            "mode": mode,
            "min": round(float(valid_R.min()), 3) if valid_R.size else None,
            "median": round(float(np.median(valid_R)), 3) if valid_R.size else None,
            "max": round(float(valid_R.max()), 3) if valid_R.size else None,
            "correlation": corr,
            "factor_means": {k: round(float(v[land].mean()), 3) for k, v in factors_used.items()},
        }
        stats["total_sec"] = round(time.time() - t0, 2)
        self._log("resistance.json", stats)
        return stats

    # ================================================================== 04
    def circuit(self) -> dict:
        """电路求解：等效电阻矩阵、累积电流、PC 与 dPC。"""
        t0 = time.time()
        R, transform, _ = self._read("resistance.tif")
        R = R.astype(np.float64)
        S = self._read("sources.tif")[0].astype(np.int32)
        land = self._read("study_mask.tif")[0] > 0
        ids = [int(v) for v in np.unique(S[S > 0])]
        n = len(ids)
        area_ha = np.array([float((S == sid).sum()) * self.res ** 2 / 1e4 for sid in ids])
        group = scen_mod.group_from_sources(R, S)

        diagonal = bool(get(self.cfg, "circuit.diagonal", False))
        net = circuit.build_network(R, diagonal=diagonal, group=group)
        bad = circuit.check_group_connectivity(net)
        comp = circuit.components(net)
        n_main = int(np.bincount(comp).max())
        basis = circuit.SolveBasis(net)
        reff = basis.reff_matrix(list(range(n)))

        # 累积电流：按连通分量分批，避免不连通源区触发异常
        acc = np.zeros(net.n_nodes, dtype=np.float64)
        src_comp = comp[:n]
        for c in np.unique(src_comp):
            idx = [i for i in range(n) if int(src_comp[i]) == int(c)]
            if len(idx) < 2:
                continue
            b = basis if int(c) == basis.component else circuit.SolveBasis(net, component=int(c))
            U = b.voltage(idx)
            for a in range(len(idx)):
                for bidx in range(a + 1, len(idx)):
                    acc += b.pair_current(U[a] - U[bidx])
        cur = circuit.to_grid(net, acc)
        cur = np.where(land & np.isfinite(cur), cur, 0.0)
        self._write("current.tif", cur.astype(np.float32), transform, nodata=0.0)

        scale = get(self.cfg, "circuit.r_scale")
        scale = None if scale is None or scale == "" else float(scale)
        tab = circuit.dpc(reff, area_ha, scale=scale)
        ranked = circuit.rank(tab, ids)

        # 等效电阻矩阵 CSV
        with (self.dir_logs / "reff.csv").open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["from\\to"] + [f"S{i}" for i in ids])
            for i, sid in enumerate(ids):
                w.writerow([f"S{sid}"] + ["" if not np.isfinite(v) else f"{v:.4f}"
                                          for v in reff[i]])
        # dPC 排序 CSV
        with (self.dir_logs / "dpc.csv").open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["rank", "source_id", "dPC", "d_intra", "d_flux", "d_connector",
                        "intra_share", "area_ha"])
            for r in ranked:
                k = ids.index(r["id"])
                w.writerow([r["rank"], r["id"], round(r["dPC"], 6),
                            round(r["d_intra"], 6), round(r["d_flux"], 6),
                            round(r["d_connector"], 6), round(r["intra_share"], 4),
                            round(float(area_ha[k]), 2)])
        np.save(self.dir_processed / "reff_matrix.npy", reff)

        # 源地中心（质心，供断点瓶颈指数定位最近源区）
        meta = []
        for i, sid in enumerate(ids):
            m = S == sid
            cy, cx = ndi_center_of_mass(m)
            x = transform.c + (cx + 0.5) * transform.a
            y = transform.f + (cy + 0.5) * transform.e
            meta.append({"id": sid, "area_ha": round(float(area_ha[i]), 2),
                         "x": round(float(x), 2), "y": round(float(y), 2)})
        (self.dir_logs / "source_meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

        iu = np.triu_indices(n, 1)
        off = reff[iu]
        finite = off[np.isfinite(off)]
        thr = float(tab["scale"] * np.log(2.0))
        stats = {
            "n_sources": n,
            "n_pairs": int(finite.size),
            "components": {"n": int(comp.max()) + 1,
                           "main_share_pct": round(n_main / net.n_groups * 100, 2),
                           "bad_groups": bad[:10]},
            "pc": round(float(tab["pc"]), 6),
            "scale": round(float(tab["scale"]), 4),
            "functional_threshold_R": round(thr, 3),
            "n_functional_pairs": int((finite <= thr).sum()),
            "reff_median": round(float(np.median(finite)), 3) if finite.size else None,
            "current": {"max": round(float(cur.max()), 2),
                        "sum": round(float(cur.sum()), 1),
                        "p90_area_km2": round(float((cur >= np.percentile(
                            cur[cur > 0], 90)).sum()) * self.res ** 2 / 1e6, 3)
                        if (cur > 0).any() else 0.0},
            "top_dpc": [{"rank": r["rank"], "source_id": r["id"],
                         "dPC": round(r["dPC"], 4),
                         "area_ha": round(float(area_ha[ids.index(r["id"])]), 1)}
                        for r in ranked[:10]],
            "total_sec": round(time.time() - t0, 2),
        }
        self._log("circuit.json", stats)
        return stats

    # ================================================================== 05
    def corridor(self) -> dict:
        """电流分级、夹点/瓶颈、MST + 最小成本路径规划廊道。"""
        t0 = time.time()
        R = self._read("resistance.tif")[0].astype(np.float64)
        S = self._read("sources.tif")[0].astype(np.int32)
        land = self._read("study_mask.tif")[0] > 0
        cur, transform, _ = self._read("current.tif")
        cur = cur.astype(np.float64)
        ids = [int(v) for v in np.unique(S[S > 0])]
        n = len(ids)
        is_src = (S > 0) & (R > 0)

        # 电流分级：阈值在源地之外的有效电流像元上取分位
        brk_pct = [float(x) for x in get(self.cfg, "corridor.current_breaks_pct", [])]
        pool = land & ~is_src & (cur > 0)
        if not pool.any():
            raise ValueError("累积电流全为 0，无法分级")
        thr = [float(np.percentile(cur[pool], p)) for p in brk_pct]
        cls = corridor.classify(cur, thr, valid=land & ~is_src)
        self._write("current_class.tif", cls.astype(np.float32), transform, nodata=0.0)

        pinch, bottle, info = corridor.pinch_and_bottleneck(
            cur, R,
            cur_pct=float(get(self.cfg, "corridor.pinch_current_pct")),
            res_low_pct=float(get(self.cfg, "corridor.pinch_res_low_pct")),
            res_high_pct=float(get(self.cfg, "corridor.pinch_res_high_pct")),
            valid=land)
        pb = np.where(pinch, 1, np.where(bottle, 2, 0)).astype(np.float32)
        self._write("pinch_bottleneck.tif", pb, transform, nodata=0.0)

        # MST（在等效电阻矩阵上）
        reff = np.load(self.dir_processed / "reff_matrix.npy")
        n_inf = int(np.isinf(reff).sum())
        R2 = np.where(np.isfinite(reff), reff, 1e6)
        np.fill_diagonal(R2, 0.0)
        mst = minimum_spanning_tree(R2).toarray()
        edges = [(i, j, float(mst[i, j])) for i in range(n) for j in range(i + 1, n)
                 if mst[i, j] > 0]
        group = scen_mod.group_from_sources(R, S)
        net = circuit.build_network(R, diagonal=bool(get(self.cfg, "circuit.diagonal", False)),
                                    group=group)
        meta = json.loads((self.dir_logs / "source_meta.json").read_text(encoding="utf-8"))
        cent = {m["id"]: (m["x"], m["y"]) for m in meta}

        feats = []
        for i, j, r in edges:
            nodes = corridor.least_cost_path(net, i, j)
            pix = corridor.path_to_pixels(net, nodes)
            if len(pix) < 2:
                continue
            xy = [(transform.c + (c + 0.5) * transform.a,
                   transform.f + (r_ + 0.5) * transform.e) for r_, c in pix]
            line = LineString(xy)
            a, b = ids[i], ids[j]
            straight = max(float(np.hypot(cent[b][0] - cent[a][0], cent[b][1] - cent[a][1])), 1e-9)
            feats.append({
                "type": "Feature", "geometry": mapping(line),
                "properties": {
                    "from": a, "to": b, "r_eff": round(r, 3),
                    "length_km": round(line.length / 1000, 2),
                    "detour": round(line.length / straight, 2),
                },
            })
        (self.dir_vectors / "corridor_lcp.geojson").write_text(json.dumps(
            {"type": "FeatureCollection",
             "crs": {"type": "name", "properties": {"name": self.crs}},
             "features": feats}, ensure_ascii=False), encoding="utf-8")

        lens = [f["properties"]["length_km"] for f in feats]
        det = [f["properties"]["detour"] for f in feats]
        # 廊道轴线落在什么电流等级上
        hit = []
        for f in feats:
            coords = np.asarray(f["geometry"]["coordinates"])
            rr = np.clip(((coords[:, 1] - transform.f) / transform.e).astype(int), 0, cur.shape[0] - 1)
            cc = np.clip(((coords[:, 0] - transform.c) / transform.a).astype(int), 0, cur.shape[1] - 1)
            hit.append(float(np.mean(cur[rr, cc])))
        stats = {
            "breaks_pct": brk_pct,
            "break_values": [round(x, 4) for x in thr],
            "classes_km2": {str(i): round(float(((cls == i) & land).sum()) * self.res ** 2 / 1e6, 3)
                            for i in range(len(brk_pct) + 1)},
            "pinch_bottleneck": {**info,
                                 "pinch_km2": round(float(pinch.sum()) * self.res ** 2 / 1e6, 4),
                                 "bottleneck_km2": round(float(bottle.sum()) * self.res ** 2 / 1e6, 4)},
            "mst": {"n_edges": len(edges),
                    "total_reff": round(sum(e[2] for e in edges), 2),
                    "n_inf_in_matrix": n_inf},
            "lcp": {"n": len(feats),
                    "length_km_total": round(float(np.sum(lens)), 2) if lens else 0.0,
                    "length_km_median": round(float(np.median(lens)), 2) if lens else 0.0,
                    "detour_median": round(float(np.median(det)), 2) if det else 0.0,
                    "mean_current_on_path": round(float(np.mean(hit)), 3) if hit else None},
            "total_sec": round(time.time() - t0, 2),
        }
        self._log("corridor.json", stats)
        return stats

    # ================================================================== 06
    def barrier(self) -> dict:
        """Barrier Mapper：瓶颈指数取窗心，逐窗移除后按单位面积改善率排序。"""
        t0 = time.time()
        R = self._read("resistance.tif")[0].astype(np.float64)
        S = self._read("sources.tif")[0].astype(np.int32)
        land = self._read("study_mask.tif")[0] > 0
        cur = self._read("current.tif")[0].astype(np.float64)
        transform = self._transform()
        ids = [int(v) for v in np.unique(S[S > 0])]
        n = len(ids)
        is_src = (S > 0) & (R > 0)
        reff = np.load(self.dir_processed / "reff_matrix.npy")
        meta = json.loads((self.dir_logs / "source_meta.json").read_text(encoding="utf-8"))
        cent = {m["id"]: (m["x"], m["y"]) for m in meta}
        group = scen_mod.group_from_sources(R, S)
        diagonal = bool(get(self.cfg, "circuit.diagonal", False))

        score = corridor.bottleneck_score(cur, R)
        n_win = int(get(self.cfg, "barrier.n_windows"))
        min_dist = int(get(self.cfg, "barrier.min_dist_px"))
        wins = corridor.pick_windows(score, n=n_win, min_dist_px=min_dist,
                                     valid=land & ~is_src)
        sizes_m = [float(x) for x in get(self.cfg, "barrier.window_sizes_m", [])]
        floor = float(get(self.cfg, "barrier.removal_floor"))

        rows: list[dict] = []
        for wi, (r, c) in enumerate(wins, start=1):
            x = transform.c + (c + 0.5) * transform.a
            y = transform.f + (r + 0.5) * transform.e
            d = sorted(ids, key=lambda s: (cent[s][0] - x) ** 2 + (cent[s][1] - y) ** 2)
            a, b = d[0], d[1]
            ia, ib = ids.index(a), ids.index(b)
            r_before = float(reff[ia, ib])
            for size_m in sizes_m:
                size_px = max(1, int(round(size_m / self.res)))
                win = corridor._window_mask(R.shape, (r, c), size_px)
                if (win & is_src).sum() > 0.25 * win.sum():
                    continue
                g = self._removal_gain_grouped(R, group, ia, ib, win, r_before,
                                               floor, diagonal)
                area_km2 = float(win.sum()) * self.res ** 2 / 1e6
                rows.append({
                    "window_id": wi, "row": int(r), "col": int(c),
                    "x": round(float(x), 2), "y": round(float(y), 2),
                    "size_m": size_m, "area_km2": round(area_km2, 4),
                    "pair": f"S{a}-S{b}",
                    "r_before": round(g["r_before"], 3),
                    "r_after": round(g["r_after"], 3),
                    "gain_rel": round(g["gain_rel"], 5),
                    "gain_per_km2": round(g["gain_rel"] / area_km2, 5) if area_km2 > 0 else 0.0,
                    "score": round(float(score[r, c]), 3),
                })

        rows.sort(key=lambda d: -d["gain_per_km2"])
        for k, row in enumerate(rows, start=1):
            row["rank"] = k
        for size_m in sizes_m:
            sub = [r for r in rows if r["size_m"] == size_m]
            for k, row in enumerate(sub, start=1):
                row["rank_in_size"] = k

        cols = ["rank", "rank_in_size", "window_id", "row", "col", "x", "y",
                "size_m", "area_km2", "pair", "r_before", "r_after", "gain_rel",
                "gain_per_km2", "score"]
        with (self.dir_logs / "barrier.csv").open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)

        # 每个窗心只留改善率最高的一档尺度，按单位面积改善率取前 top_k
        best: dict[tuple[int, int], dict] = {}
        for r in rows:
            key = (r["row"], r["col"])
            if key not in best or r["gain_per_km2"] > best[key]["gain_per_km2"]:
                best[key] = r
        top_k = int(get(self.cfg, "barrier.top_k"))
        selected = sorted(best.values(), key=lambda d: -d["gain_per_km2"])[:top_k]
        sel_out = [{
            "id": f"B{k}", "pair": r["pair"], "x": r["x"], "y": r["y"],
            "size_m": r["size_m"], "r_before": r["r_before"],
            "r_after": r["r_after"], "gain_rel": r["gain_rel"],
            "gain_per_km2": r["gain_per_km2"],
        } for k, r in enumerate(selected, start=1)]
        (self.dir_logs / "barrier_selected.json").write_text(
            json.dumps(sel_out, ensure_ascii=False, indent=2), encoding="utf-8")

        feats = [{
            "type": "Feature",
            "geometry": {"type": "Polygon", "coordinates": [[
                [r["x"] - r["size_m"] / 2, r["y"] - r["size_m"] / 2],
                [r["x"] + r["size_m"] / 2, r["y"] - r["size_m"] / 2],
                [r["x"] + r["size_m"] / 2, r["y"] + r["size_m"] / 2],
                [r["x"] - r["size_m"] / 2, r["y"] + r["size_m"] / 2],
                [r["x"] - r["size_m"] / 2, r["y"] - r["size_m"] / 2]]]},
            "properties": {k: r[k] for k in ("rank", "pair", "size_m", "gain_rel",
                                            "gain_per_km2", "r_before", "r_after")},
        } for r in rows]
        (self.dir_vectors / "barrier_windows.geojson").write_text(json.dumps(
            {"type": "FeatureCollection",
             "crs": {"type": "name", "properties": {"name": self.crs}},
             "features": feats}, ensure_ascii=False), encoding="utf-8")

        stats = {
            "n_centers": len(wins), "n_scanned": len(rows),
            "sizes_m": sizes_m, "removal_floor": floor,
            "gain_rel_median_pct": round(float(np.median([r["gain_rel"] for r in rows])) * 100, 2) if rows else None,
            "gain_rel_max_pct": round(max([r["gain_rel"] for r in rows]) * 100, 2) if rows else None,
            "top": sel_out,
            "total_sec": round(time.time() - t0, 2),
        }
        self._log("barrier.json", stats)
        return stats

    def _removal_gain_grouped(self, R: np.ndarray, group: np.ndarray,
                              i: int, j: int, window: np.ndarray,
                              r_before: float, floor: float,
                              diagonal: bool = False) -> dict:
        """与主口径一致的窗口移除试验：同一组编号，只改窗内阻力。"""
        r2 = R.copy()
        r2[window] = np.minimum(r2[window], floor)
        net = circuit.build_network(r2, diagonal=diagonal, group=group)
        comp = circuit.components(net)
        if comp[i] != comp[j]:
            r_after = float("inf")
        else:
            basis = circuit.SolveBasis(net, component=int(comp[i]))
            r_after = float(basis.reff(i, j))
        return {"r_before": r_before, "r_after": r_after,
                "gain_rel": (r_before - r_after) / r_before if r_before > 0 else 0.0}

    # ================================================================== 07
    def plan(self) -> dict:
        """廊道分档定宽、带宽面落位、用地构成与可腾退面积。"""
        t0 = time.time()
        R = self._read("resistance.tif")[0].astype(np.float64)
        S = self._read("sources.tif")[0].astype(np.int32)
        land = self._read("study_mask.tif")[0] > 0
        cls_r, transform, _ = self._read("current_class.tif")
        CLS = cls_r.astype(np.int16)
        lc = self._read("landcover.tif")[0].astype(np.int32)
        bar = self._read("road_barrier.tif")[0].astype(np.float64)

        tiers = [(str(t["name"]), int(t["min_class"]), float(t["width_m"]),
                  float(t["buffer_m"])) for t in get(self.cfg, "width.tiers", [])]
        step_m = float(get(self.cfg, "width.chunk_step_m"))
        gj = json.loads((self.dir_vectors / "corridor_lcp.geojson").read_text(encoding="utf-8"))
        lines = [LineString(f["geometry"]["coordinates"]) for f in gj["features"]]
        geom = self.boundary_geom()
        if geom is None:
            geom = design.mask_to_polygon(land, transform, min_area_m2=0.0, smooth=0.0)
        if geom is None:
            raise ValueError("无法得到研究区边界几何")

        segs: list[dict] = []
        for ln in lines:
            segs.extend(design.chunk_segments(ln, CLS, transform, tiers, step_m=step_m))
        lens = design.segments_length(segs)
        by_tier: dict[int, list[dict]] = {}
        for s in segs:
            by_tier.setdefault(s["tier"], []).append(s)

        names = {int(k): str(v) for k, v in (get(self.cfg, "landcover.classes", {}) or {}).items()}
        built = [int(x) for x in (get(self.cfg, "landcover.built", []) or [])]
        barren = [int(x) for x in (get(self.cfg, "landcover.barren", []) or [])]
        core_poly, ctrl_poly, core_mask, ctrl_mask = {}, {}, {}, {}
        for i, (name, lo, width, buf) in enumerate(tiers):
            ss = by_tier.get(i, [])
            core_poly[i] = design.band_polygon(ss, width / 2.0, 0.0, geom)
            ctrl_poly[i] = design.band_polygon(ss, width / 2.0, buf, geom)
            core_mask[i] = design.polygon_to_mask(core_poly[i], transform, R.shape)
            ctrl_mask[i] = design.polygon_to_mask(ctrl_poly[i], transform, R.shape)

        px_ha = self.res ** 2 / 1e4
        tier_rows = []
        for i, (name, lo, width, buf) in enumerate(tiers):
            core_ha = core_poly[i].area / 1e4 if core_poly[i] is not None else 0.0
            ctrl_ha = ctrl_poly[i].area / 1e4 if ctrl_poly[i] is not None else 0.0
            mix = design.landcover_mix(core_mask[i], lc, names, self.res ** 2)
            # 用类值统计带内建成/裸地，避免依赖类别名称字符串
            built_ha = float(np.isin(lc, built + barren)[core_mask[i]].sum()) * px_ha
            tier_rows.append({
                "tier": name, "current_class_min": lo, "width_m": width,
                "buffer_m": buf, "length_km": round(lens.get(i, 0.0) / 1000, 2),
                "core_ha": round(core_ha, 2), "control_ha": round(ctrl_ha, 2),
                "built_ha": round(built_ha, 2),
                "built_pct": round(built_ha / core_ha * 100, 1) if core_ha else 0.0,
                "mix": mix,
            })
        all_core = np.any(np.stack([core_mask[i] for i in core_mask]), axis=0) if core_mask else np.zeros(R.shape, bool)
        polys = [p for p in core_poly.values() if p is not None and not p.is_empty]
        ctrls = [p for p in ctrl_poly.values() if p is not None and not p.is_empty]
        total_core_ha = unary_union(polys).area / 1e4 if polys else 0.0
        total_ctrl_ha = unary_union(ctrls).area / 1e4 if ctrls else 0.0

        reclaim = design.reclaimable(all_core, lc, built + barren, bar)
        reclaim_ha = float(reclaim.sum()) * px_ha

        sens = []
        for wd in (get(self.cfg, "plan.sensitivity_widths_m", []) or []):
            poly = design.band_polygon(segs, float(wd) / 2.0, 0.0, geom)
            sens.append({"width_m": float(wd),
                         "area_ha": round(poly.area / 1e4 if poly is not None else 0.0, 2)})

        with (self.dir_logs / "plan_tiers.csv").open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["档位", "电流等级下界", "廊道宽度m", "管控带宽m", "长度km",
                        "带面积ha", "含管控带ha", "带内建成裸地ha", "占比%"])
            for t in tier_rows:
                w.writerow([t["tier"], t["current_class_min"], t["width_m"], t["buffer_m"],
                            t["length_km"], t["core_ha"], t["control_ha"],
                            t["built_ha"], t["built_pct"]])

        # GeoJSON：带宽面与分段
        feats = []
        for i, (name, _, width, buf) in enumerate(tiers):
            for tag, m_ in (("core", core_mask[i]), ("control", ctrl_mask[i])):
                poly = design.mask_to_polygon(m_, transform, min_area_m2=10000.0, smooth=45.0)
                if poly is None:
                    continue
                poly = poly.intersection(geom)
                for g in getattr(poly, "geoms", [poly]):
                    if g.is_empty or g.geom_type != "Polygon":
                        continue
                    feats.append({"type": "Feature",
                                  "properties": {"tier": name, "kind": tag, "width_m": width},
                                  "geometry": mapping(g)})
        (self.dir_vectors / "plan_bands.geojson").write_text(json.dumps(
            {"type": "FeatureCollection", "features": feats}, ensure_ascii=False),
            encoding="utf-8")
        seg_feats = [{
            "type": "Feature",
            "properties": {"tier_key": f"T{s['tier']}", "tier": tiers[s["tier"]][0],
                           "width_m": tiers[s["tier"]][2],
                           "length_m": round(s["length_m"], 1)},
            "geometry": {"type": "LineString",
                         "coordinates": [[float(x), float(y)] for x, y in s["coords"]]},
        } for s in segs]
        (self.dir_vectors / "plan_corridor_segs.geojson").write_text(json.dumps(
            {"type": "FeatureCollection", "features": seg_feats}, ensure_ascii=False),
            encoding="utf-8")

        # 保存可腾退掩膜供情景阶段使用
        self._write("reclaimable.tif", reclaim.astype(np.float32), transform, nodata=0.0)

        stats = {
            "tiers": tier_rows,
            "total_core_ha": round(total_core_ha, 2),
            "total_control_ha": round(total_ctrl_ha, 2),
            "reclaim_ha": round(reclaim_ha, 2),
            "width_sensitivity": sens,
            "n_segments": len(segs),
            "total_sec": round(time.time() - t0, 2),
        }
        self._log("plan.json", stats)
        return stats

    # ================================================================== 08
    def scenario(self) -> dict:
        """修复措施清单与单点 / 累积 / 敏感性 / 反事实情景。"""
        t0 = time.time()
        R = self._read("resistance.tif")[0].astype(np.float64)
        S = self._read("sources.tif")[0].astype(np.int32)
        land = self._read("study_mask.tif")[0] > 0
        bar = self._read("road_barrier.tif")[0].astype(np.float64)
        ids = [int(v) for v in np.unique(S[S > 0])]
        n = len(ids)
        area_ha = np.array([float((S == sid).sum()) * self.res ** 2 / 1e4 for sid in ids])
        group = scen_mod.group_from_sources(R, S)
        wins = json.loads((self.dir_logs / "barrier_selected.json").read_text(encoding="utf-8"))
        floor = float(get(self.cfg, "scenario.repair_floor"))

        # 可选：读取道路，为每个窗口生成工程措施清单
        roads_path = resolve_path(self.cfg, "paths.roads")
        rules = get(self.cfg, "resistance.road_rules", {}) or {}
        roads = roads_mod.load_roads(str(roads_path), self.crs, self.crs_geog) if (
            roads_path is not None and roads_path.exists()) else []
        for w in wins:
            if roads:
                poly = box(w["x"] - w["size_m"] / 2, w["y"] - w["size_m"] / 2,
                           w["x"] + w["size_m"] / 2, w["y"] + w["size_m"] / 2)
                ms = scen_mod.window_measures(poly, roads, rules)
                w["measures"] = [{"measure": m["measure"], "quantity_txt": m["quantity_txt"],
                                  "cost": m["cost"], "family": m["family"]} for m in ms]
                w["summary"] = scen_mod.summarize(ms)
            else:
                w["measures"], w["summary"] = [], scen_mod.summarize([])

        base = scen_mod.evaluate(R, group, ids, area_ha)
        scale, high_thr = base["scale"], base["high_thr"]

        def ev(r: np.ndarray) -> dict:
            return scen_mod.evaluate(r, group, ids, area_ha, scale=scale, high_thr=high_thr)

        # 单点修复效益
        single = []
        for w in wins:
            r1 = scen_mod.apply_road(R, transform=self._transform(), windows=[w],
                                     barriers=bar, floor=floor)
            e = ev(r1)
            a, b = [int(x[1:]) for x in w["pair"].split("-")]
            ia, ib = ids.index(a), ids.index(b)
            r0_pair = float(base["reff"][ia, ib])
            r1_pair = float(e["reff"][ia, ib])
            single.append({
                "window": w["id"], "pair": w["pair"],
                "gain_road_pct": round((r0_pair - r1_pair) / r0_pair * 100, 2) if r0_pair > 0 else None,
                "r_before": round(r0_pair, 3), "r_after": round(r1_pair, 3),
                "dpc_ppt": round((e["pc"] - base["pc"]) * 100, 3),
                "n_connected_after": e["n_connected"],
                "d_connected": e["n_connected"] - base["n_connected"],
                "n_high_after": e["n_high"],
                "max_cost": w["summary"].get("max_cost", "—"),
                "measures_txt": w["summary"].get("measures_txt", ""),
            })

        # 累积情景
        cum_cfg = get(self.cfg, "scenario.cumulative_tiers", []) or []
        if not cum_cfg:
            cum_cfg = [{"label": f"修复前{k}处", "n_windows": k} for k in range(1, len(wins) + 1)]
        cumulative = [{
            "scenario": "S0 现状", "n_windows": 0,
            "pc": round(base["pc"], 6), "dpc_ppt": 0.0,
            "n_connected": base["n_connected"], "d_connected": 0,
            "n_high": base["n_high"], "median_reff": round(base["median_reff"], 3),
        }]
        for tier in cum_cfg:
            k = int(tier["n_windows"])
            r2 = scen_mod.apply_road(R, self._transform(), wins[:k], bar, floor=floor)
            e = ev(r2)
            cumulative.append({
                "scenario": str(tier.get("label") or f"修复前{k}处"), "n_windows": k,
                "pc": round(e["pc"], 6), "dpc_ppt": round((e["pc"] - base["pc"]) * 100, 3),
                "n_connected": e["n_connected"],
                "d_connected": e["n_connected"] - base["n_connected"],
                "n_high": e["n_high"], "median_reff": round(e["median_reff"], 3),
            })

        # 敏感性：不同的修复后阻力
        sensitivity = []
        for fl in (get(self.cfg, "scenario.sensitivity_floors", []) or []):
            r2 = scen_mod.apply_road(R, self._transform(), wins, bar, floor=float(fl))
            e = ev(r2)
            sensitivity.append({
                "floor": float(fl), "pc": round(e["pc"], 6),
                "dpc_ppt": round((e["pc"] - base["pc"]) * 100, 3),
                "n_connected": e["n_connected"], "n_high": e["n_high"],
            })

        # 反事实：夹点被开发
        pb = self._read("pinch_bottleneck.tif")[0]
        pinch = (pb == 1)
        level = float(get(self.cfg, "scenario.encroach_resistance"))
        r_enc = scen_mod.apply_encroach(R, pinch, level)
        e_enc = ev(r_enc)
        counterfactual = {
            "scenario": "F1 夹点被开发（反事实）",
            "pinch_km2": round(float(pinch.sum()) * self.res ** 2 / 1e6, 4),
            "level": level, "pc": round(e_enc["pc"], 6),
            "dpc_ppt": round((e_enc["pc"] - base["pc"]) * 100, 3),
            "n_connected": e_enc["n_connected"], "n_high": e_enc["n_high"],
        }

        # 可加性
        real_all = next((s for s in cumulative if s["n_windows"] == len(wins)), None)
        sum_single = sum(s["dpc_ppt"] for s in single)
        ratio = (real_all["dpc_ppt"] / sum_single * 100) if (real_all and sum_single) else None
        additivity = {
            "sum_single_ppt": round(sum_single, 3),
            "cumulative_ppt": real_all["dpc_ppt"] if real_all else None,
            "ratio_pct": round(ratio, 1) if ratio is not None else None,
        }

        # 写 CSV
        with (self.dir_logs / "scenario_single.csv").open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(single[0].keys()) if single else ["window"])
            w.writeheader()
            w.writerows(single)
        with (self.dir_logs / "scenario_cumulative.csv").open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(cumulative[0].keys()))
            w.writeheader()
            w.writerows(cumulative)

        stats = {
            "base": {"pc": round(base["pc"], 6), "scale": round(scale, 4),
                     "n_connected": base["n_connected"], "n_pairs": base["n_pairs"],
                     "median_reff": round(base["median_reff"], 3),
                     "high_thr": round(high_thr, 3), "n_high": base["n_high"]},
            "windows": wins, "single": single, "cumulative": cumulative,
            "sensitivity": sensitivity, "counterfactual": counterfactual,
            "additivity": additivity,
            "total_sec": round(time.time() - t0, 2),
        }
        self._log("scenario.json", stats)
        return stats

    def _transform(self):
        with rasterio.open(self.dir_processed / "study_mask.tif") as ds:
            return ds.transform

    # ================================================================== 09
    def service(self) -> dict:
        """廊道缓冲服务人口与分区覆盖（需人口栅格）。"""
        t0 = time.time()
        pop_path = resolve_path(self.cfg, "paths.population")
        if pop_path is None or not pop_path.exists():
            stats = {"skipped": True, "reason": "未提供 paths.population"}
            self._log("service.json", stats)
            return stats
        pop = self._read("population.tif")[0].astype(np.float64)
        land = self._read("study_mask.tif")[0] > 0
        transform = self._transform()
        radius = float(get(self.cfg, "service.radius_m"))
        gj = json.loads((self.dir_vectors / "corridor_lcp.geojson").read_text(encoding="utf-8"))
        lines = [{"geom": shape(f["geometry"]),
                  "from": int(f["properties"]["from"]), "to": int(f["properties"]["to"]),
                  "length_km": float(f["properties"]["length_km"]),
                  "r_eff": float(f["properties"]["r_eff"])} for f in gj["features"]]

        mask = svc_mod.mask_from_geoms([l["geom"] for l in lines], transform,
                                       pop.shape, radius)
        total = float(pop[mask & land].sum())
        land_pop = float(pop[land].sum())
        stats: dict = {
            "coverage": {
                "radius_m": radius,
                "buffer_km2": round(float((mask & land).sum()) * self.res ** 2 / 1e6, 3),
                "pop_covered": round(total, 1),
                "pop_land_total": round(land_pop, 1),
                "share_pct": round(total / land_pop * 100, 2) if land_pop > 0 else None,
            }
        }

        # 分区分解
        try:
            sub = self._read("subdistrict.tif")[0].astype(np.int32)
            raw_names = get(self.cfg, "paths.subdistrict_names", {}) or {}
            names = {int(k): str(v) for k, v in raw_names.items()}
            if names and (sub > 0).any():
                by_zone = svc_mod.by_street(mask & land, pop, sub, names, land, self.res ** 2)
                stats["by_zone"] = by_zone
                base = svc_mod.density_baseline(mask & land, pop, sub, names, land, self.res ** 2)
                stats["density_baseline"] = base
                with (self.dir_logs / "service_zones.csv").open("w", newline="", encoding="utf-8-sig") as f:
                    w = csv.writer(f)
                    w.writerow(["分区", "缓冲面积_km2", "覆盖人口", "分区总人口",
                                "覆盖率_%", "分区密度_人每km2", "均密度估算人口"])
                    for nm, v in by_zone.items():
                        b = base["by_street"].get(nm, {})
                        w.writerow([nm, v["area_km2"], v["pop"], v["street_pop"],
                                    v["share_pct"], b.get("density_per_km2", ""),
                                    b.get("est_pop", "")])
        except (FileNotFoundError, rasterio.errors.RasterioIOError):
            pass

        excl = svc_mod.exclusive_service([l["geom"] for l in lines], transform,
                                         pop.shape, pop, radius, self.res ** 2)
        stats["exclusive_total_pop"] = round(sum(e["excl_pop"] for e in excl), 1)
        with (self.dir_logs / "service.csv").open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["廊道序号", "起点源地", "终点源地", "长度_km", "等效电阻",
                        "覆盖面积_km2", "覆盖人口", "专属面积_km2", "专属人口", "重叠比例"])
            for i, (l, e) in enumerate(zip(lines, excl), start=1):
                w.writerow([i, f"S{l['from']}", f"S{l['to']}", round(l["length_km"], 2),
                            round(l["r_eff"], 2), e["own_km2"], e["own_pop"],
                            e["excl_km2"], e["excl_pop"], e["overlap_ratio"]])
        stats["total_sec"] = round(time.time() - t0, 2)
        self._log("service.json", stats)
        return stats

    # ================================================================== run
    STAGES = ["prepare", "mspa", "resistance", "circuit", "corridor",
              "barrier", "plan", "scenario", "service"]

    def run(self, stages: list[str] | None = None) -> dict:
        """按顺序执行指定阶段（默认全部），返回各阶段摘要并落盘 run_summary.json。"""
        todo = stages or self.STAGES
        unknown = [s for s in todo if s not in self.STAGES]
        if unknown:
            raise ConfigError(f"未知阶段：{unknown}；可选 {self.STAGES}")
        t0 = time.time()
        results: dict = {}
        for name in todo:
            print(f"[{name}] 开始……", flush=True)
            ts = time.time()
            res = getattr(self, name)()
            results[name] = res
            print(f"[{name}] 完成，用时 {time.time() - ts:.1f} s", flush=True)
        save_config(snapshot(self.cfg), self.dir_logs / "config_used.yaml")
        summary = {"stages": todo, "total_sec": round(time.time() - t0, 2),
                   "results": results}
        self._log("run_summary.json", summary)
        return summary


def ndi_center_of_mass(mask: np.ndarray):
    """独立实现质心计算，避免在 pipeline 顶层引入 scipy.ndimage。"""
    from scipy import ndimage as ndi
    return ndi.center_of_mass(mask)
