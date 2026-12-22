"""DEM 读取与地形因子计算：SRTM 1 弧秒裸格式 (.hgt) → 高程 → 坡度。

SRTM .hgt 是无头裸二进制，坐标为地理经纬度，需自行按文件名推位置。
本模块只做"读到可用数组"与"算坡度"，投影转换交给 geo_io。

依赖：numpy, gzip

对外 API：
  read_hgt(path)                    读 .hgt（或 .hgt.gz），返回 (高程, transform)
  slope_degrees(dem, res_x, res_y, median_size)   坡度（度），Horn 三阶差分
  slope_smoothed(dem, res_x, res_y, median_size)  去建筑伪地形后的坡度（城市推荐）
  terrain_roughness(dem)            地形起伏度（3×3 邻域极差），阻力面备选因子
"""

from __future__ import annotations

import gzip
import re
from pathlib import Path

import numpy as np
from rasterio.transform import Affine

NODATA = -32768
HGT_SIZE = 3601          # 1 弧秒全球高程瓦片固定 3601×3601


def read_hgt(path: str | Path) -> tuple[np.ndarray, Affine]:
    """读取 SRTM 1 弧秒 .hgt 文件（支持 .gz 直读，无需解压）。

    文件名须形如 N22E113.hgt，据此还原瓦片左上角经纬度。
    返回 (高程数组 float32, 地理坐标 transform)。
    无效值（-32768，海面/空洞）置为 nan。
    """
    path = Path(path)
    m = re.search(r"([NS])(\d{2})([EW])(\d{3})", path.name, re.IGNORECASE)
    if not m:
        raise ValueError(f"无法从文件名解析瓦片位置: {path.name}")
    ns, lat_s, ew, lon_s = m.groups()
    lat0 = int(lat_s) * (1 if ns.upper() == "N" else -1)
    lon0 = int(lon_s) * (1 if ew.upper() == "E" else -1)

    raw = gzip.open(path, "rb").read() if path.suffix == ".gz" else path.read_bytes()
    expected = HGT_SIZE * HGT_SIZE * 2
    if len(raw) < expected:
        raise ValueError(f"{path.name} 数据不完整：{len(raw)}/{expected} 字节，"
                         f"请重新下载")

    # SRTM 为大端 int16，行序自北向南
    dem = np.frombuffer(raw[:expected], dtype=">i2").reshape(HGT_SIZE, HGT_SIZE)
    dem = dem.astype(np.float32)
    dem[dem == NODATA] = np.nan

    # 左上角为 (lon0, lat0+1)，像元 1/3600 度
    transform = Affine(1.0 / 3600.0, 0.0, float(lon0),
                       0.0, -1.0 / 3600.0, float(lat0 + 1))
    return dem, transform


def slope_degrees(dem: np.ndarray, res_x: float, res_y: float,
                  median_size: int = 1) -> np.ndarray:
    """用 Horn 算法计算坡度（度）。

    Horn 的 3×3 加权差分比简单中心差分更抗噪，是 ArcGIS/QGIS 默认做法。
    res_x / res_y 为像元在当前位置的实地尺寸（米）——经纬度 DEM 必须先
    换算，否则低纬度地区坡度会被系统性高估。

    参数:
        median_size: 求坡前先做的中值滤波窗口（像元）。默认 1 表示不滤波。
            城市地区建议取 5：SRTM 为 C 波段雷达，建成区的高程会被建筑
            二次散射抬高 10~30 m，直接求坡会在平坦城区造出 3~5° 的伪
            坡度（实测南山区建成区中位数由 3.8° 降至 1.9°），与"建成区
            不透水面"因子重复计权，导致电流绕开整片城区。150 m 的中值
            窗口足以平滑单体建筑，又不会抹掉山体坡向。

    注意: 存在 nan（海面）时差分会被污染，因此先用邻域中值临时填补，
    算完再把 nan 区置回 nan。
    """
    filled = dem.copy()
    if np.isnan(filled).any():
        from scipy import ndimage as ndi
        mask = np.isnan(filled)
        # 用最近有效值的距离变换索引回填，比均值填充更保形
        idx = ndi.distance_transform_edt(mask, return_distances=False,
                                         return_indices=True)
        filled = filled[tuple(idx)]

    z = filled
    if median_size and median_size > 1:
        from scipy import ndimage as ndi
        z = ndi.median_filter(z, size=int(median_size), mode="nearest")
    # Horn 卷积核
    kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32) / (8.0 * res_x)
    ky = np.array([[1, 2, 1], [0, 0, 0], [-1, -2, -1]], dtype=np.float32) / (8.0 * res_y)

    from scipy import ndimage as ndi
    dzdx = ndi.convolve(z, kx, mode="nearest")
    dzdy = ndi.convolve(z, ky, mode="nearest")

    slope = np.degrees(np.arctan(np.hypot(dzdx, dzdy))).astype(np.float32)
    slope[np.isnan(dem)] = np.nan
    return slope


def slope_smoothed(dem: np.ndarray, res_x: float, res_y: float,
                   median_size: int = 5) -> np.ndarray:
    """城市适用的坡度：先中值去建筑伪地形，再 Horn 求坡。

    单独封装是为了让调用方一眼看出"这不是原始地形坡度"，
    报告里也须写作"经 5×5 中值预处理的地形坡度"。
    """
    return slope_degrees(dem, res_x, res_y, median_size=median_size)


def terrain_roughness(dem: np.ndarray, size: int = 3) -> np.ndarray:
    """地形起伏度：邻域内高程极差（米）。作为坡度之外的补充阻力因子。"""
    from scipy import ndimage as ndi
    z = np.where(np.isnan(dem), -1e9, dem)
    mx = ndi.maximum_filter(z, size=size)
    mn = ndi.minimum_filter(z, size=size)
    rough = (mx - mn).astype(np.float32)
    rough[np.isnan(dem)] = np.nan
    return rough


def cell_size_m(lat: float) -> tuple[float, float]:
    """给定纬度，返回 1 弧秒像元的东西向与南北向实地尺寸（米）。

    东西向随纬度收缩（cos φ），南北向近似恒定 30.87 m。
    直接对经纬度网格算坡度而不做此换算，是地形分析最常见的错误来源。
    """
    dy = 30.87
    dx = 30.87 * np.cos(np.radians(lat))
    return float(dx), float(dy)
