"""地理数据读写：远程 COG 窗口读取、坐标系转换、栅格裁剪与写出。

本模块把"如何拿到数据"与"如何处理数据"分开：所有与文件格式、投影、
远程访问相关的细节集中在此，处理模块（binarize/mspa/circuit）只接收
numpy 数组 + affine 变换，因此可以脱离 GIS 环境单独测试。

依赖：numpy, rasterio, shapely, pyproj

对外 API：
  setup_vsicurl()                          设置 GDAL 远程读取环境变量
  grid_from_center(lon, lat, size_m, res)  由中心点生成投影坐标网格参数
  grid_bbox_lonlat(transform, w, h)        分析网格 → 经纬度外包框（远程读取用）
  read_mosaic(urls, bounds_ll, crs, res)   多瓦片按范围读入并重投影拼接
  gcj02_to_wgs84(lon, lat)                 GCJ-02 火星坐标 → WGS84
  load_boundary(path, crs, datum)          GeoJSON 边界 → 投影坐标几何（含坐标纠正）
  geom_to_window(geom, transform, shape)   几何 → 栅格窗口索引
  clip_array(array, transform, geom)       按几何裁剪为掩膜数组
  write_geotiff(path, array, transform, crs, nodata)  写出单波段 GeoTIFF
  describe_grid(array, transform)          打印网格基本信息（便于日志）
"""

from __future__ import annotations

import os

import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.transform import Affine, from_origin
from rasterio.warp import Resampling, calculate_default_transform, reproject
from rasterio.windows import from_bounds as win_from_bounds
from shapely.geometry import shape
from shapely.ops import transform as shp_transform


# ------------------------------------------------------------------ 环境
def setup_vsicurl() -> None:
    """配置 GDAL /vsicurl/ 远程读取，减少无谓的目录列举与探测请求。

    必须在任何 rasterio.open 之前调用。EMPTY_DIR 关闭对同目录兄弟文件的
    枚举（S3 上没有意义且会显著拖慢首次打开）。
    """
    os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
    os.environ.setdefault("CPL_VSIL_CURL_ALLOWED_EXTENSIONS", ".tif")
    os.environ.setdefault("GDAL_HTTP_MAX_RETRY", "3")
    os.environ.setdefault("GDAL_HTTP_RETRY_DELAY", "1")
    # 允许 GDAL 缓存已读块，重复读取同一瓦片时可省掉二次请求
    os.environ.setdefault("VSI_CACHE", "TRUE")
    os.environ.setdefault("VSI_CACHE_SIZE", "100000000")


# ------------------------------------------------------------------ 网格
def grid_from_center(lon: float, lat: float, size_m: float, res_m: float,
                     crs_proj: str, crs_geog: str = "EPSG:4326"
                     ) -> tuple[Affine, int, int, tuple[float, float, float, float]]:
    """由经纬度中心点和边长，生成投影坐标系下的规则网格。

    参数:
        lon, lat: 中心点经纬度（WGS84）
        size_m:   网格边长（米）
        res_m:    像元大小（米）

    返回:
        (transform, width, height, bounds)
        bounds 为 (left, bottom, right, top)，投影坐标米。

    注意: 中心点先转到投影坐标再取整到 res_m 的整数倍，保证后续多个
    图层（阻力面、MSPA 结果）落在完全相同的网格上，避免反复重采样。
    """
    tr = Transformer.from_crs(crs_geog, crs_proj, always_xy=True)
    cx, cy = tr.transform(lon, lat)

    n = int(round(size_m / res_m))
    # 对齐到像元整数倍，使网格中心即为样区中心
    cx = round(cx / res_m) * res_m
    cy = round(cy / res_m) * res_m
    left = cx - n * res_m / 2
    top = cy + n * res_m / 2
    transform = from_origin(left, top, res_m, res_m)
    return transform, n, n, (left, top - n * res_m, left + n * res_m, top)


def dst_grid_from_bounds(bounds_ll: tuple[float, float, float, float],
                         crs: str, res_m: float,
                         crs_geog: str = "EPSG:4326"
                         ) -> tuple[Affine, int, int]:
    """由经纬度外包框推导投影坐标下的目标网格（供重投影使用）。

    返回 (transform, width, height)。像元按 res_m 取整，边界向外扩半个
    像元，避免最外圈被截断。
    """
    w, s, e, n = bounds_ll
    tr = Transformer.from_crs(crs_geog, crs, always_xy=True)
    xs, ys = zip(*[tr.transform(x, y) for x in (w, e) for y in (s, n)])
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    width = int(np.ceil((xmax - xmin) / res_m))
    height = int(np.ceil((ymax - ymin) / res_m))
    return from_origin(xmin, ymax, res_m, res_m), width, height


def grid_from_bounds(bounds: tuple[float, float, float, float],
                     res_m: float) -> tuple[Affine, int, int]:
    """由投影坐标下的外包框推导全域网格，原点对齐到像元整数倍。

    与 dst_grid_from_bounds 的区别：那个函数直接取外包框四角作原点，
    原点未必落在像元整数倍上；本函数先 floor/ceil 到 res_m 的整数倍，
    使"同一边界每次生成的网格完全一致"，也让分块计算可以按行列号无缝拼接。

    参数:
        bounds: (xmin, ymin, xmax, ymax)，投影坐标（米）
    返回:
        (transform, width, height)
    """
    xmin, ymin, xmax, ymax = bounds
    left = np.floor(xmin / res_m) * res_m
    top = np.ceil(ymax / res_m) * res_m
    width = int(np.ceil((xmax - left) / res_m))
    height = int(np.ceil((top - ymin) / res_m))
    return from_origin(left, top, res_m, res_m), width, height


def grid_bbox_lonlat(transform: Affine, width: int, height: int,
                     crs: str, crs_geog: str = "EPSG:4326",
                     padding_m: float = 60.0) -> tuple[float, float, float, float]:
    """把分析网格的范围换算成经纬度外包框，用于远程裁剪读取。

    为什么需要：全域网格的原点在投影坐标里对齐到 30 m 整数倍，直接把它
    四角反算成经纬度会得到带小数的框，远程 COG 的读取窗口因此落在像元
    中间，边缘出现半像元错位。这里向外各扩 padding_m（默认 2 个像元），
    保证窗口覆盖整格；重投影回 30 m 网格时多余部分被裁掉。

    返回 (west, south, east, north)。
    """
    tr = Transformer.from_crs(crs, crs_geog, always_xy=True)
    p = float(padding_m)
    lon_w, lat_s = tr.transform(transform.c - p,
                               transform.f + transform.e * height - p)
    lon_e, lat_n = tr.transform(transform.c + transform.a * width + p,
                               transform.f + p)
    return (float(lon_w), float(lat_s), float(lon_e), float(lat_n))


# ------------------------------------------------------------------ 读取
def read_mosaic(urls: list[str], bounds_ll: tuple[float, float, float, float],
                crs: str, res_m: float = 10.0,
                resampling: Resampling = Resampling.nearest,
                crs_geog: str = "EPSG:4326") -> tuple[np.ndarray, Affine]:
    """按经纬度范围读取一个或多个远程 COG 瓦片，重投影并拼接为单幅栅格。

    参数:
        urls:      瓦片 URL 或本地路径列表（可带 /vsicurl/ 由本函数自动补）
        bounds_ll: (west, south, east, north)，WGS84
        crs:       目标投影
        res_m:     目标分辨率（米）
        resampling: 重采样方法。分类数据必须用 nearest，连续量用 bilinear。

    返回:
        (array, transform)，array 为 float32，无效区填 0。

    实现要点:
        1. 先算目标网格，所有瓦片都 reproject 到同一网格；
        2. 瓦片之间有重叠时采用"后写覆盖"，WorldCover 相邻瓦片边界无缝，
           覆盖不会产生语义错误；
        3. 与范围不相交的瓦片直接跳过，避免无谓的网络请求。
    """
    dst_transform, width, height = dst_grid_from_bounds(bounds_ll, crs, res_m, crs_geog)
    dst = np.zeros((height, width), dtype=np.float32)

    for url in urls:
        src_path = url if (url.startswith("/vsicurl/") or os.path.exists(url)) \
            else "/vsicurl/" + url
        try:
            with rasterio.open(src_path) as ds:
                sb = ds.bounds
                # 数据范围与请求范围无交集 → 跳过
                if (sb.right < bounds_ll[0] or sb.left > bounds_ll[2]
                        or sb.top < bounds_ll[1] or sb.bottom > bounds_ll[3]):
                    continue

                # 只读与请求范围相交的窗口，避免整幅下载
                iw = max(bounds_ll[0], sb.left)
                ie = min(bounds_ll[2], sb.right)
                is_ = max(bounds_ll[1], sb.bottom)
                im = min(bounds_ll[3], sb.top)
                win = win_from_bounds(iw, is_, ie, im, ds.transform)
                arr = ds.read(1, window=win)
                win_transform = ds.window_transform(win)

                reproject(
                    source=arr,
                    destination=dst,
                    src_transform=win_transform,
                    src_crs=ds.crs,
                    dst_transform=dst_transform,
                    dst_crs=crs,
                    src_nodata=ds.nodata,
                    dst_nodata=0,
                    resampling=resampling,
                    # 关键：默认 True 会在写入前用 dst_nodata 清空目标数组，
                    # 导致多瓦片循环里后一块把前一块的结果整个抹掉
                    init_dest_nodata=False,
                )
        except Exception as exc:  # 单块失败不应中断整体
            print(f"[warn] 跳过瓦片 {url}: {exc}")
            continue

    return dst, dst_transform


# ------------------------------------------------------------------ 矢量
# GCJ-02（火星坐标）相关常量。国内互联网地图（高德/腾讯/阿里 DataV）都用
# 这套加密坐标，与 WGS84 存在数百米的系统偏移，必须纠正后才能与遥感影像、
# OSM 数据套合。
_GCJ_A = 6378245.0                 # 克拉索夫斯基椭球长半轴
_GCJ_EE = 0.00669342162296594323   # 第一偏心率平方


def _gcj_dlat(x: float, y: float) -> float:
    """GCJ-02 纬度偏移量（度），x/y 为相对 (105°E, 35°N) 的差值。"""
    r = (-100.0 + 2.0 * x + 3.0 * y + 0.2 * y * y + 0.1 * x * y
         + 0.2 * np.sqrt(abs(x)))
    r += (20.0 * np.sin(6.0 * x * np.pi) + 20.0 * np.sin(2.0 * x * np.pi)) * 2.0 / 3.0
    r += (20.0 * np.sin(y * np.pi) + 40.0 * np.sin(y / 3.0 * np.pi)) * 2.0 / 3.0
    r += (160.0 * np.sin(y / 12.0 * np.pi) + 320.0 * np.sin(y * np.pi / 30.0)) * 2.0 / 3.0
    return r


def _gcj_dlon(x: float, y: float) -> float:
    """GCJ-02 经度偏移量（度）。"""
    r = (300.0 + x + 2.0 * y + 0.1 * x * x + 0.1 * x * y
         + 0.1 * np.sqrt(abs(x)))
    r += (20.0 * np.sin(6.0 * x * np.pi) + 20.0 * np.sin(2.0 * x * np.pi)) * 2.0 / 3.0
    r += (20.0 * np.sin(x * np.pi) + 40.0 * np.sin(x / 3.0 * np.pi)) * 2.0 / 3.0
    r += (150.0 * np.sin(x / 12.0 * np.pi) + 300.0 * np.sin(x / 30.0 * np.pi)) * 2.0 / 3.0
    return r


def gcj02_to_wgs84(lon: float, lat: float) -> tuple[float, float]:
    """GCJ-02 → WGS84 的反算（标准近似，误差约 1–2 m）。

    只做一次正向偏移再相减，而不是迭代求解：在深圳实测位移约 600 m，
    一次近似的残差不足 2 m，对 30 m 栅格没有意义。
    """
    dlat = _gcj_dlat(lon - 105.0, lat - 35.0)
    dlon = _gcj_dlon(lon - 105.0, lat - 35.0)
    rad = lat / 180.0 * np.pi
    m = 1.0 - _GCJ_EE * np.sin(rad) ** 2
    s = np.sqrt(m)
    dlat = (dlat * 180.0) / ((_GCJ_A * (1.0 - _GCJ_EE)) / (m * s) * np.pi)
    dlon = (dlon * 180.0) / (_GCJ_A / s * np.cos(rad) * np.pi)
    return lon - dlon, lat - dlat


def load_boundary(path: str, crs: str, datum: str = "gcj02",
                  crs_geog: str = "EPSG:4326"):
    """读取 GeoJSON 边界，返回投影坐标系下的 shapely 几何（已 union）。

    参数:
        datum: "gcj02"（默认）表示源数据为火星坐标，先反算到 WGS84；
               "wgs84" 表示源数据已是 WGS84（如 OSM 导出的边界）。

    为什么必须纠正：阿里 DataV 的行政区划源自高德，为 GCJ-02。南山区实测
    偏移约 600 m（东西 501 m、南北 336 m），相当于 30 m 栅格的 20 个像元。
    不纠正会造成两个后果：一是边界与 WorldCover / OSM 套合时整体错位，
    沿海地块被错划；二是按边界裁剪的统计量（面积、道路长度）系统性偏差。
    实测：纠正后区内陆地面积由 166.0 增至 170.9 km²，与官方陆域更接近。
    """
    import json

    with open(path, encoding="utf-8") as f:
        gj = json.load(f)
    geoms = [shape(ft["geometry"]) for ft in gj["features"]]
    geom = geoms[0]
    for g in geoms[1:]:
        geom = geom.union(g)

    if datum == "gcj02":
        geom = shp_transform(lambda x, y, z=None: gcj02_to_wgs84(x, y), geom)

    tr = Transformer.from_crs(crs_geog, crs, always_xy=True)
    return shp_transform(lambda x, y, z=None: tr.transform(x, y), geom)


def clip_array(array: np.ndarray, transform: Affine, geom,
               fill: float = 0.0) -> np.ndarray:
    """按几何裁剪栅格：几何外像元置为 fill。

    用 rasterio.features.rasterize 生成掩膜，比逐像元几何判断快两个量级。
    """
    from rasterio.features import rasterize

    mask = rasterize(
        [(geom, 1)],
        out_shape=array.shape,
        transform=transform,
        fill=0,
        dtype="uint8",
    ).astype(bool)
    out = array.copy()
    out[~mask] = fill
    return out


# ------------------------------------------------------------------ 写出
def write_geotiff(path: str, array: np.ndarray, transform: Affine,
                  crs: str, nodata: float = 0.0) -> str:
    """写出单波段 GeoTIFF（LZW 压缩，便于在 QGIS 中直接打开检查）。"""
    dtype = array.dtype
    profile = {
        "driver": "GTiff",
        "height": array.shape[0],
        "width": array.shape[1],
        "count": 1,
        "dtype": dtype,
        "crs": crs,
        "transform": transform,
        "nodata": nodata,
        "compress": "lzw",
        "tiled": True,
        "blockxsize": 256,
        "blockysize": 256,
    }
    with rasterio.open(path, "w", **profile) as ds:
        ds.write(array, 1)
    return path


def crop_to_grid(array: np.ndarray, src_transform: Affine,
                 dst_transform: Affine, dst_shape: tuple[int, int],
                 src_crs: str, dst_crs: str,
                 src_nodata: float | None = 0,
                 resampling: Resampling = Resampling.nearest) -> np.ndarray:
    """把栅格重投影/重采样到指定的目标网格。

    为什么需要它：远程读取时目标网格由数据范围推导，原点未必是像元大小
    的整数倍；而样区/全区的分析网格由中心点或行政边界推导，是整数倍。
    两者同分辨率但原点错开不足一个像元，直接切片会引入半像元偏移，
    使后续阻力面、MSPA、电流密度三张图对不齐。

    参数:
        src_crs: 源坐标系。分类栅格与目标同为投影坐标时保持默认；
                 经纬度栅格（如 SRTM DEM）必须显式传 EPSG:4326，否则
                 src_transform 会被当成投影坐标，结果整幅为空。
        src_nodata: 源无效值。DEM 的海面为 nan 时传 -9999 并在外部先填。
    """
    dst = np.zeros(dst_shape, dtype=np.float32)
    reproject(
        source=array.astype(np.float32),
        destination=dst,
        src_transform=src_transform,
        src_crs=src_crs,
        dst_transform=dst_transform,
        dst_crs=dst_crs,
        src_nodata=src_nodata,
        dst_nodata=0,
        resampling=resampling,
        init_dest_nodata=False,
    )
    return dst


def describe_grid(array: np.ndarray, transform: Affine) -> dict:
    """返回网格信息的字典，用于日志记录与报告中的参数表。"""
    return {
        "shape": array.shape,
        "res_m": (transform.a, -transform.e),
        "origin": (transform.c, transform.f),
        "bounds": (
            transform.c,
            transform.f + transform.e * array.shape[0],
            transform.c + transform.a * array.shape[1],
            transform.f,
        ),
        "valid_pixels": int((array != 0).sum()),
        "total_pixels": int(array.size),
    }
