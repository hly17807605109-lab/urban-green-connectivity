"""green_connectivity：城市蓝绿空间网络连通性诊断与生态廊道修复的可复现框架。

分层结构（单向依赖，上层可依赖下层）：
    config        配置层：YAML 读取与完整性校验（无业务常量）
    geo_io        数据层：栅格/矢量读写、投影转换、网格构建
    landcover     处理层：分类栅格 → 绿地前景掩膜
    mspa          分析层：形态学空间格局分析（MSPA）
    sources       分析层：核心斑块形态指标与源地筛选
    terrain       处理层：DEM → 坡度
    roads         处理层：OSM 道路 → 阻隔强度因子
    resistance    处理层：多因子合成生态阻力面
    qa            处理层：重采样纯度、产品一致性检验
    circuit       分析层：等效电阻、累积电流、PC 与 dPC
    corridor      分析层：廊道骨架、夹点/瓶颈、最小成本路径、断点窗口
    design        应用层：廊道宽度分级、带宽面、可腾退用地
    scenario      应用层：修复措施、单点/累积/反事实情景
    service       应用层：廊道缓冲服务人口
    pipeline      流程层：按配置串联各步并输出成果
    cli           命令行入口

除 config 外，各模块只依赖 numpy / scipy / rasterio / shapely / pyproj，
不含任何具体研究区的常量，可整包迁移到其它项目。
"""

__version__ = "0.1.0"

__all__ = ["__version__"]
