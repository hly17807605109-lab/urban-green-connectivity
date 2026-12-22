# green-connectivity

**城市蓝绿空间网络连通性诊断与生态廊道修复的可复现分析框架**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)
[![tests](https://github.com/hly17807605109-lab/urban-green-connectivity/actions/workflows/ci.yml/badge.svg)](https://github.com/hly17807605109-lab/urban-green-connectivity/actions/workflows/ci.yml)

以“**源地定节点、电路定主辅、夹点/瓶颈定要害、单位面积改善率定次序、电流定宽度**”为主线，把
MSPA 格局识别、生态阻力面、电路理论（等效电阻、累积电流、PC/dPC）、夹点与瓶颈识别、
Barrier Mapper 断点定位、廊道分档定宽、修复情景重算与廊道服务评估串成一条可复算的链路。

> **仓库定位**：这是一套**方法模板**，不包含任何研究区数据，也不预置阈值参数。
> 配置文件中的路径与参数全部留空，待使用者按自己的研究区填写后运行；
> 仓库中的测试使用合成数据，不依赖任何外部数据源。

---

## 目录

- [为什么需要它](#为什么需要它)
- [方法链路](#方法链路)
- [仓库结构](#仓库结构)
- [快速开始](#快速开始)
- [配置与数据](#配置与数据)
- [输出约定](#输出约定)
- [测试](#测试)
- [文档](#文档)
- [引用与许可](#引用与许可)

---

## 为什么需要它

城市生态网络研究常出现三个断层：

1. **只诊断现状**：能说清哪里连通性差，却回答不了“修哪里、修多宽、先修谁”。
2. **排序口径不一**：断点按窗口降幅排序，而窗口越大降幅越大，比较降幅无异于比较窗口。
3. **参数写在脚本里**：换一个研究区就要翻改代码，结论无法复算，也难以同行复核。

本框架针对以上三点做出统一约定：

- **一条可复算链路**：源地 → 阻力面 → 电路诊断 → 廊道与断点 → 宽度分级 → 情景评估 → 服务评估，每步独立落盘。
- **参数全部外置**：所有阈值、类值语义、权重与路径均由 YAML 配置给出，代码中不含研究区常量。
- **口径显式**：源地整块短接（超节点）、4 邻域、电导调和平均、PC 以等效电阻替代最省路径距离、
  固定 `R_scale` 与高阻阈值做情景对比；每项约定都在文档中写明理由与边界。
- **原生开放依赖**：只用 `numpy / scipy / rasterio / shapely / pyproj / PyYAML`，无需 ArcGIS 或商业软件。

## 方法链路

```mermaid
flowchart LR
  A[01 数据准备<br/>网格与要素统一] --> B[02 MSPA 与源地<br/>核心斑块筛选]
  A --> C[03 阻力面<br/>地类表 / 多因子]
  B --> D[04 电路求解<br/>R_eff · 累积电流 · PC/dPC]
  C --> D
  D --> E[05 廊道与夹点<br/>MST + LCP · 夹点/瓶颈]
  D --> F[06 断点识别<br/>Barrier Mapper]
  E --> G[07 宽度分级<br/>带宽落位]
  F --> H[08 情景评估<br/>修复 · 反事实 · 可加性]
  G --> H
  E --> I[09 服务评估<br/>缓冲覆盖与盲区]
  G --> I
```

更细的步骤、输入输出与参数对应关系见 [`docs/方法方案.md`](docs/方法方案.md)。

## 仓库结构

```text
urban-green-connectivity/
├── README.md
├── LICENSE                       MIT
├── CITATION.cff
├── pyproject.toml                可 pip 安装的包配置
├── requirements.txt
├── configs/
│   └── config.template.yaml      配置模板（数据与参数全部留空）
├── data/
│   └── README.md                 数据目录说明（不随仓库分发数据）
├── docs/
│   ├── 方法方案.md                核心方法文档
│   ├── 数据与参数.md              输入规格、参数手册、输出清单
│   ├── 复现指南.md                从零复现的操作步骤
│   └── assets/workflow.svg       流程图
├── src/green_connectivity/
│   ├── config.py                 配置加载与完整性校验
│   ├── geo_io.py                 栅格/矢量读写、投影与网格
│   ├── landcover.py              分类栅格 → 绿地前景
│   ├── mspa.py                   形态学空间格局分析
│   ├── sources.py                核心斑块形态指标与源地筛选
│   ├── terrain.py                DEM → 坡度
│   ├── roads.py                  OSM 道路 → 阻隔强度
│   ├── resistance.py             阻力面合成
│   ├── qa.py                     重采样纯度与产品一致性
│   ├── circuit.py                等效电阻、累积电流、PC/dPC
│   ├── corridor.py               电流分级、夹点/瓶颈、LCP、断点窗口
│   ├── design.py                 廊道分档、带宽面、可腾退用地
│   ├── scenario.py               工程措施、情景重算
│   ├── service.py                廊道缓冲服务人口
│   ├── pipeline.py               配置驱动的九阶段流水线
│   └── cli.py                    命令行入口
├── scripts/run.py                薄壳脚本（等价 python -m green_connectivity）
└── tests/                        合成数据单元测试
```

## 快速开始

```bash
# 1. 获取代码
git clone https://github.com/hly17807605109-lab/urban-green-connectivity.git
cd urban-green-connectivity

# 2. 安装（建议使用虚拟环境）
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

# 3. 由模板生成自己的配置
python -m green_connectivity init -o configs/my_config.yaml

# 4. 填写数据路径与参数后校验
python -m green_connectivity check -c configs/my_config.yaml --strict

# 5. 运行全部阶段（或 --stages 指定阶段）
python -m green_connectivity run -c configs/my_config.yaml
```

仓库当前状态下的模板校验：

```bash
python -m green_connectivity check -c configs/config.template.yaml
# 输出：待填写项（N）：…… ；提示：……
```

`run` 子命令在配置不完整时会直接退出并列出缺失项，不会用默认值静默出结果。
只校验不执行可加 `--dry-run`。

## 配置与数据

- **数据不随仓库分发**：把分类栅格、边界/掩膜、道路、DEM、人口等放在仓库外或 `data/`（已被 `.gitignore` 排除）。
- **所有参数留空**：`configs/config.template.yaml` 中每个字段都附有单位与含义注释；
  最小可运行配置、字段说明与取值依据见 [`docs/数据与参数.md`](docs/数据与参数.md)。
- **网格要求**：分类栅格与参考栅格须为同一米制投影与分辨率；其余栅格由流水线重采样到该网格。
- **配置快照**：每次运行结束会把实际使用的配置写入 `logs/config_used.yaml`，便于复现与审计。

## 输出约定

运行后在 `paths.output_dir` 下得到三类成果：

| 目录 | 内容 |
|---|---|
| `processed/` | 标准栅格：`landcover.tif`、`study_mask.tif`、`road_barrier.tif`、`slope_deg.tif`、`population.tif`、`mspa.tif`、`sources.tif`、`resistance.tif`、`current.tif`、`current_class.tif`、`pinch_bottleneck.tif`、`reff_matrix.npy` 等 |
| `vectors/` | `sources.geojson`、`corridor_lcp.geojson`、`barrier_windows.geojson`、`plan_bands.geojson`、`plan_corridor_segs.geojson` |
| `logs/` | 各阶段统计 JSON、CSV 表（`sources.csv`、`reff.csv`、`dpc.csv`、`barrier.csv`、`plan_tiers.csv`、`scenario_*.csv`、`service*.csv`）与 `config_used.yaml` |

完整文件与字段说明见 [`docs/数据与参数.md`](docs/数据与参数.md#输出清单)。

## 测试

测试全部基于合成栅格，不依赖外部数据或网络：

```bash
pytest
```

覆盖内容：MSPA 分割与源地筛选、阻力面合成、电路解析解（串联/并联/组短接）、PC/dPC 性质、
夹点/瓶颈与断点窗、宽度分级与缓冲面积、情景重算与服务掩膜、配置校验。

## 文档

- [`docs/方法方案.md`](docs/方法方案.md)：问题界定、总体框架、各步模型与公式、质控、适用边界、参考文献。
- [`docs/数据与参数.md`](docs/数据与参数.md)：输入数据规格、参数手册、输出清单。
- [`docs/复现指南.md`](docs/复现指南.md)：从环境安装到结果核查的完整操作步骤。

## 引用与许可

- 代码以 [MIT License](LICENSE) 开源；引用信息见 [`CITATION.cff`](CITATION.cff)。
- 方法来源：McRae et al. (2008)、McRae et al. (2012)、Saura & Pascual-Hortal (2007)、
  Vogt et al. (2009)、Soille & Vogt (2009)、Vogt & Riitters (2017) 等，详见方法文档的参考文献。
