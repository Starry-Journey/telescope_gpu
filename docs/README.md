# 文档索引（当前架构的单一事实源）

> **当前架构**：PySide6 原生桌面（`desktop/`）+ worker 子进程 + `products/` 服务层。
> 采集侧新增 `products/acquisition`、preprocess、pipeline 三段（厂商接口 + 显式 mock
> → CCD 预处理 → 端到端编排）。
> **旧 Web/React + FastAPI 已删除**（代码在 `archive/legacy-web/`，文档在
> `docs/archive/legacy-web/`）；旧 C++/ML 报告只在 `docs/archive/` 保留追溯。
> 本索引中的每个条目都是可点开的仓库内链接；状态标签：`CURRENT`（描述当前实现）/
> `REFERENCE`（仍可参考的背景/边界）/ `ARCHIVED`（仅追溯）。

## 1. 架构与运行

| 文档 | 一句话用途 | 状态 |
|---|---|---|
| [架构与模块说明.md](架构与模块说明.md) | 分层、端到端数据流、厂商接口契约、数据标签（权威架构文档） | CURRENT |
| [WSL开发环境.md](WSL开发环境.md) | Ubuntu 24.04/CUDA 12.6/Python 3.12 开发环境、CMakePresets、去重清单、排错 | CURRENT |
| [Qt桌面前端.md](Qt桌面前端.md) | PySide6 页签、QProcess/job 协议、取消语义、onedir 打包 | CURRENT |
| [代码模块注释索引.md](代码模块注释索引.md) | 逐文件职责 / 关键函数 / 输入输出 / 注释入口 | CURRENT |
| [后续优化方向.md](后续优化方向.md) | P0–P5 方向与验收记录；Web/ML 清理项已标注“已归档/已删除” | REFERENCE |

## 2. 模块说明（有独立 README 的模块）

| 文档 | 一句话用途 | 状态 |
|---|---|---|
| [products/acquisition/README.md](../products/acquisition/README.md) | 厂商接口（望远镜/相机/机构）+ 显式 mock + 单位/时序/错误码 | CURRENT |
| [products/preprocess/README.md](../products/preprocess/README.md) | CCD 预处理：定标/坏像元/饱和/宇宙线/背景/星点/配准 | CURRENT |
| [products/pipeline/README.md](../products/pipeline/README.md) | 端到端编排：俯仰扫描 → 采集 → PD → 实测 S → 补偿表 → FEA 请求 | CURRENT |
| [desktop/README.md](../desktop/README.md) | Qt 入口/GUI/worker/TaskRunner/协议/自检 | CURRENT |
| [data/README.md](../data/README.md) | FEA 工况 / Zemax S_15 / 状态模型与真值链 / PSF 数据的目录、单位与标签 | CURRENT |
| [scripts/README.md](../scripts/README.md) | 外部计算、打包、性能、文档检查类脚本清单 | CURRENT |

`products/ccd`、`products/optics`、`products/pd`、`products/sensitivity`、
`products/zemax`、`products/control`、`products/jobs`、`products/fea` 与
`products/state_model.py` 目前没有独立 README；职责、入口、函数与标签见
[架构与模块说明.md](架构与模块说明.md) 与 [代码模块注释索引.md](代码模块注释索引.md)。

## 3. 设计与建模

| 文档 | 一句话用途 | 状态 |
|---|---|---|
| [紫台设计参数提取.md](紫台设计参数提取.md) | 从设计文档提取的 M1 参数、缺失项假设、Abaqus 设计工况复现 | CURRENT |
| [实测Zemax与Abaqus建模报告.md](实测Zemax与Abaqus建模报告.md) | 真实 ZOS-API 3×5 S 与 Abaqus M1 面形（EXTERNAL-CHECK / FEA-PROVISIONAL） | CURRENT |
| [实测灵敏度标定设计.md](实测灵敏度标定设计.md) | 用 CCD + PD 在仪器上测 S 的测量协议与精度预算 | CURRENT |
| [相位差算法设计说明.md](相位差算法设计说明.md) | 3 项 / 12 项（Noll 4–15）PD 的模型、可辨识性与验收边界 | CURRENT |
| [控制口径_v2.md](控制口径_v2.md) | 控制量、S/S_15、control15、装调与背景模态路由口径 | CURRENT |
| [术语表.md](术语表.md) | 中英术语与标签口径（双语文档的术语权威） | REFERENCE |
| [Zemax3A.md](Zemax3A.md) | ZMX 解析能力、ZOS-API 控制量/单位与“不伪造数值”边界 | REFERENCE |
| [自研光线追迹.md](自研光线追迹.md) | conic tracer 实现与 rayoptics 差异（TRACER-EXPERIMENTAL） | REFERENCE |
| [数据来源与真实FITS.md](数据来源与真实FITS.md) | 真实 FITS/Zemax/FEA 数据与合成数据的口径、可做/不可做 | REFERENCE |

## 4. 验证与测试

| 文档 | 一句话用途 | 状态 |
|---|---|---|
| [测试矩阵与回归.md](测试矩阵与回归.md) | 本地测试命令、按功能覆盖矩阵、打包验证清单 | CURRENT |
| [代码审阅-2026-11-22.md](代码审阅-2026-11-22.md) | HPC/AI4S 就绪度、P0/P1/P2 问题、依赖去重、路线与验收 | CURRENT |
| [实测灵敏度标定-实施报告.md](实测灵敏度标定-实施报告.md) | 实测 S 估计器的实现、闭环证据与台架待办 | CURRENT |
| [最终验收标准.md](最终验收标准.md) | Gate 定义、状态标签语义、验收矩阵（冻结版） | REFERENCE |

## 5. 历史归档

| 文档 | 一句话用途 | 状态 |
|---|---|---|
| [archive/README.md](archive/README.md) | 归档总表：每个归档文件的原因与取代者 | ARCHIVED |
| [archive/legacy-web/Web小程序技术说明.md](archive/legacy-web/Web小程序技术说明.md) | 旧 FastAPI + React 小程序说明（含 docx/pdf） | ARCHIVED |
| [archive/legacy-web/框架与Web集成.md](archive/legacy-web/框架与Web集成.md) | 旧 Web API/前端集成契约 | ARCHIVED |
| [archive/reports/工程化技术说明_代码对齐版.md](archive/reports/工程化技术说明_代码对齐版.md) | 旧工程化总说明（C++ 核心 + Web 时代） | ARCHIVED |
| [archive/reports/模块1_CCD数据管线.md](archive/reports/模块1_CCD数据管线.md) | 旧模块1技术说明（docx/pdf 同目录） | ARCHIVED |
| [archive/legacy-architecture/目录与模块架构.md](archive/legacy-architecture/目录与模块架构.md) | 旧目录树（Web 时代；当前仍保留 C++/CUDA 求解器与 `framework/`、`numerics/`，不接桌面主路径） | ARCHIVED |
| [archive/legacy-architecture/参数与控制量对照.md](archive/legacy-architecture/参数与控制量对照.md) | 旧 Web 页面参数/单位对照 | ARCHIVED |

## 6. 维护规则

1. **唯一事实源**：架构变化先改 `docs/架构与模块说明.md` 与对应模块 `README.md`，
   再改报告/索引；旧版本移入 `docs/archive/` 并在 `docs/archive/README.md` 登记；
2. **不伪造数据口径**：每张图/表/结论带标签（`CORE-VERIFIED` / `SYNTHETIC-VALIDATED` /
   `EXTERNAL-CHECK` / `FEA-PROVISIONAL` / `SIM-TRUTH` / `TRACER-EXPERIMENTAL` / `GUI-BETA` /
   `UNVERIFIED`），采集侧 mock 一律带 `mode=mock`，不得当实测证据；SIM-TRUTH 是仿真
   真值链口径，不等于台架实测；
3. **链接必须可点**：提交前运行
   `PYTHONPATH=. python3 scripts/check_doc_links.py`（Windows 可用
   `py -3.13 scripts\check_doc_links.py`；归档目录自动跳过）；该脚本只检查反引号内的
   路径，Markdown 链接仍需人工/本索引核对；
4. **文档不再描述已删除的 Web 路径**：需要追溯时引用 `docs/archive/legacy-web/`；
5. **双语提示**：`PYTHONPATH=. python3 scripts/check_bilingual_docs.py` 会列出缺少同名
   `.en.md` 的中文文档，当前仅告警、不阻断；已删除的英文稿不要静默恢复。
