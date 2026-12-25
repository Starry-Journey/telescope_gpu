# `data/` — 数据资产与标签

桌面 GUI、脚本与产品服务共用的只读数据。**不在这里写数值结论**；每类数据的
来源、单位与适用边界见下表和对应文件内的 `label` / `note` 字段。

> 数据口径的权威说明见 [docs/架构与模块说明.md](../docs/架构与模块说明.md) 与
> [docs/数据来源与真实FITS.md](../docs/数据来源与真实FITS.md)；标签术语见
> [docs/术语表.md](../docs/术语表.md)。

## 1. 目录与标签

| 路径 | 内容 | 标签 |
|---|---|---|
| `data/zemax/sensitivity.csv`、`sensitivity_zemax.json/.csv` | 基础 3×5 M2 DOF 灵敏度 S（Z4/Z8/Z9，0.7 µm，单视场 0.01°） | `EXTERNAL-CHECK` |
| `data/zemax/sensitivity_zemax_full15.json` | `S_15`（12×5，Noll 4–15）；ZOS-API 真实光线追迹，含 `noll_map` / `control_units` / `stacked17x5` | `EXTERNAL-CHECK` |
| `data/zemax/sensitivity_zemax_scope.json` | 步长/视场/波长适用范围研究 | `EXTERNAL-CHECK` |
| `data/zemax/sensitivity_rayoptics_legacy.json`、`sensitivity_zemax_full.json` | 旧格式/中间产物，仅追溯与对照 | `REFERENCE` |
| `data/state_model/state_model.json` | 全局状态模型 `a=f(h, ΔT; theta_map)+drift`（DoE 网格上拟合） | `SIM-TRUTH` |
| `data/state_model/grid_sag_truth_chain.json` | ZOS-API Grid Sag 注入 + D9 刚体移除的真值链（DoE 节点） | `SIM-TRUTH` |
| `data/fea_cases/` | M1/M2/M3 工况 CSV、`data/fea_cases/abaqus_m1/`、`data/fea_cases/abaqus_design/`、`calculix*/` 与 `manifest.json`/`perturb.yaml` | `FEA-PROVISIONAL` |
| data/psf/（本地生成，不入库） | 5 MB 合成/历史 PSF 数组，供脚本与实验使用；**不打进 wheel** | 视文件而定（合成/验证用） |

`data/fea_cases/README.md` 单独说明工况命名、列含义与刚度扫描。FEA 标签在
数据文件、导出 manifest 与文档中统一写作 `FEA-PROVISIONAL`；引用时以具体文件
字段为准，不要擅自改标签值。

## 2. 状态模型与真值链（`SIM-TRUTH`）

- `state_model.json`：特征为 `h_deg`（俯仰角）与 `dT_C`（相对 10 °C 的温差），
  `valid_range` 为 `T_C ∈ [-10, 30]`；DoE 为 `h ∈ {0,30,45,60,90}°`、
  `dT ∈ {-20, 0, +20} K`，共 15 个节点，系数相对于 `(h=0, dT=0)`；
- 模型由 `products/state_model.py` 读取（`design_row` / `fit` / `predict`），
  `products/control` 的 control15 可用其预测 `a_full12` 作为控制输入；
- `grid_sag_truth_chain.json`：在许可版 Ansys Zemax OpticStudio 中向 M1 面
  （surface 2）注入 Grid Sag、对 2.5 m 处方做真实光线追迹，按 D9 移除刚体分量，
  再用 Noll 项分析（0.7 µm）；先 D7 线性叠加、再 Grid-Sag 追迹；
- **系数不是实测标定**：辨识针对仿真真值链，实测辨识待 DoE 台架 campaigns；
- **D7 caveat**：D7 线性检查显示 ±20 K 对的偶数分量达到奇数分量的约 36%
  （surface level），因此不是严格反对称；holdout 最大残差约 `2.3e-3` waves，
  N5（偶数模态）band 约 `3.5e-3` waves。GUI 的 ⑤ 页只在 DoE 节点做真值对比，
  节点外只输出预测，不伪造真值。

复算/重建脚本见 `scripts/fit_state_model_from_chain.py`、
`scripts/run_truth_chain_doe.py`、`scripts/build_state_model.py`（需要许可版
Zemax；仓库内已带结果 JSON，通常无需重跑）。

## 3. `S_15`（`EXTERNAL-CHECK`）

- 来源：`source = ZOS-API Ansys Zemax OpticStudio (licensed, real ZMX)`，
  对 `2.5m主系统.zmx` 的 M2 surface 4 做 0.01 mm/mrad 扰动；
- 5 个控制量为 `control_units = [mm, mm, mm, mrad, mrad]`；`noll_map` 明确
  N4..N15 的 Noll 编号，N7=y coma、N8=x coma；
- 这是真实射线追迹的**外部校核**结果，不是台架实测；与 `sens_demo`（CCD+PD
  合成闭环演示）不是同一数据源；
- 加载/诊断入口：`products/zemax` 与 `products/sensitivity`；control15 的
  数据驱动选行见 [docs/控制口径_v2.md](../docs/控制口径_v2.md)。

## 4. 打包与外部数据

`pyproject.toml` 的 `[tool.setuptools.package-data] data` 只打入：

```text
zemax/*.json, zemax/*.csv
state_model/*.json
fea_cases/manifest.json
```

约 67 KB，覆盖 S/S_15、状态模型/真值链与 FEA 工况表。约 11 MB 的 Abaqus /
CalculiX 工况 CSV 与约 5 MB 的 `data/psf/*.npy` 不入包；运行完整 FEA/PSF
流程时设 `TEL_DATA_DIR` 指向仓库或外部数据根（解析逻辑见
`products/datapaths.py`）。Windows onedir 的 `packaging/windows/qt_app.spec`
同样显式收集 `data/zemax`、`data/state_model`、`data/fea_cases`。

**不要**用生成的 `build/` 或 release 目录覆盖本目录；修改 JSON 后请复跑相关
脚本/测试，并在导出 manifest 中保留标签。
