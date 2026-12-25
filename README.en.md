# Multi-Terminal Universal Telescope · Wavefront Retrieval and Compensation Engineering (TelescopeEngineering)

> 中文版 / Chinese version: [README.md](README.md)

> Topic: **Calibration of gravity-induced deformation of a large-aperture telescope based on the phase diversity method and high-performance computing**
> (engineering edition of the data chain: GPU/CUDA retrieval engine + CNN acceleration; HPC · AI4S direction)

Engineering implementation of **defocused CCD → phase-diversity retrieval → sensitivity matrix → compensation
control** for a 2.5 m R-C telescope, including the FEA/Zemax data chain, observability analysis,
pre-alignment processing, and a native Qt desktop frontend.

> Current main path: **native PySide6 desktop** (`desktop/`) + the `products/` service layer.
> The legacy Web/React/FastAPI architecture is archived under `archive/legacy-web/` and is no longer maintained.

## 1. Capabilities at a glance

| Capability | Entry | Status label |
|---|---|---|
| CCD synthesis (physical detector chain) and FITS ingestion | `products/ccd/` | SYNTHETIC-VALIDATED |
| CCD preprocessing (bias/dark/flat, bad pixels, cosmic rays, background, star extraction, registration) | `products/preprocess/` | SYNTHETIC-VALIDATED |
| Phase-diversity retrieval (3-term fast default / 12-term Noll 4–15, BOBYQA multi-start) | `products/pd/` | CORE-VERIFIED |
| Measured sensitivity calibration (bracketed poses + drift removal + cross-validation) | `products/sensitivity/measured.py` | UNVERIFIED (awaiting bench test) |
| Real Zemax 3×5 sensitivity + 12-mode S_15 (Noll 4–15) + validity range | `data/zemax/` | EXTERNAL-CHECK |
| Global state model and Grid-Sag truth chain (DoE grid, data-driven control-row selection) | `data/state_model/`, `products/state_model.py`, `products/control/` | SIM-TRUTH |
| Abaqus M1 plate-level / documentation-edition FEA + S interval | `data/fea_cases/` | FEA-PROVISIONAL |
| Mechanism observability + astigmatism alignment plan | `products/sensitivity/observability.py` | FEA-PROVISIONAL |
| End-to-end pipeline (elevation scan → compensation table → FEA requests) | `products/pipeline/` | mock / awaiting hardware API |
| Hardware API interface layer (camera / telescope terminal / compensation mechanism) | `products/acquisition/` | interfaces defined, mock usable |
| Desktop GUI (7 tabs + 3D visualization + export) | `desktop/` | GUI-BETA |

## 2. Architecture

```text
desktop/gui.py (PySide6, 7 tabs)
   │  QProcess job.json/result.json（可取消）
desktop/worker.py  无 Qt 依赖的任务分发
   │
products/  ccd · preprocess · optics · pd · sensitivity · zemax · control ·
           state_model · acquisition(接口+mock) · pipeline(编排) · jobs · fea
   │
data/     zemax/（真实 ZOS-API 结果）· state_model/（SIM-TRUTH 模型与真值链）·
          fea_cases/（Abaqus 工况 + manifest）
framework/ numerics/   C++ 通用框架与数值库（GTest/Benchmark/pybind11）
```

For the layered design and contracts see
[`docs/架构与模块说明.md`](docs/架构与模块说明.md); per-file code comments are
indexed in [`docs/代码模块注释索引.md`](docs/代码模块注释索引.md).

## 3. Quick start

```powershell
# 打包版（推荐内部演示）
dist\TelescopeEngineeringQtNative\TelescopeEngineeringQtNative.exe
# 或源码
py -3.13 desktop\qt_app.py
```

End-to-end pipeline (currently uses mock hardware; outputs the compensation table and FEA requests):

```powershell
py -3.13 scripts\run_pipeline.py --elevations 15,45,75 --out results\pipeline\demo
```

WSL/Linux (C++/CUDA/HPC development):

```bash
bash scripts/setup_wsl_dev.sh --verify   # 幂等：apt + .venv + CUDA torch + 自检
cmake --preset linux-cuda
cmake --build --preset linux-cuda
ctest --preset linux-cuda --output-on-failure
```

Linux desktop (pip install, same GUI as the Windows Qt desktop; install only the
core layer for pure HPC/computation use):

```bash
python3 -m venv ~/.venv/telescope && . ~/.venv/telescope/bin/activate
pip install 'telescope-engineering[gui]'   # 纯计算层：pip install telescope-engineering
telescope-gui                              # 与 Windows 桌面同一入口；--smoke-test 可无头自检
TEL_DATA_DIR=/path/to/telescope_gpu/data telescope-gui  # 大体积 FEA/PSF 数据不在 wheel 内
```

The wheel ships only `data/zemax/*.json|csv` (base S and S_15, required by the
S/control pages), `data/state_model/*.json` (state model + truth chain for the
state tab) and `data/fea_cases/manifest.json` (about 67K); the 11 MB `abaqus_*` CSV
exports and the 5 MB `data/psf/*.npy` files are **not** packaged — point
`TEL_DATA_DIR` at the repository or an external data directory (see
[`docs/WSL开发环境.md`](docs/WSL开发环境.md)). Screenshots from real runs are in
[`docs/figs/screenshots/`](docs/figs/screenshots/) (each with a same-name sidecar:
run parameters / seed / data label).

Environment versions, intentionally skipped duplicate tools, and troubleshooting are in
[`docs/WSL开发环境.md`](docs/WSL开发环境.md); HPC/AI4S gaps and the roadmap are in
[`docs/代码审阅-2026-11-22.md`](docs/代码审阅-2026-11-22.md).

Regenerating the data (license required):

```powershell
# Zemax 3×5 S
py -3.13 scripts\zos_sensitivity.py --out data\zemax --surface 4 --delta 0.01
# Abaqus M1 板级 5 工况（正式数据用 seed=30 —— 缺省会得到 seed=45 的不同网格）
$env:TEL_ABAQUS_OUT="$PWD\data\fea_cases\abaqus_m1"
$env:TEL_ABAQUS_SEED='30'
D:\SIMULIA\Commands\abq2025.bat cae noGUI=scripts\abaqus_m1_whiffletree.py
```

## 4. Tests

```powershell
py -3.13 -m unittest discover -s products/tests
$env:QT_QPA_PLATFORM='offscreen'; py -3.13 -m unittest discover -s desktop/tests
py -3.13 scripts\check_doc_links.py
$env:QT_QPA_PLATFORM='offscreen'; py -3.13 desktop\e2e_smoke.py
```

The baseline is documented in [`docs/测试矩阵与回归.md`](docs/测试矩阵与回归.md).

## 5. Data and labels

| Data | Source | Label |
|---|---|---|
| `data/zemax/sensitivity_zemax.json` | OpticStudio 2023 R1 ZOS-API (real prescription) | EXTERNAL-CHECK |
| `data/zemax/sensitivity_zemax_full15.json` | ZOS-API 12×5 S_15 (real-prescription ray trace, Noll 4–15) | EXTERNAL-CHECK |
| `data/state_model/state_model.json` | Global state model fitted to the simulated truth chain (not a bench calibration) | SIM-TRUTH |
| `data/state_model/grid_sag_truth_chain.json` | ZOS-API Grid-Sag injection + repo D9 rigid-body removal truth chain | SIM-TRUTH |
| `data/fea_cases/abaqus_m1/` | Abaqus 2025 plate-level whiffletree-spring model | FEA-PROVISIONAL |
| `data/fea_cases/abaqus_design/` | Purple Mountain Observatory document parameters (OD2560/±5 K) | FEA-PROVISIONAL |
| `release/telescope_sim_inputs_*/` | Pre-simulation data package (ZMX + FEA + Zemax S) | - |
| Measured S | bench CCD + PD | UNVERIFIED |

Never substitute synthetic/proxy data for measured conclusions; cite the label
together with the data.

## 6. Documentation

- [`docs/README.md`](docs/README.md) — master document index (CURRENT / REFERENCE / ARCHIVED)
- [`docs/术语表.md`](docs/术语表.md) — Chinese–English glossary (terminology authority for the bilingual docs)
- [`docs/控制口径_v2.md`](docs/控制口径_v2.md) — control specification
- [`docs/相位差算法设计说明.md`](docs/相位差算法设计说明.md) — phase-diversity algorithm design notes
- [`docs/架构与模块说明.md`](docs/架构与模块说明.md)
- [`docs/测试矩阵与回归.md`](docs/测试矩阵与回归.md)
- [`docs/实测Zemax与Abaqus建模报告.md`](docs/实测Zemax与Abaqus建模报告.md)
- [`docs/实测灵敏度标定设计.md`](docs/实测灵敏度标定设计.md)
- [`docs/紫台设计参数提取.md`](docs/紫台设计参数提取.md)
- Historical material: [`docs/archive/`](docs/archive/), `archive/legacy-web/`

## 7. Known limitations

1. No telescope control terminal / camera vendor API: `products/acquisition/`
   defines the interfaces and provides mocks; integration only requires
   implementing the three adapters;
2. No condition map or measured elevation data: the pipeline accepts an
   elevation list and outputs the compensation table per angle, to be filled in
   by measurements;
3. The Abaqus documentation edition is a planar ring disk (the local CAE
   revolved feature is unavailable); the conical surface sag is not modeled;
4. Zemax base S covers Z4/Z8/Z9 and S_15 extends it to Noll 4–15, both at a
   single field of 0.01° and 0.7 µm; the state model / truth chain are still
   simulated truth (SIM-TRUTH), and measured identification awaits a DoE bench
   campaign;
5. The blind spots of the translation stage for astigmatism/coma have been
   removed by the observability analysis and need the FEA alignment plan as
   compensation.
