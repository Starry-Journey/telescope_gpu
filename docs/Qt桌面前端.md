# Qt 桌面前端（主路径）

> 代码：`desktop/qt_app.py`
> EXE：`dist\TelescopeEngineeringQtNative\TelescopeEngineeringQtNative.exe`
> 桌面快捷方式：`C:\Users\17424\Desktop\Telescope Engineering.lnk`

## 1. 为什么改成 Qt

用户反馈 Web GUI 打不开；PyWebView 在 PyInstaller 后 `.NET/pythonnet` 初始化失败。
因此桌面主路径改为 **PySide6 原生控件**，不再嵌入 React，不再依赖浏览器/HTTP。

## 2. 结构

```text
PySide6 QMainWindow（7 个页签；后台任务经 QProcess → desktop.worker）
  ├─ ① CCD / PSF        ccd / fits / fits_paths
  ├─ ② 相位差反演       pd（3 项快速默认 / 12 项 Noll 4–15）
  ├─ ③B FEA / 66项      fea_case / fea_upload / fea_structure / fea_viz
  ├─ ③A ZMX            zmx_layout
  ├─ ③C S / 控制        s / u / sens_measure / sens_demo / s15 / control15
  ├─ ⑤ 状态模型 / 真值链 state_info / state_predict
  └─ ⑥ 演示            5 帧 PSF 形态演示（进程内前向模型，不启 worker）
```

页签编号沿用历史标识：旧布局中演示页为 ④，插入 ⑤ 状态模型/真值链后顺延为
⑥；当前顺序为 ①②③B③A③C⑤⑥，编号不连续是刻意的稳定标识，不补 ④。

所有图像用 Qt QPixmap；FEA 图、控制路由图与状态对比图用 Matplotlib Agg 转 PNG，
再交给 Qt。原生文件对话框：FITS、ZMX、FEA CSV。所有后台任务通过 job/result
文件协议交给 `desktop.worker`，worker 本身不 import PySide6（见 §8）。

模块布局（与 [desktop/README.md](../desktop/README.md) §3 一致）：

```text
desktop/qt_app.py      入口（GUI / --worker / --self-test / --smoke-test）
desktop/gui.py         组合根：AppShell + 7 个 Tab mixin + ExportActions
desktop/protocol.py    job/result envelope 与 worker 命令构造
desktop/tasks.py       QProcess 任务运行器（可取消）
desktop/worker.py      无 Qt 任务分发（17 个 task）
desktop/ui/            各页签、图表、导出与窗口外壳
desktop/tests/         23 项 unittest
```

## 3. 运行

```powershell
py -3.13 desktop\qt_app.py
py -3.13 desktop\qt_app.py --self-test
```

EXE：

```powershell
dist\TelescopeEngineeringQtNative\TelescopeEngineeringQtNative.exe
dist\TelescopeEngineeringQtNative\TelescopeEngineeringQtNative.exe --self-test
```

## 4. 打包

```powershell
py -3.13 -m PyInstaller --noconfirm --clean --onedir ^
  --name TelescopeEngineeringQtNative ^
  --add-data "data/fea_cases;data/fea_cases" ^
  --add-data "data/zemax;data/zemax" ^
  --add-data "data/state_model;data/state_model" ^
  --hidden-import nlopt ^
  --hidden-import pipeline.realistic ^
  --exclude-module torch --exclude-module rayoptics ^
  --exclude-module poppy --exclude-module hcipy ^
  --exclude-module PySide6.QtWebEngineWidgets ^
  --exclude-module PySide6.QtWebEngineCore ^
  desktop\qt_app.py
```

## 5. 当前状态

- `--self-test`：通过；
- 主窗口：可打开；
- 七个页签：CCD/PSF、PD、FEA、ZMX、S/控制、状态模型/真值链、演示；
- 无 React、无浏览器、无 FastAPI 依赖（桌面经 worker 调用 `products/` 服务）；
- Web/React 路径已删除（代码归档 `archive/legacy-web/`，文档归档
  `docs/archive/legacy-web/`），桌面主路径不再引用 Web；
- 与 post-WP7 后端对齐：PD 支持 12 项 Noll 4–15、③C 支持 Zemax S_15 与
  数据驱动 control15、⑤ 展示状态模型预测与 DoE 节点真值对比（SIM-TRUTH）。

### 5.1 post-WP7 页签与数值口径（2026-12）

| 页签 | 新增/对齐内容 | 数据标签 |
|---|---|---|
| ② 相位差反演 | 3 项（快速默认）与 12 项 Noll 4–15；12 项约 15–45 s（本机 E2E 实测约 15–22 s） | CORE-VERIFIED |
| ③C S / 控制 | 3×5 基础 S；Zemax S_15（12×5，选中行高亮）；`control15` 用 12 项状态选择控制行并给出归属路由图 | EXTERNAL-CHECK / SIM-TRUTH |
| ⑤ 状态模型 / 真值链 | 读取 `state_model.json` 与 `grid_sag_truth_chain.json`；仅在 DoE 网格节点给出真值对比，网格外只输出模型预测 | SIM-TRUTH |
| 导出 | manifest 增记 `inputs.pd_terms`、`inputs.control15_selected`；输出 S15/control15/状态结果与图 | — |

状态模型与真值链为仿真真值拟合（`SIM-TRUTH`），**不是实机标定**；D7 线性
检查中 N5 偶次分量与面形非反对称结论必须在 ⑤ 页签与报告中保留（见
`data/state_model/grid_sag_truth_chain.json` 的 `d7_linearity_check`）。

## 6. 边界

- Qt 前端是本地单用户，不是多用户 Web；
- 3A 仍只有 ZMX 解析/rayoptics S 外部参考；
- 真实 FEA/离焦数据仍需外部输入；
- EXE 为 onedir，必须带 `_internal`。

## 7. 启动/柱状图/验证（2026-11-17；post-WP7 已扩展）

- PD/FEA 新增 Zernike 柱状图；FEA 显示前 15 项。
- 启动时不再自动拉起 FEA worker；首屏只加载 Qt/numpy。
- QProcess 使用 job.json/result.json 文件协议，避免 MB 级 JSON 管道截断。
- 当前无头烟测覆盖全部 7 个页签：标题、CCD、3 项/12 项 PD、FEA、基础 S/u、
  S_15（ZOS-API 外部核对）、`control15`、`state_info`/`state_predict`，并保存 9 张 PNG：

```powershell
py -3.13 desktop\qt_smoke.py
# QT_SMOKE_OK .../results/qt_smoke
```

```bash
# WSL/Linux（无显示）
PYTHONPATH=. QT_QPA_PLATFORM=offscreen python3 desktop/qt_smoke.py
```

12 项 PD 的计算量大于 3 项（约 15–45 s，本机 E2E 实测约 15–22 s）；烟测直接调用 `_on_pd` 处理综合的
12 项载荷，避免每次烟测都跑完整优化。界面默认仍为 3 项快速模式。
完整 GUI 回归为 `desktop/e2e_smoke.py`（56 项断言 + `E2E_OK`）；S_15、`control15`、
状态预测由 `qt_smoke.py` 走真实 worker 任务，12 项 PD 的完整优化耗时较长，
烟测只用综合载荷覆盖其处理/绘图分支（真实 12 项 PD 在 E2E 中约 15–22 s，整轮约 29 s，随负载波动）。

### SmartScreen

未签名 EXE 会被 SmartScreen 拦截：

```text
发布者：未知
```

这不是缺模块。处理：

```powershell
Unblock-File dist\TelescopeEngineeringQtNative\TelescopeEngineeringQtNative.exe
```

或弹窗点“运行”。彻底去掉需要代码签名证书；本地自签名不保证消除 SmartScreen。

## 8. Worker 拆分（P5-3）

```text
desktop/qt_app.py   薄入口：--worker 时只 import desktop.worker
desktop/gui.py      PySide6 QtApp/窗口装配（兼容入口）
desktop/ui/         7 个页签（app_shell.py + tab_*.py）、绘图/导出 helper
desktop/worker.py   服务任务，不 import PySide6
```

验证：

```python
import desktop.worker
assert "PySide6" not in sys.modules
```

QProcess 仍启动同一 EXE：

```text
EXE --worker task --job ... --result ...
```

worker 分支不再加载 Qt，启动/内存更低。

## 9. TaskRunner 取消语义（2026-11-18）

```text
desktop/tasks.py     TaskRunner：每任务独立 cancelled/proc/task_dir/result
desktop/protocol.py  Qt-free：build_worker_command / make_job / parse_job
```

- 取消：`proc.kill()` → `waitForFinished(1500)` → 超时再 kill 一次；
  之后确定性 settle（`_take_result` + `cancelled.emit`），
  不再依赖 QProcess 在 kill 后一定发 finished/error 信号。
- kill 触发的 `errorOccurred(Crashed)` 会检查 cancelled 标志，
  不再把用户取消误报为失败。
- 所有结束路径（成功/失败/取消/启动失败/写 job 失败）都清理 task 目录。
- 日志统一：`TASK ok|fail|cancel <label> <elapsed>s`，elapsed 用 monotonic。
- `closeEvent`：窗口关闭时若任务在跑，先取消，避免孤儿 worker。
- 测试：`desktop/tests/test_task_runner.py` 6 项（完成/取消/启动失败/
  无结果/写 job 失败/残留清理），由 CI desktop-smoke job（PySide6 offscreen）运行。
