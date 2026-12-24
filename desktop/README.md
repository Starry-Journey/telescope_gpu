# `desktop/` — PySide6 原生桌面前端

当前唯一的交互前端：**7 个页签**，通过子进程 worker 调用 `products/` 服务层，
不把数值计算写进 Qt 线程。旧 Web/React 前端已归档到 `archive/legacy-web/`。

> 页签、协议与打包细节见 [docs/Qt桌面前端.md](../docs/Qt桌面前端.md)；
> 数据标签/口径见 [data/README.md](../data/README.md) 与
> [docs/架构与模块说明.md](../docs/架构与模块说明.md)。

## 1. 入口

```bash
# 仓库内直接启动（需要 PySide6；可选 [gui] extra）
python desktop/qt_app.py
# 或安装后：pip install 'telescope-engineering[gui]' && telescope-gui

# 无头自检（不打开窗口）
PYTHONPATH=. QT_QPA_PLATFORM=offscreen python3 desktop/qt_app.py --self-test
PYTHONPATH=. QT_QPA_PLATFORM=offscreen python3 desktop/qt_app.py --smoke-test
```

`desktop/qt_app.py` 同时是 `telescope-gui` 控制台入口：

- `--worker <task> --job <path> --result <path>`：**不导入 PySide6**，只运行
  `desktop.worker.run_worker`，写 result JSON（供 QProcess 调用）；
- `--self-test` / `--smoke-test`：纯产品层无 Qt 自检；
- 缺 PySide6 时打印 `pip install 'telescope-engineering[gui]'` 提示，而不是裸
  ImportError。

## 2. 七个页签（post-WP7）

| 页签 | 模块 | 内容 |
|---|---|---|
| ① CCD / PSF | `ui/tab_ccd.py` | CCD 合成预览、星点帧选择、PSF 拼图 |
| ② 相位差反演 | `ui/tab_pd.py` | 3 项（默认，快速）或 12 项（Noll 4–15，约 15–45 s）BOBYQA 反演 |
| ③B FEA / 66 项 | `ui/tab_fea.py` | 工况加载、66 项 Zernike 拟合柱状图、3D 结构/面形（可选自动 3D） |
| ③A ZMX | `ui/tab_zmx.py` | ZMX 布局与光路图 |
| ③C S / 控制 | `ui/tab_ctrl.py` | 基础 S、S_15 行选择（数据驱动 control15）、状态模型/PD 来源路由、u 与投影 |
| ⑤ 状态模型 / 真值链 | `ui/tab_state.py` | DoE 节点 `a_i(h, ΔT)` 预测；DoE 节点内给出 SIM-TRUTH 对比，节点外只给预测 |
| ⑥ 演示 | `ui/tab_demo.py` | 5 帧 PSF 形态演示（进程内前向模型，不启 worker） |

口径提醒：

- ② 的 12 项 PD 用 `products.pd.service.invert_psf(..., terms=12 项)`；慢任务在后台
  执行并可取消，默认仍为 3 项；
- ③C 的 `S_15` 来自 `data/zemax/sensitivity_zemax_full15.json`，是 **ZOS-API /
  Zemax 射线追迹**（标签 `EXTERNAL-CHECK`），不是台架实测；
- “灵敏度标定演示（CCD+PD 合成闭环）”是 `sens_demo` 合成闭环演示，与 `S_15` 不同；
- ⑤ 与真值链标签为 `SIM-TRUTH`：模型系数针对仿真真值链辨识，**非在轨/台架
  辨识**；D7 偶数分量 caveat 见 [docs/Qt桌面前端.md](../docs/Qt桌面前端.md) §5.1。

## 3. 结构

```text
qt_app.py              入口（GUI / --worker / --self-test / --smoke-test）
gui.py                 组合根（AppShell + 7 个 Tab mixin + ExportActions）
protocol.py            ROOT、SCHEMA_VERSION=1、make_job/parse_job、build_worker_command
tasks.py               QProcess 任务运行器（job.json → result.json，可取消）
worker.py              无 Qt 任务分发（ccd/pd/fea/zmx/s/u/s15/control15/state_* …）
qt_smoke.py            页签/处理器级无头回归（7 页签、12 项 PD 合成载荷）
e2e_smoke.py           真实 worker CLI 端到端（56 项断言 + E2E_OK，约 29 s）
ui/app_shell.py        窗口外壳、任务胶水、关闭时回收 worker
ui/export_actions.py   导出结果与 manifest
ui/plot_helpers.py     柱状图/对比图（Agg；CJK 字体回退）
ui/tab_*.py            各页签
ui/theme.py, paths.py, image_widgets.py, worker_thread.py
tests/                 23 项 unittest（Worker 协议、TaskRunner、导出路径、Qt 缩放标签）
```

服务均延迟导入，启动快；matplotlib 使用 Agg 后端，图在 worker/处理器里渲染成
PNG 再交给 `QLabel` 显示。`desktop/` 不修改数值口径，只展示服务层结果与标签。

## 4. 后台任务与导出

- `TaskRunner` 为每次运行写 `job.json`，启动
  `python <qt_app.py> --worker <task> --job <job> --result <result>`；
  结果文件是 JSON envelope（`schema_version/task_id/task/created/payload`）；
- job envelope 与 payload 的解析在 `protocol.py`，任务类型由 `worker.py`
  校验；未知任务会失败而不是静默跳过；
- 导出写入图片、结果 JSON 与 `manifest.json`（`schema_version: 1`），其中
  `inputs.pd_terms` 记录 PD 项数，`inputs.control15_selected` 记录所选模态，
  `labels` 携带 `SIM-TRUTH` / `EXTERNAL-CHECK` / `FEA-PROVISIONAL` 等标签；
- 导出前请确认各页签结果来自本会话，旧结果不会被重新计算。

## 5. 验证

在仓库根目录（WSL，已有 PySide6）：

```bash
PYTHONPATH=. QT_QPA_PLATFORM=offscreen python3 -m unittest discover -s desktop/tests -q
PYTHONPATH=. QT_QPA_PLATFORM=offscreen python3 desktop/qt_smoke.py
PYTHONPATH=. QT_QPA_PLATFORM=offscreen python3 desktop/e2e_smoke.py
```

- `desktop/tests`：**23 tests OK**；
- `qt_smoke.py`：处理级快速回归，末行 `QT_SMOKE_OK`；12 项 PD 使用合成载荷，
  不重复跑真实反演；真实 12 项反演约 15–45 s（本机 E2E 实测约 15–22 s）；
- `e2e_smoke.py`：真实 worker CLI，末行 `E2E_OK`；包含 12 项真实 PD、S/S_15、
  control15 与状态模型，整轮约 29 s（随负载波动）；
- `products/tests` 另有 195 项产品层测试（`OK (skipped=2)`）；测试数量与覆盖矩阵
  见 [docs/测试矩阵与回归.md](../docs/测试矩阵与回归.md)。

截图：`docs/figs/screenshots/`（9 张，post-WP7，含真值对比、S_15 行选择、
control15 路由），由 `scripts/capture_screenshots.py` 离屏抓取；抓取仅验证
文件生成与 sidecar 字段，不等于人工目视验收。

## 6. 边界

- ⑤ 的真值对比**只在 DoE 网格节点**给出；节点外不伪造真值；
- 3D/FEA 展示沿用 `FEA-PROVISIONAL`，状态模型/真值链为 `SIM-TRUTH`；
- 打包（wheel 与 Windows onedir）需带上 `data/zemax/*`、`data/state_model/*.json`
  与 `data/fea_cases/manifest.json`；11 MB `abaqus_*` CSV 与 5 MB `data/psf/*.npy`
  不在包内，用 `TEL_DATA_DIR` 指向仓库/外部数据。
