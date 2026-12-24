# GUI 截图（真实 offscreen 运行）

WP7 交付的 6 张 Qt 桌面截图及 post-WP7 增补的 3 张截图由
`scripts/capture_screenshots.py` **真实运行** offscreen 生成（不是 mockup）：脚本会创建
`desktop.gui.QtApp`、通过正常 `TaskRunner` worker 执行 CCD → PD → FEA → ZMX →
S/控制 → 状态模型/真值链 → S_15/control15，再用 `QWidget.grab()` 保存窗口内容。

| 文件 | 页签 | 内容 | 数据标签 |
|---|---|---|---|
| `01_startup.png` | ① CCD / PSF | 首启窗口（未运行计算） | GUI-BETA |
| `02_ccd_psf.png` | ① CCD / PSF | 物理探测器链合成 5 帧离焦 PSF | SYNTHETIC-VALIDATED |
| `03_pd_inversion.png` | ② 相位差反演 | PD/BOBYQA 反演 Z4/Z8/Z9 柱状图（默认 3 项快速路径；可切 12 项） | CORE-VERIFIED |
| `04_fea_surface.png` | ③B FEA | M1 面形 + 3D + 66 项 Zernike 柱状图 | FEA-PROVISIONAL |
| `05_zmx_layout.png` | ③A ZMX | 内置 3 面示例处方的 2D/3D 光路（本机无专有 ZMX，`zmx_supplied: false`；真实 GUI 解析/渲染路径） | SYNTHETIC-VALIDATED |
| `06_s_control.png` | ③C S / 控制 | Zemax ZOS-API S 热图（EXTERNAL-CHECK 数据，非台架实测）+ 来源标注 + u 求解（3×5 路径） | EXTERNAL-CHECK |
| `07_state_truth.png` | ⑤ 状态模型 / 真值链 | `a_i(h,ΔT)` 预测与 SIM-TRUTH 真值在 DoE 节点对比；日志含 holdout、D7 caveat | SIM-TRUTH |
| `08_s15_selection.png` | ③C S / 控制 | ZOS-API 外部核对 S_15 12×5 热图 + 数据驱动选行（N4/N8/N7） | EXTERNAL-CHECK |
| `09_control15_routing.png` | ③C S / 控制 | 状态模型 12 模态预测作 `a_full12` 的 control15：u 求解 + 模态→通道路由 | EXTERNAL-CHECK / SIM-TRUTH |

每张 PNG 旁边有同名 `.json` sidecar，记录运行参数、seed、数据标签与**脱敏**后的数据
路径（仓库内用相对路径，外部/专有路径记为 `***`）。清单规格见
`docs/figs/screenshots/` 与工作指令 WP7“效果图规范”。

`07`–`09` 的 sidecar 额外记录 state/S_15/control15 的关键字段（DoE 节点、选行、
threshold_abs、rank/condition、u、routing 输入等）；`09` 的 `a_full12` 来自状态模型
预测（SIM-TRUTH），S_15 仍来自许可 Zemax 的 EXTERNAL-CHECK 数据。

重新生成：

```bash
QT_QPA_PLATFORM=offscreen .venv/bin/python scripts/capture_screenshots.py
```

没有专有 ZMX 时脚本回退到一个明确标注为 `SYNTHETIC-VALIDATED` 的 3 面示例处方
（仍是真实 GUI 渲染路径），sidecar 会记录 `zmx_supplied: false`。
