# GUI 截图（真实 offscreen 运行）

WP7 交付的 6 张 Qt 桌面截图由 `scripts/capture_screenshots.py` **真实运行** offscreen
生成（不是 mockup）：脚本会创建 `desktop.gui.QtApp`、通过正常 `TaskRunner` worker
执行 CCD → PD → FEA → ZMX → S/控制，再用 `QWidget.grab()` 保存窗口内容。

| 文件 | 页签 | 内容 | 数据标签 |
|---|---|---|---|
| `01_startup.png` | ① CCD / PSF | 首启窗口（未运行计算） | GUI-BETA |
| `02_ccd_psf.png` | ① CCD / PSF | 物理探测器链合成 5 帧离焦 PSF | SYNTHETIC-VALIDATED |
| `03_pd_inversion.png` | ② 相位差反演 | PD/BOBYQA 反演 Z4/Z8/Z9 柱状图 | CORE-VERIFIED |
| `04_fea_surface.png` | ③B FEA | M1 面形 + 3D + 66 项 Zernike 柱状图 | FEA-PROVISIONAL |
| `05_zmx_layout.png` | ③A ZMX | 真实 2.5 m ZMX 的 2D/3D 光路（处方文件不提交） | EXTERNAL-CHECK |
| `06_s_control.png` | ③C S / 控制 | 真实 Zemax S 热图 + 来源标注 + u 求解 | EXTERNAL-CHECK |

每张 PNG 旁边有同名 `.json` sidecar，记录运行参数、seed、数据标签与**脱敏**后的数据
路径（仓库内用相对路径，外部/专有路径记为 `***`）。清单规格见
`docs/figs/screenshots/` 与工作指令 WP7“效果图规范”。

重新生成：

```bash
QT_QPA_PLATFORM=offscreen .venv/bin/python scripts/capture_screenshots.py
```

没有专有 ZMX 时脚本回退到一个明确标注为 `SYNTHETIC-VALIDATED` 的 3 面示例处方
（仍是真实 GUI 渲染路径），sidecar 会记录 `zmx_supplied: false`。
