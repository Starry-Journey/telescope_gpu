"""Tab ② PD (phase diversity): invert the current PSF, show the Zernike bar.

Split from desktop/gui.py (old lines 797-834) into the TabPD mixin.
Post-WP7 the inversion set is selectable: the historical 3-item state
(Z4/Z8/Z9) stays the fast default, while the 12-item Noll 4..15 state feeds
the WP7 12-mode control path (``last_pd["terms"]`` + ``zernike`` labels).
Shared ``self`` attributes: psf/defocus/last_pd come from AppShell.__init__,
pd_img/pd_log/pd_terms are created by this tab's ``tab_pd`` builder.
"""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox, QHBoxLayout, QLabel, QMessageBox, QPushButton, QTextEdit,
    QVBoxLayout, QWidget,
)

from desktop.ui.plot_helpers import _bar_png

#: 12-term state labels, in the canonical Noll order used by the backend.
NOLL12 = tuple("N%d" % i for i in range(4, 16))
#: 12-term inversion settings validated by products/tests/test_pd_noll15.py.
#: 8 starts is the empirical lower bound for the 12-D basin; 3000 evals per
#: start recovers the noiseless truth to <1e-6 waves (about 20-45 s on CPU).
PD12_KWARGS = {"maxeval": 3000, "n_starts": 8}


class TabPD:
    """Methods for the ② 相位差反演 tab (no own __init__)."""

    def tab_pd(self):
        w = QWidget(); lay = QVBoxLayout(w)
        row = QHBoxLayout()
        btn = QPushButton("对当前 PSF 做 PD 反演"); btn.clicked.connect(self.run_pd)
        exp = QPushButton("导出结果 JSON"); exp.setObjectName("Ghost")
        exp.clicked.connect(lambda: self._save_json(self.last_pd or {}, "pd_result.json"))
        self.pd_terms = QComboBox()
        self.pd_terms.addItem("3 项（Z4 / Z8 / Z9，快速默认）", "3")
        self.pd_terms.addItem("12 项（Noll 4–15，高精度；约 15–45 s）", "12")
        self.pd_terms.setToolTip(
            "3 项保持历史快速路径；12 项启用 WP7 Noll 4–15 状态，"
            "8 起点 × 3000 evals，供 ③C 的 control15 使用。")
        row.addWidget(btn)
        row.addWidget(QLabel("反演项数"))
        row.addWidget(self.pd_terms)
        row.addWidget(exp); row.addStretch(1)
        lay.addLayout(row)
        self.pd_img = QLabel("Zernike 柱状图")
        self.pd_img.setAlignment(Qt.AlignCenter)
        self.pd_img.setMinimumSize(520, 280)
        self.pd_img.setStyleSheet("border:1px dashed #2a3a4a;border-radius:8px;color:#6b7f94;")
        lay.addWidget(self.pd_img, 2)
        self.pd_log = QTextEdit(); self.pd_log.setReadOnly(True); self.pd_log.setMaximumHeight(150)
        lay.addWidget(self.pd_log, 1)
        return w

    def _pd_selection(self):
        """Return (labels, extra worker kwargs) for the selected PD mode."""
        if self.pd_terms.currentData() == "12":
            return list(NOLL12), dict(PD12_KWARGS)
        return ["Z4", "Z8", "Z9"], {}

    def run_pd(self):
        if self.psf is None:
            QMessageBox.information(self, "PD", "先生成/上传 PSF")
            return
        psf, df = self.psf.tolist(), self.defocus
        terms, extra = self._pd_selection()
        payload = {"psf": psf, "defocus": df, "terms": terms, **extra}
        if len(terms) == 12:
            self.pd_log.setPlainText(
                "12 项 PD 反演启动：8 起点 × 3000 evals，预计 15–45 s；"
                "期间请勿重复触发。\n结果标签为 Noll 4–15（N4..N15）。")
        else:
            self.pd_log.setPlainText("3 项 PD 反演启动：Z4 / Z8 / Z9。")
        label = "PD 反演（12 项 Noll 4–15）" if len(terms) == 12 else "PD 反演"
        self._run_process("pd", payload, self._on_pd, label)

    def _on_pd(self, r):
        self.last_pd = r
        terms = r.get("terms") or list((r.get("zernike") or {}).keys()) \
            or ["Z4", "Z8", "Z9"]
        z = r.get("zernike", {})
        values = [float(z.get(k, 0.0)) for k in terms] if isinstance(z, dict) else list(z)
        lines = ["terms=%s" % (terms,),
                 "Z=%s" % (z,),
                 "nfev=%s cost=%s" % (r.get("nfev"), r.get("cost")),
                 "residual_rms=%s" % r.get("residual_rms")]
        if r.get("n_starts"):
            lines.append("n_starts=%s" % r["n_starts"])
        if r.get("truth") is not None:
            lines.append("truth=%s" % (r["truth"],))
        self.pd_log.setPlainText("\n".join(lines))
        try:
            title = "PD %d 项 Zernike [waves]" % len(terms) if len(terms) != 3 \
                else "PD 3 项 Zernike [waves]"
            self.pd_img.setPixmap(_bar_png(terms, values, title, ylabel="waves").scaled(
                self.pd_img.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))
        except Exception as e:
            self.pd_log.append("bar error: " + str(e))
