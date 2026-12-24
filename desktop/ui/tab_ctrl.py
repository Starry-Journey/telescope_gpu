"""Tab ③C S / 控制: sensitivity matrix, control solve, measured-calibration demo.

Split from desktop/gui.py (old lines 1113-1194) into the TabCtrl mixin.
Post-WP7 adds the 12-mode state path on the right-hand panel:
* ``s15``       -> measured/data S_15 (12x5) + data-driven row selection
                   (selected N4/N7/N8, rank 5, cond 1351.8) — never fabricated;
* ``control15`` -> solve [selected S rows; P] u = [mode targets; theta target]
                   from a 12-mode input ``a_full12`` (PD 12-term inversion in
                   tab ②, or the state-model prediction in tab ⑤), show routing
                   for every unselected mode and flag bounds/conditioning.
Shared ``self`` attributes: last_s comes from AppShell.__init__; ctrl_img,
ctrl_log, ctrl15_img, ctrl15_log are created by ``tab_ctrl``.
Cross-mixin helpers: _run_process (AppShell).  matplotlib stays lazily
imported with the Agg backend, as before.
"""
from __future__ import annotations

import io

import numpy as np

from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QComboBox, QDoubleSpinBox, QHBoxLayout, QLabel, QPushButton, QSpinBox,
    QTextEdit, QVBoxLayout, QWidget,
)

from desktop.ui.plot_helpers import _cjk_font
from desktop.ui.tab_pd import NOLL12
from desktop.ui.theme import WARN

#: attribution colour/label used by the routing chart.
_ROUTE_STYLE = {
    "selected": ("#4da3ff", "选中参与求解"),
    "alignment": ("#e8a33a", "alignment 装调（N5/N6）"),
    "background": ("#9b7fe0", "background FEA/背景（Noll>=9）"),
    "insensitive": ("#7b8a99", "insensitive 灵敏度不足"),
    "unselected": ("#3fb950", "unselected 其余未选"),
}


class TabCtrl:
    """Methods for the ③C S / 控制 tab (no own __init__)."""

    def tab_ctrl(self):
        w = QWidget(); lay = QVBoxLayout(w)
        cols = QHBoxLayout()
        left = QVBoxLayout(); right = QVBoxLayout()
        row = QHBoxLayout()
        s_btn = QPushButton("计算 M2 灵敏度 S（Zemax 优先）")
        s_btn.clicked.connect(self.run_s)
        u_btn = QPushButton("求解控制量 u"); u_btn.clicked.connect(self.run_u)
        cal_btn = QPushButton("灵敏度标定演示（CCD+PD 合成闭环）")
        cal_btn.clicked.connect(self.run_sens_demo)
        row.addWidget(s_btn); row.addWidget(u_btn); row.addWidget(cal_btn)
        row.addStretch(1)
        left.addLayout(row)
        self.ctrl_img = QLabel("S heatmap"); self.ctrl_img.setAlignment(Qt.AlignCenter)
        self.ctrl_img.setMinimumSize(560, 260)
        self.ctrl_img.setStyleSheet("border:1px dashed #2a3a4a;border-radius:8px;color:#6b7f94;")
        left.addWidget(self.ctrl_img, 2)
        self.ctrl_log = QTextEdit(); self.ctrl_log.setReadOnly(True); self.ctrl_log.setMaximumHeight(210)
        left.addWidget(self.ctrl_log, 1)

        row2 = QHBoxLayout()
        s15_btn = QPushButton("计算 S_15 + 选行")
        s15_btn.clicked.connect(self.run_s15)
        c15_btn = QPushButton("求解 control15"); c15_btn.clicked.connect(self.run_control15)
        row2.addWidget(s15_btn); row2.addWidget(c15_btn); row2.addStretch(1)
        right.addLayout(row2)
        row3 = QHBoxLayout()
        self.ctrl_source = QComboBox()
        self.ctrl_source.addItem("PD 12 项反演（②）", "pd")
        self.ctrl_source.addItem("状态模型预测（⑤）", "state")
        self.ctrl_source.setToolTip(
            "control15 的 a_full12 来源：② 的 12 项 PD 反演结果，或 ⑤ 的 "
            "状态模型预测；两处都必须先运行，不会自动编造输入。")
        self.ctrl_threshold = QDoubleSpinBox()
        self.ctrl_threshold.setRange(0.001, 1.0); self.ctrl_threshold.setSingleStep(0.01)
        self.ctrl_threshold.setDecimals(3); self.ctrl_threshold.setValue(0.05)
        self.ctrl_threshold.setToolTip("行范数绝对阈值；N4/N7/N8 选中时 threshold_abs≈1.164")
        self.ctrl_max_modes = QSpinBox()
        self.ctrl_max_modes.setRange(1, 5); self.ctrl_max_modes.setValue(3)
        row3.addWidget(QLabel("a_full12 来源")); row3.addWidget(self.ctrl_source)
        row3.addWidget(QLabel("阈值")); row3.addWidget(self.ctrl_threshold)
        row3.addWidget(QLabel("最多选行")); row3.addWidget(self.ctrl_max_modes)
        row3.addStretch(1)
        right.addLayout(row3)
        self.ctrl15_img = QLabel("S_15 heatmap / routing")
        self.ctrl15_img.setAlignment(Qt.AlignCenter)
        self.ctrl15_img.setMinimumSize(560, 260)
        self.ctrl15_img.setStyleSheet("border:1px dashed #2a3a4a;border-radius:8px;color:#6b7f94;")
        right.addWidget(self.ctrl15_img, 2)
        self.ctrl15_log = QTextEdit(); self.ctrl15_log.setReadOnly(True); self.ctrl15_log.setMaximumHeight(210)
        right.addWidget(self.ctrl15_log, 1)
        cols.addLayout(left, 1); cols.addLayout(right, 1)
        lay.addLayout(cols)
        return w

    def _show_matrix_heatmap(self, S, row_labels, col_labels, title, target):
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            S = np.asarray(S, dtype=float)
            fig, ax = plt.subplots(figsize=(7, 3.2))
            im = ax.imshow(S, cmap="RdBu_r", aspect="auto")
            ax.set_xticks(range(S.shape[1]))
            ax.set_xticklabels(col_labels, rotation=25, ha="right")
            ax.set_yticks(range(S.shape[0])); ax.set_yticklabels(row_labels)
            for i in range(S.shape[0]):
                for j in range(S.shape[1]):
                    ax.text(j, i, "%.2f" % S[i, j], ha="center", va="center", fontsize=8)
            ax.set_title(title, fontsize=9)
            fig.colorbar(im, ax=ax, shrink=0.8)
            buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
            plt.close(fig)
            pix = QPixmap(); pix.loadFromData(buf.getvalue())
            target.setPixmap(pix.scaled(target.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))
        except Exception as e:
            self.ctrl_log.append("heatmap error: " + str(e))

    def run_s(self):
        self._run_process("s", {}, self._on_s, "计算 S")

    def _on_s(self, d):
        self.last_s = d
        self.ctrl_log.setPlainText(
            "source=%s label=%s\nS=%s\nrank=%s condition=%s nullspace=%s\n%s" % (
                d.get("source"), d.get("label"), d.get("values"),
                d.get("rank"), d.get("condition"), d.get("nullspace"),
                d.get("note", "")))
        self._show_matrix_heatmap(d["values"], d.get("target_names", []),
                                  d.get("control_names", []),
                                  "Sensitivity S [waves/(mm or mrad)] — %s" %
                                  (d.get("source", "")), self.ctrl_img)

    def run_sens_demo(self):
        self._run_process("sens_demo", {}, self._on_sens_demo, "灵敏度标定")

    def _on_sens_demo(self, d):
        S = d.get("S") or []
        self.ctrl_log.setPlainText(
            "灵敏度标定（合成闭环） label=%s\n"
            "S_meas err_rms=%.4f corr=%.4f rank=%s cond=%.2f\n"
            "hysteresis=%s\nper-pose n=%s drift_rms=%.2e\n%s" % (
                d.get("label"), d.get("err_rms", float("nan")),
                d.get("corr", float("nan")), d.get("rank"),
                d.get("condition", float("nan")),
                d.get("hysteresis"), d.get("n_poses"),
                d.get("drift_rms", float("nan")), d.get("note", "")))
        self._show_matrix_heatmap(S, d.get("terms", []),
                                  d.get("dofs", d.get("dof_names", [])),
                                  "Estimated S (synthetic closed loop) [waves/(mm or mrad)]",
                                  self.ctrl_img)

    def run_u(self):
        self._run_process("u", {"target": [0.23377, -0.09266, 0.04633]},
                          self._on_u, "求解 u")

    def _on_u(self, d):
        # ``products.control.service.control`` returns the solved actuator
        # vector under ``u`` (never ``control``); keep the legacy 3x5 path's
        # log readable instead of printing u=None.
        self.last_u = d
        names = d.get("control_names") or []
        units = d.get("control_units") or []
        u = d.get("u") or []
        shown = []
        for i, v in enumerate(u):
            nm = names[i] if i < len(names) else "u%d" % i
            un = units[i] if i < len(units) else ""
            shown.append("%s=%+.6g%s" % (nm, float(v), un))
        self.ctrl_log.setPlainText(
            "label=%s source=%s\n控制量: %s\nu=%s\nresidual=%s\n"
            "rank=%s condition=%s nullspace=%s\n%s" % (
                d.get("label"), d.get("source"), shown, u,
                d.get("residual"), d.get("rank"), d.get("condition"),
                d.get("nullspace"), d.get("note", "")))

    # ---- post-WP7 12-mode path -------------------------------------------------
    def run_s15(self):
        self.ctrl15_log.setPlainText("计算 S_15（12×5）与数据驱动选行 ...")
        self._run_process("s15", {}, self._on_s15, "S_15")

    def _on_s15(self, d):
        self.last_s15 = d
        s = d.get("s") or {}
        sel = d.get("selection") or {}
        selected = sel.get("selected") or []
        matrix = s.get("matrix") or []
        labels = s.get("targets") or list(NOLL12)
        row_labels = [("* " if t in selected else "  ") + t for t in labels]
        norms = sel.get("row_norms") or {}
        lines = [
            "S_15: source=%s label=%s  shape=%dx%d  row_norm_max_mode=%s" % (
                s.get("source"), s.get("label"), len(matrix),
                len(s.get("control_names") or []), s.get("row_norm_max_mode")),
            "zmx=%s wavelength=%s um  rank=%s  condition=%s" % (
                s.get("zmx"), s.get("wavelength_um"), s.get("rank"), s.get("condition")),
            "选行: selected=%s  threshold_abs=%s  max_modes=%s  near_tie=%s  rescue=%s  ok=%s" % (
                selected, sel.get("threshold_abs"), self.ctrl_max_modes.value(),
                sel.get("near_tie"), sel.get("rescue_used"), sel.get("ok")),
            "选中行范数: %s" % ({k: round(float(norms.get(k, 0.0)), 6) for k in selected},),
            "selection rank=%s  condition=%s  unique=%s  attempts=%s" % (
                sel.get("rank"), sel.get("condition"),
                sel.get("rank") == len(s.get("control_names") or []),
                sel.get("attempts")),
            "未选模态全部路由不丢弃：N5/N6→alignment（装调）；Noll>=9→background（FEA/背景）；"
            "其余按 row_norm 判定 insensitive/unselected。",
            "control15 可直接使用此 selection；a_full12 来自 ② 的 12 项 PD 或 ⑤ 的状态预测。",
            "note: %s" % (s.get("note") or sel.get("note")),
        ]
        self.ctrl15_log.setPlainText("\n".join(lines))
        title = "S_15 12x5 [waves/(mm or mrad)] — selected: %s (rank=%s, cond=%.1f)" % (
            ",".join(selected), sel.get("rank"), float(sel.get("condition") or 0.0))
        self._show_matrix_heatmap(matrix, row_labels,
                                  s.get("control_names") or [],
                                  title, self.ctrl15_img)

    def _control12_source(self):
        """Return (a_full12, provenance note) or None after logging a hint."""
        src = self.ctrl_source.currentData()
        if src == "state":
            st = self.last_state if isinstance(self.last_state, dict) else None
            pred = st.get("prediction") if st else None
            if isinstance(pred, dict):
                if not all(k in pred for k in NOLL12):
                    pred = None
                else:
                    vals = [float(pred[k]) for k in NOLL12]
            elif isinstance(pred, (list, tuple)) and len(pred) == 12:
                vals = [float(v) for v in pred]
            else:
                vals = None
            if vals is None:
                msg = "缺少 12 模态输入：请先在 ⑤ 状态模型 / 真值链 运行“预测并对比真值”，或改选“PD 12 项反演”。"
                self.ctrl15_log.setPlainText(msg)
                self.status(msg, WARN)
                return None
            if not np.all(np.isfinite(vals)):
                self.ctrl15_log.setPlainText("状态模型预测含非有限值，拒绝求解。")
                self.status("control15 输入含非有限值", WARN)
                return None
            return vals, "状态模型预测（⑤）case=%s label=%s h=%s dT=%s" % (
                st.get("case") or "-", st.get("model_label"),
                st.get("h_deg"), st.get("dT"))
        pd = self.last_pd if isinstance(self.last_pd, dict) else None
        z = (pd or {}).get("zernike")
        if isinstance(z, dict) and all(k in z for k in NOLL12):
            vals = [float(z[k]) for k in NOLL12]
            if np.all(np.isfinite(vals)):
                return vals, "PD 12 项反演（②）terms=N4..N15"
        msg = ("缺少 12 模态输入：请先在 ② 相位差反演选择“12 项”并运行（约 15–45 s），"
               "或改选“状态模型预测”并在 ⑤ 运行预测。")
        self.ctrl15_log.setPlainText(msg)
        self.status(msg, WARN)
        return None

    def run_control15(self):
        src = self._control12_source()
        if src is None:
            return
        a, note = src
        self._c15_input = list(a)
        self._c15_note = note
        self._c15_threshold = float(self.ctrl_threshold.value())
        self._c15_max_modes = int(self.ctrl_max_modes.value())
        payload = {
            "a_full12": a,
            "theta_target": [0.0, 0.0],
            "threshold": self._c15_threshold,
            "max_modes": self._c15_max_modes,
            "cond_limit": 1.0e4,
            "use_bounds": True,
        }
        self.ctrl15_log.setPlainText(
            "control15 启动：a_full12 来源 = %s；条件数上限 1e4；u 限幅 ±0.5。" % note)
        self._run_process("control15", payload, self._on_control15, "control15")

    def _on_control15(self, d):
        self.last_control15 = d
        if not d.get("ok"):
            sel = d.get("selection") or {}
            self.ctrl15_log.setPlainText(
                "control15 FAILED: %s\nselection ok=%s rank=%s condition=%s selected=%s\n"
                "未求解 u；请检查选行阈值/条件数上限与 S_15 数据。" % (
                    d.get("note"), sel.get("ok"), sel.get("rank"),
                    sel.get("condition"), sel.get("selected")))
            self.ctrl15_img.setPixmap(QPixmap())
            return
        sel = d.get("selection") or {}
        u = d.get("u") or []
        names = d.get("control_names") or []
        units = d.get("control_units") or []
        routing = d.get("routing") or []
        selected = d.get("selected") or []
        lines = [
            "control15 ok=True  label=%s  source=%s" % (d.get("label"), d.get("source")),
            "a_full12 来源: %s" % getattr(self, "_c15_note", "（直接调用）"),
            "selected=%s  选行阈值=%s  最多选行=%s  near_tie=%s" % (
                selected, sel.get("threshold_abs"), self.ctrl_max_modes.value(),
                d.get("near_tie")),
            "target(b)=%s" % ([round(v, 6) for v in (d.get("target") or [])],),
            "u=%s" % ([round(v, 6) for v in u],),
            "控制量: %s" % (["%s[%s]=%+.4f" % (
                names[i] if i < len(names) else "u%d" % i,
                units[i] if i < len(units) else "?", u[i]) for i in range(len(u))],),
            "predicted=%s" % ([round(v, 6) for v in (d.get("predicted") or [])],),
            "residual=%s" % ([round(v, 6) for v in (d.get("residual") or [])],),
            "wavefront_residual=%.6e waves  pointing_residual=%.6e arcsec" % (
                float(d.get("wavefront_residual_waves", float("nan"))),
                float(d.get("pointing_residual_arcsec", float("nan")))),
            "rank=%s condition=%s unique_solution=%s active_constraints=%s" % (
                d.get("rank"), d.get("condition"), d.get("unique_solution"),
                d.get("active_constraints")),
            "routing（未选模态全部保留，不丢弃）:",
        ]
        lines += ["  %s: amp=%+.6e waves  row_norm=%.4f  -> %s" % (
            r.get("mode"), float(r.get("amplitude_waves", 0.0)),
            float(r.get("row_norm", 0.0)), r.get("attribution")) for r in routing]
        lines += ["note: %s" % d.get("note")]
        self.ctrl15_log.setPlainText("\n".join(lines))
        # amplitudes for the routing chart: selected modes come from the input
        # (or b = predicted - residual when called directly), unselected from routing.
        amps = {r.get("mode"): float(r.get("amplitude_waves", 0.0)) for r in routing}
        inp = getattr(self, "_c15_input", None)
        if isinstance(inp, (list, tuple)) and len(inp) == 12:
            amps.update({k: float(v) for k, v in zip(NOLL12, inp)})
        else:
            pred = d.get("predicted") or []
            resid = d.get("residual") or []
            for i, t in enumerate(selected):
                if i < len(pred) and i < len(resid):
                    amps[t] = -(float(pred[i]) - float(resid[i]))
        self._show_routing(d, routing, selected, amps)

    def _show_routing(self, d, routing, selected, amps):
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            _cjk_font(plt)
            from matplotlib.patches import Patch
            labels = list(NOLL12)
            vals = [float(amps.get(m, 0.0)) for m in labels]
            route = {r.get("mode"): r for r in routing}
            cats = []
            for m in labels:
                if m in selected:
                    cats.append("selected")
                else:
                    cats.append((route.get(m) or {}).get("attribution", "unselected"))
            colors = [_ROUTE_STYLE.get(c, _ROUTE_STYLE["unselected"])[0] for c in cats]
            fig, ax = plt.subplots(figsize=(7, 3.2))
            ax.bar(range(len(labels)), vals, color=colors, edgecolor="#1a2633", linewidth=0.5)
            for i, v in enumerate(vals):
                ax.text(i, v, "%.3f" % v, ha="center",
                        va="bottom" if v >= 0 else "top", fontsize=6.5)
            ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, fontsize=8)
            ax.axhline(0, color="#888", linewidth=0.8)
            ax.set_ylabel("waves"); ax.set_title(
                "control15 a_i 归属路由 — selected: %s (rank=%s, cond=%.1f)" % (
                    ",".join(selected), d.get("rank"), float(d.get("condition") or 0.0)),
                fontsize=9)
            present = ["selected"] + [c for c in ("alignment", "background", "insensitive", "unselected") if c in cats]
            ax.legend(handles=[Patch(facecolor=_ROUTE_STYLE[c][0], label=_ROUTE_STYLE[c][1]) for c in present],
                      fontsize=6.5, loc="upper right")
            fig.tight_layout()
            buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
            plt.close(fig)
            pix = QPixmap(); pix.loadFromData(buf.getvalue())
            self.ctrl15_img.setPixmap(pix.scaled(
                self.ctrl15_img.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))
        except Exception as e:
            self.ctrl15_log.append("routing plot error: " + str(e))
