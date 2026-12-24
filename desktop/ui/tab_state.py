"""Tab ⑤ 状态模型 / 真值链 (post-WP7): environmental state model + truth chain.

Two worker tasks back this tab:
* ``state_info``   -> data/state_model/state_model.json + grid_sag_truth_chain.json
                      (model features, validity range, condition, holdout,
                      D7 caveat and the 15-case DoE truth chain);
* ``state_predict`` -> a_i(h, dT) for Noll 4..15 and, when (h, dT) lands on a
                      DoE node, the SIM-TRUTH reference vector.

``self.last_state`` is the cross-tab hand-off: ③C can use its prediction as
``a_full12`` for ``control15`` (the state model supplies the 12-mode input;
the S_15 matrix itself still comes from data/zemax/sensitivity_zemax_full15.json).
The current model has features [1, cos h, sin h, dT] — the grad_t input stays
disabled until the JSON advertises that feature, instead of silently ignoring it.
"""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDoubleSpinBox, QHBoxLayout, QLabel, QPushButton, QTextEdit, QVBoxLayout,
    QWidget,
)

from desktop.ui.plot_helpers import _bar_png, _compare_bar_png
from desktop.ui.tab_pd import NOLL12


class TabState:
    """Methods for the ⑤ 状态模型 / 真值链 tab (no own __init__)."""

    def tab_state(self):
        w = QWidget(); lay = QVBoxLayout(w)
        row = QHBoxLayout()
        info_btn = QPushButton("加载模型 / 真值链"); info_btn.clicked.connect(self.run_state_info)
        pred_btn = QPushButton("预测并对比真值"); pred_btn.clicked.connect(self.run_state_predict)
        self.state_h = QDoubleSpinBox()
        self.state_h.setRange(0.0, 90.0); self.state_h.setSingleStep(5.0)
        self.state_h.setDecimals(1); self.state_h.setSuffix(" °"); self.state_h.setValue(30.0)
        self.state_h.setToolTip("高度角 h；有效范围 0–90°")
        self.state_dt = QDoubleSpinBox()
        self.state_dt.setRange(-20.0, 20.0); self.state_dt.setSingleStep(5.0)
        self.state_dt.setDecimals(1); self.state_dt.setSuffix(" K"); self.state_dt.setValue(0.0)
        self.state_dt.setToolTip("ΔT = T − T0，T0 = 10°C（建模假设）；有效 ΔT −20..+20 K")
        self.state_grad = QDoubleSpinBox()
        self.state_grad.setRange(-20.0, 20.0); self.state_grad.setSingleStep(1.0)
        self.state_grad.setDecimals(2); self.state_grad.setValue(0.0)
        self.state_grad.setEnabled(False)
        self.state_grad.setToolTip(
            "grad_t：当前 state_model.json 的 features 不含该项，输入被禁用；"
            "仅当模型文件启用 grad_t 后才参与预测")
        row.addWidget(info_btn); row.addWidget(pred_btn)
        row.addWidget(QLabel("h")); row.addWidget(self.state_h)
        row.addWidget(QLabel("ΔT")); row.addWidget(self.state_dt)
        row.addWidget(QLabel("grad_t")); row.addWidget(self.state_grad)
        row.addStretch(1)
        lay.addLayout(row)
        hint = QLabel(
            "模型 a_i = A + B cos h + C sin h + D·ΔT（label=SIM-TRUTH，仅相对漂移；"
            "绝对锚 a0 需在轨标定）。真值对比只在 DoE 节点有效：h∈{0,30,45,60,90}，"
            "ΔT∈{−20,0,+20} K。预测结果可在 ③C 作为 control15 的 12 模态输入。")
        hint.setWordWrap(True); hint.setObjectName("Subtitle")
        lay.addWidget(hint)
        self.state_img = QLabel("状态预测 / 真值对比")
        self.state_img.setAlignment(Qt.AlignCenter)
        self.state_img.setMinimumSize(620, 300)
        self.state_img.setStyleSheet("border:1px dashed #2a3a4a;border-radius:8px;color:#6b7f94;")
        lay.addWidget(self.state_img, 2)
        self.state_log = QTextEdit(); self.state_log.setReadOnly(True)
        self.state_log.setMaximumHeight(210)
        lay.addWidget(self.state_log, 1)
        return w

    def run_state_info(self):
        self.state_log.setPlainText("加载状态模型与真值链 ...")
        self._run_process("state_info", {}, self._on_state_info, "状态模型")

    def _on_state_info(self, d):
        self.last_state_info = d
        doc = d.get("model") or {}
        chain = d.get("chain") or {}
        cases = chain.get("cases") or {}
        feats = d.get("features") or doc.get("features") or []
        hold = doc.get("holdout_validation") or {}
        d7 = doc.get("d7_linearity") or {}
        caveat = doc.get("d7_caveat") or {}
        surface = d7.get("surface_level") or {}
        band = d7.get("pd_state_band_N4_N15") or {}
        n5 = (band.get("per_mode") or {}).get("N5") or {}
        even_modes = caveat.get("modes_with_even_component") or []
        lines = [
            "状态模型 label=%s  model=%s" % (doc.get("label"), doc.get("model")),
            "模型文件: %s" % d.get("model_path"),
            "真值链: %s  (%d 工况, label=%s, anchor=%s)" % (
                d.get("chain_path"), len(cases), chain.get("label"),
                chain.get("anchor_case")),
            "features=%s" % (feats,),
            "wavelength=%s nm  condition=%s  ht_correlation=%s  well_conditioned=%s" % (
                doc.get("wavelength_nm"), _fmt(doc.get("condition"), 3),
                _fmt(doc.get("ht_correlation"), 4), doc.get("well_conditioned")),
            "valid_range=%s  参考温度 T0=%s°C（%s）" % (
                doc.get("valid_range"), doc.get("reference_temperature_C"),
                "dT = T − T0"),
            "DoE: h=%s, ΔT=%s" % ((chain.get("doe") or doc.get("doe") or {}).get("h_deg"),
                                  (chain.get("doe") or doc.get("doe") or {}).get("dT_C")),
            "holdout: 训练 h=%s / 留出 h=%s  ok=%s  max_abs_err=%s waves  gate=%s (sigma_PD=%s)" % (
                hold.get("train_h_deg"), hold.get("holdout_h_deg"), hold.get("ok"),
                _fmt(hold.get("max_abs_err_waves"), 6), hold.get("gate"),
                hold.get("sigma_PD_waves")),
            "D7 面形级: even/odd=%s  verdict=%s" % (
                _fmt(surface.get("even_over_odd"), 4), surface.get("verdict")),
            "D7 PD 带: 偶分量模态=%s  N5 even=%s waves（%s）" % (
                even_modes, _fmt(n5.get("even_waves"), 6), caveat.get("note")),
            "note: %s" % doc.get("note"),
            "D7 caveat 不参与拟合吸收；预测仅与 SIM-TRUTH 真值链比较，不是实测标定。",
        ]
        enabled = "grad_t" in feats
        self.state_grad.setEnabled(enabled)
        self.state_log.setPlainText("\n".join(lines))

    def run_state_predict(self):
        payload = {"h_deg": float(self.state_h.value()),
                   "dT": float(self.state_dt.value()),
                   "grad_t": float(self.state_grad.value()) if self.state_grad.isEnabled() else 0.0}
        self._run_process("state_predict", payload, self._on_state_predict, "状态预测")

    def _on_state_predict(self, r):
        self.last_state = r
        pred = r.get("prediction") or {}
        truth = r.get("truth")
        labels = list(NOLL12)
        if isinstance(pred, dict):
            pred_vals = [float(pred.get(k, 0.0)) for k in labels]
        else:
            pred_vals = [float(v) for v in pred]
        truth_vals = None
        if isinstance(truth, dict):
            truth_vals = [float(truth.get(k, 0.0)) for k in labels]
        elif isinstance(truth, (list, tuple)):
            truth_vals = [float(v) for v in truth]
        lines = [
            "工况 h=%s°  ΔT=%s K  grad_t=%s" % (
                _fmt(r.get("h_deg"), 3), _fmt(r.get("dT"), 3), _fmt(r.get("grad_t"), 3)),
            "case=%s  model=%s  label=%s  features=%s" % (
                r.get("case") or "（非 DoE 节点，无真值）", r.get("model"),
                r.get("model_label"), r.get("features")),
            "prediction=%s" % ({k: round(v, 8) for k, v in zip(labels, pred_vals)},),
        ]
        if truth_vals is not None:
            errs = [abs(p - t) for p, t in zip(pred_vals, truth_vals)]
            lines += ["truth=%s" % ({k: round(v, 8) for k, v in zip(labels, truth_vals)},),
                      "max_abs_err=%.6e waves  mean_abs_err=%.6e waves" % (
                          max(errs), sum(errs) / len(errs))]
            lines += ["%s pred=%+.6e truth=%+.6e err=%.3e" % (
                k, p, t, abs(p - t)) for k, p, t in zip(labels, pred_vals, truth_vals)]
        else:
            lines.append("该 (h, ΔT) 不在 DoE 网格上：仅输出模型预测，不伪造真值对比。")
        lines += ["condition=%s  ht_correlation=%s  well_conditioned=%s" % (
            _fmt(r.get("condition"), 3), _fmt(r.get("ht_correlation"), 4),
            r.get("well_conditioned")),
            "结果已写入 last_state，可在 ③C 选择“状态模型预测”作为 control15 的 a_full12。"]
        self.state_log.setPlainText("\n".join(lines))
        try:
            if truth_vals is not None:
                title = "a_i(h=%s°, ΔT=%s K) 预测 vs SIM-TRUTH [waves]" % (
                    _fmt(r.get("h_deg"), 1), _fmt(r.get("dT"), 1))
                pix = _compare_bar_png(labels, pred_vals, truth_vals, title=title,
                                       ylabel="waves", label_pred="状态模型预测",
                                       label_truth="SIM-TRUTH 真值")
            else:
                title = "a_i(h=%s°, ΔT=%s K) 状态模型预测 [waves]" % (
                    _fmt(r.get("h_deg"), 1), _fmt(r.get("dT"), 1))
                pix = _bar_png(labels, pred_vals, title, ylabel="waves")
            self.state_img.setPixmap(pix.scaled(
                self.state_img.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))
        except Exception as e:
            self.state_log.append("plot error: " + str(e))


def _fmt(v, nd=3):
    """Compact numeric formatting for logs (None/non-finite -> '-')."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return "-"
    if f != f or f in (float("inf"), float("-inf")):
        return "-"
    return ("%%.%df" % nd) % f
