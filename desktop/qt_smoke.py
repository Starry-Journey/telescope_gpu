"""Headless Qt GUI smoke test (no window needed).

Run from repo:
    QT_QPA_PLATFORM=offscreen PYTHONPATH=. python3 desktop/qt_smoke.py

It exercises all seven post-WP7 tabs at the handler level:
CCD preview/star frame, 3-term and 12-term PD bars, FEA bar, legacy S/u
(through the real worker protocol), state model / truth chain, S_15 row
selection, and control15 routing.  The full worker CLI/E2E path is covered
separately by ``desktop/e2e_smoke.py``; this file is the fast regression net
for tab handlers and their images/logs.
"""
import json
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PySide6.QtWidgets import QApplication
from desktop.gui import QtApp
from desktop.protocol import make_job
from desktop.worker import run_worker
from products.sensitivity import service as sens
from products.ccd.service import run_ccd_pipeline

NOLL12 = ["N%d" % i for i in range(4, 16)]


def run_task(task, payload=None):
    """Run one real worker task and parse its JSON result file."""
    with tempfile.TemporaryDirectory() as td:
        job = Path(td) / "job.json"
        res = Path(td) / "result.json"
        job.write_text(json.dumps(make_job(task, payload or {}, task)),
                       encoding="utf-8")
        if run_worker(task, str(job), str(res)) is not None:
            raise AssertionError("run_worker must return None")
        return json.loads(res.read_text(encoding="utf-8"))


app = QApplication([])
w = QtApp()

titles = [w.tabs.tabText(i) for i in range(w.tabs.count())]
assert titles == ["① CCD / PSF", "② 相位差反演", "③B FEA / 66 项", "③A ZMX",
                  "③C S / 控制", "⑤ 状态模型 / 真值链", "⑥ 演示"], titles

# --- CCD / PSF --------------------------------------------------------------
r = run_ccd_pipeline(0.3, 0.1, -0.05, 2.0, 8, [-1, 0, 1])
w._on_ccd(r)
assert w.star_img.pixmap() is not None, "star frame pixmap missing"
assert w.ccd_img.pixmap() is not None, "PSF montage missing"
assert w.star_combo.count() == 3, "star frame selector missing"

# --- PD: 3-term default and 12-term post-WP7 path ---------------------------
w._on_pd({"zernike": {"Z4": 0.306, "Z8": 0.091, "Z9": -0.045},
          "nfev": 151, "cost": 1.2e-7, "residual_rms": 0.01})
assert w.pd_img.pixmap() is not None, "PD bar missing"
out = ROOT / "results" / "qt_smoke"
out.mkdir(parents=True, exist_ok=True)
w.pd_img.pixmap().save(str(out / "pd_bar.png"), "PNG")
z12 = {k: 0.001 * (i + 1) for i, k in enumerate(NOLL12)}
w.pd_terms.setCurrentIndex(w.pd_terms.findData("12"))
w._on_pd({"zernike": z12, "terms": list(NOLL12), "nfev": 3832,
          "cost": 3.8e-20, "residual_rms": 0.004})
assert w.pd_img.pixmap() is not None, "12-term PD bar missing"
w.pd_img.pixmap().save(str(out / "pd12_bar.png"), "PNG")

# --- FEA --------------------------------------------------------------------
# auto3d would start the real fea_viz worker through QProcess; leave that to
# e2e_smoke so this handler sweep stays synchronous and deterministic.
w.auto3d.setChecked(False)
w._on_fea(sens.case_detail("M1_distributed_0deg"))
assert w.fea_bar.pixmap() is not None, "FEA bar missing"

# --- ③C legacy S + u through the real worker protocol ----------------------
w._on_s(run_task("s"))
assert w.ctrl_img.pixmap() is not None, "S heatmap missing"
assert "S=" in w.ctrl_log.toPlainText(), "S log missing values"
w._on_u(run_task("u", {"target": [0.23377, -0.09266, 0.04633]}))
assert w.last_u.get("u") and len(w.last_u["u"]) == 5, "u not solved"
assert "u=None" not in w.ctrl_log.toPlainText(), "u handler still reads control"
assert "控制量:" in w.ctrl_log.toPlainText()

# --- ⑤ state model / truth chain ------------------------------------------
w._on_state_info(run_task("state_info"))
assert w.last_state_info.get("model", {}).get("label") == "SIM-TRUTH"
pred = run_task("state_predict", {"h_deg": 30.0, "dT": 0.0})
w._on_state_predict(pred)
st = w.last_state or {}
assert st.get("case") == "h030_dT+00", st.get("case")
assert isinstance(st.get("truth"), dict) and len(st["truth"]) == 12
assert len(st.get("prediction") or {}) == 12
assert w.state_img.pixmap() is not None, "state prediction image missing"
w.state_img.pixmap().save(str(out / "state_prediction.png"), "PNG")

# --- ③C S_15 + control15 (a_full12 from state prediction) ------------------
w._on_s15(run_task("s15"))
s15 = w.last_s15 or {}
assert s15["s"]["label"] == "EXTERNAL-CHECK"
assert len(s15["s"]["matrix"]) == 12 and len(s15["s"]["matrix"][0]) == 5
assert w.ctrl15_img.pixmap() is not None, "S_15 heatmap missing"
w.ctrl15_img.pixmap().save(str(out / "s15_heatmap.png"), "PNG")
a12 = [float(st["prediction"][k]) for k in NOLL12]
w._on_control15(run_task("control15", {
    "a_full12": a12, "theta_target": [0.0, 0.0], "threshold": 0.05,
    "max_modes": 3, "cond_limit": 1.0e4, "use_bounds": True}))
c15 = w.last_control15 or {}
assert c15.get("ok") is True, c15.get("note")
assert len(c15.get("u") or []) == 5
assert c15.get("routing"), "routing missing"
assert w.ctrl15_img.pixmap() is not None, "control15 image missing"
w.ctrl15_img.pixmap().save(str(out / "control15_routing.png"), "PNG")

# --- save the remaining images ---------------------------------------------
for name, widget in (("star.png", w.star_img),
                     ("psf_montage.png", w.ccd_img),
                     ("fea_bar.png", w.fea_bar),
                     ("s_heatmap.png", w.ctrl_img)):
    widget.pixmap().save(str(out / name), "PNG")
print("QT_SMOKE_OK", out)
