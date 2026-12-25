"""Automated E2E smoke for the Qt GUI (offscreen).

Mimics the manual E2E checklist:
  1. startup log line
  2. CCD 5-frame generation + star frame + PSF montage
  3. PD inversion + Z4/Z8/Z9 bar chart (dict zernike)
  4. FEA case + surface plot + top-15 bar chart
  5. S/control heatmap + u solve
  5b. measured sensitivity closed loop
  5c. post-WP7: state info/predict, S_15 selection, control15,
      and 12-term PD (Noll 4-15) feeding control15
  6. export directory artifacts (including S_15/control15/state)
  7. cancel a running task: no task_* residue, TASK cancel log
  8. immediate rerun after cancel succeeds

Run:  py -3.13 desktop/e2e_smoke.py
Artifacts land in results/e2e/<date>/.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PySide6.QtWidgets import QApplication
from desktop.gui import QtApp

OUT = ROOT / "results" / "e2e" / time.strftime("%Y-%m-%d")
OUT.mkdir(parents=True, exist_ok=True)

_T0 = time.perf_counter()
app = QApplication([])
w = QtApp(startup_t0=_T0)
w.show()
app.processEvents()
import time as _t
w._log("startup %.2fs (entry->show)" % (_t.perf_counter() - _T0))
app.processEvents()


def wait_idle(timeout=120.0):
    t0 = time.monotonic()
    while w.runner.busy() and time.monotonic() - t0 < timeout:
        app.processEvents()
        time.sleep(0.05)
    app.processEvents()
    return not w.runner.busy()


def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name, flush=True)
    if not cond:
        raise SystemExit("E2E failed at " + name)


results = {}

# 1. startup log
log = w.log_path.read_text(encoding="utf-8") if w.log_path.exists() else ""
check("startup log line", "startup" in log)

# 2. CCD
t0 = time.monotonic()
w.run_ccd()
check("ccd idle", wait_idle())
results["ccd_s"] = time.monotonic() - t0
check("star frame pixmap", w.star_img.pixmap() is not None)
check("psf montage pixmap", w.ccd_img.pixmap() is not None)
check("psf frames >= 2", len(getattr(w, "psf", [])) >= 2)

# 3. PD
t0 = time.monotonic()
w.run_pd()
check("pd idle", wait_idle())
results["pd_s"] = time.monotonic() - t0
check("pd bar pixmap", w.pd_img.pixmap() is not None)
check("pd result dict", isinstance(w.last_pd.get("zernike"), dict))

# 4. FEA
t0 = time.monotonic()
w.load_case("M1_distributed_0deg")
check("fea idle", wait_idle())
results["fea_s"] = time.monotonic() - t0
check("fea surface pixmap", w.fea_img.pixmap() is not None)
check("fea bar pixmap", w.fea_bar.pixmap() is not None)

# 5. S + u
t0 = time.monotonic()
w.run_s()
check("s idle", wait_idle())
results["s_s"] = time.monotonic() - t0
check("s heatmap pixmap", w.ctrl_img.pixmap() is not None)
s_log = w.ctrl_log.toPlainText()
check("s log values", "S=" in s_log and "label=" in s_log)
t0 = time.monotonic()
w.run_u()
check("u idle", wait_idle())
results["u_s"] = time.monotonic() - t0
u_log = w.ctrl_log.toPlainText()
check("u log values", "控制量:" in u_log and "u=[" in u_log)
check("u solved", "u=None" not in u_log and bool(w.last_u.get("u")))

# 5b. measured sensitivity closed loop (CCD+PD -> S)
t0 = time.monotonic()
w.run_sens_demo()
check("sens idle", wait_idle(timeout=600.0))
results["sens_s"] = time.monotonic() - t0
sens_log = w.ctrl_log.toPlainText()
check("sens label", "SYNTHETIC-VALIDATED" in sens_log)
check("sens heatmap pixmap", w.ctrl_img.pixmap() is not None)
check("sens quality", "corr=" in sens_log and "err_rms=" in sens_log)

# 5c. post-WP7: state model / truth chain, S_15, control15
t0 = time.monotonic()
w.run_state_info()
check("state info idle", wait_idle())
check("state info SIM-TRUTH", (w.last_state_info.get("model") or {}).get("label") == "SIM-TRUTH")
check("state info chain", isinstance((w.last_state_info.get("chain") or {}).get("cases"), dict))
t0 = time.monotonic()
w.state_h.setValue(30.0); w.state_dt.setValue(0.0)
w.run_state_predict()
check("state predict idle", wait_idle())
results["state_s"] = time.monotonic() - t0
check("state prediction 12 modes", len(w.last_state.get("prediction") or {}) == 12)
check("state truth at DOE node", isinstance(w.last_state.get("truth"), dict))
check("state compare pixmap", w.state_img.pixmap() is not None)

t0 = time.monotonic()
w.run_s15()
check("s15 idle", wait_idle())
results["s15_s"] = time.monotonic() - t0
check("s15 matrix 12x5", len(w.last_s15["s"]["matrix"]) == 12 and
      len(w.last_s15["s"]["control_names"]) == 5)
check("s15 EXTERNAL-CHECK", w.last_s15["s"].get("label") == "EXTERNAL-CHECK")
check("s15 selection ok", bool((w.last_s15.get("selection") or {}).get("ok")))
check("s15 heatmap pixmap", w.ctrl15_img.pixmap() is not None)

t0 = time.monotonic()
w.ctrl_source.setCurrentIndex(w.ctrl_source.findData("state"))
w.run_control15()
check("control15(state) idle", wait_idle())
results["control15_state_s"] = time.monotonic() - t0
check("control15(state) ok", w.last_control15.get("ok") is True)
check("control15(state) u", len(w.last_control15.get("u") or []) == 5)
check("control15 routing pixmap", w.ctrl15_img.pixmap() is not None)

# 12-term PD is the slow path (~22 s measured); feed it into control15 too
t0 = time.monotonic()
w.pd_terms.setCurrentIndex(w.pd_terms.findData("12"))
w.run_pd()
check("pd12 idle", wait_idle(timeout=180.0))
results["pd12_s"] = time.monotonic() - t0
check("pd12 zernike 12 modes", len(w.last_pd.get("zernike") or {}) == 12)
check("pd12 bar pixmap", w.pd_img.pixmap() is not None)
w.ctrl_source.setCurrentIndex(w.ctrl_source.findData("pd"))
w.run_control15()
check("control15(pd12) idle", wait_idle())
check("control15(pd12) ok", w.last_control15.get("ok") is True)
check("control15(pd12) u", len(w.last_control15.get("u") or []) == 5)

# 6. export directory
outdir = w.export_all(str(OUT / "export"))
print("export dir:", outdir)

# 7. cancel: start CCD again and cancel quickly
w.run_ccd()
app.processEvents()
time.sleep(0.3)
app.processEvents()
cancelled = w.runner.cancel()
check("cancel returned", cancelled)
t0 = time.monotonic()
while w.runner.busy() and time.monotonic() - t0 < 10:
    app.processEvents()
    time.sleep(0.05)
app.processEvents()
check("runner idle after cancel", not w.runner.busy())
residue = list(Path(w.runner.task_root).glob("task_*"))
check("no task_* residue", residue == [])

# 8. immediate rerun after cancel
w.run_ccd()
check("rerun after cancel", wait_idle())
check("rerun produced psf", len(getattr(w, "psf", [])) >= 2)

# logs
log = w.log_path.read_text(encoding="utf-8") if w.log_path.exists() else ""
check("TASK ok log", "TASK ok" in log)
check("TASK cancel log", "TASK cancel" in log)
check("export dir exists", outdir is not None and (Path(outdir) / "manifest.json").exists())
if outdir is not None:
    exported = {p.name for p in Path(outdir).iterdir()}
    for name in ("s15_result.json", "control15_result.json", "state_result.json",
                 "control15_routing.png", "state_prediction.png"):
        check("export " + name, name in exported)

# evidence
(OUT / "qt_gui.log").write_text(log, encoding="utf-8")
w.tabs.setCurrentIndex(0); app.processEvents()
w.grab().save(str(OUT / "tab_ccd.png"), "PNG")
w.tabs.setCurrentIndex(1); app.processEvents()
w.grab().save(str(OUT / "tab_pd.png"), "PNG")
w.tabs.setCurrentIndex(2); app.processEvents()
w.grab().save(str(OUT / "tab_fea.png"), "PNG")
w.tabs.setCurrentIndex(4); app.processEvents()
w.grab().save(str(OUT / "tab_ctrl.png"), "PNG")
w.tabs.setCurrentIndex(5); app.processEvents()
w.grab().save(str(OUT / "tab_state.png"), "PNG")
import json
(OUT / "timings.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
print("E2E_OK", OUT, results)

