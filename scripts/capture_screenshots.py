"""Capture the post-WP7 GUI screenshots from a real offscreen Qt run.

The images are *not* mockups: this script instantiates ``desktop.gui.QtApp``
(the same window Linux users get from ``telescope-gui``), drives the real
service tasks (CCD -> PD -> FEA -> ZMX -> S/control -> state/truth chain ->
S_15/control15) through the normal ``TaskRunner`` worker processes and saves
the actual window contents with ``QWidget.grab()`` under
``docs/figs/screenshots/``.

Every PNG gets a same-name ``.json`` sidecar with the run parameters, seed,
five-level data labels and masked data paths (repository-relative paths for
in-repo data, ``***`` for external/user paths such as the proprietary ZMX).

Usage
-----
    QT_QPA_PLATFORM=offscreen .venv/bin/python scripts/capture_screenshots.py
    # optional: render the real 2.5 m ZMX instead of the labelled example
    QT_QPA_PLATFORM=offscreen TEL_ZMX="/path/to/2.5m.zmx" \\
        .venv/bin/python scripts/capture_screenshots.py

The proprietary ZMX is not committed; without ``--zmx``/``TEL_ZMX`` the ZMX
tab shows a clearly labelled 3-surface *example* prescription (still rendered
by the real GUI code path, sidecar label ``SYNTHETIC-VALIDATED``).
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# Qt must be told it is headless before PySide6 is imported.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OUT_DIR = ROOT / "docs" / "figs" / "screenshots"

TAB_TITLES = [
    "① CCD / PSF",
    "② 相位差反演",
    "③B FEA / 66 项",
    "③A ZMX",
    "③C S / 控制",
    "⑤ 状态模型 / 真值链",
    "⑥ 演示",
]


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
def _rel_or_star(path) -> str:
    """Repository-relative path, or ``***`` for anything outside the repo."""
    try:
        p = Path(path).resolve()
        return p.relative_to(ROOT).as_posix()
    except (ValueError, OSError):
        return "***"


def _mask_argv(argv) -> list[str]:
    """Keep the flags but mask every absolute path argument."""
    out = []
    for arg in argv:
        if os.path.isabs(arg):
            out.append("***")
        else:
            out.append(arg)
    return out


def _env_snapshot() -> dict:
    tel = os.environ.get("TEL_DATA_DIR", "")
    zmx = os.environ.get("TEL_ZMX", "")
    return {
        "QT_QPA_PLATFORM": os.environ.get("QT_QPA_PLATFORM", ""),
        "TEL_DATA_DIR": _rel_or_star(tel) if tel else "",
        "TEL_ZMX": "***" if zmx else "",
    }


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _finite(value, default=None):
    """Return a JSON-safe scalar (numpy numbers -> python, NaN -> default)."""
    try:
        import math

        if value is None:
            return default
        if isinstance(value, bool):
            return value
        f = float(value)
        if math.isnan(f) or math.isinf(f):
            return default
        return f
    except (TypeError, ValueError):
        return value if isinstance(value, (str, list, dict)) else default


def _ztargets(fea: dict) -> dict:
    """The three report targets (nm) from a FEA case detail payload."""
    fit = (fea or {}).get("fit") or {}
    return {k: _finite(v) for k, v in (fit.get("targets_nm") or {}).items()}


# ---------------------------------------------------------------------------
# ZMX input
# ---------------------------------------------------------------------------
def _example_zmx() -> dict:
    """Labelled 3-surface example prescription (the layout unit-test model)."""
    return {
        "aperture_mm": 200.0,
        "stop": 1,
        "wavelengths_um": [0.55],
        "surfaces": [
            {"index": 0, "type": "STANDARD", "curv": 0.0,
             "thickness": 100.0, "diameter": 0.0},
            {"index": 1, "type": "STANDARD", "curv": -1.0 / 2000.0,
             "thickness": -800.0, "glass": "MIRROR", "conic": -1.0,
             "diameter": 100.0},
            {"index": 2, "type": "STANDARD", "curv": 0.0,
             "thickness": 0.0, "diameter": 40.0},
        ],
    }


def _resolve_zmx(args):
    """Return ``(parsed, supplied_real_file, source_description)``."""
    candidates = []
    if args.zmx:
        candidates.append(Path(args.zmx))
    env = os.environ.get("TEL_ZMX", "").strip()
    if env:
        candidates.append(Path(env))
    for candidate in candidates:
        if candidate.is_file():
            from products.zemax.zmx_parser import parse_zmx_file
            return parse_zmx_file(str(candidate)), True, "***"
    if candidates:
        print("WARNING: ZMX not found at the requested path(s); "
              "falling back to the labelled example prescription.",
              file=sys.stderr)
    return _example_zmx(), False, "EXAMPLE (not the proprietary 2.5 m ZMX)"


# ---------------------------------------------------------------------------
# capture driver
# ---------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Capture real offscreen GUI screenshots + sidecar JSON.")
    ap.add_argument("--out", default=str(OUT_DIR),
                    help="output directory (default docs/figs/screenshots)")
    ap.add_argument("--zmx", default="",
                    help="optional real .zmx path (else TEL_ZMX; else example)")
    ap.add_argument("--timeout", type=float, default=180.0,
                    help="per-task idle timeout in seconds")
    args = ap.parse_args(argv)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    from PySide6 import __version__ as pyside_version
    from PySide6.QtWidgets import QApplication
    from desktop.gui import QtApp

    t_start = time.perf_counter()
    app = QApplication.instance() or QApplication([])
    window = QtApp(startup_t0=time.perf_counter())
    window.show()
    app.processEvents()

    common = {
        "generator": "scripts/capture_screenshots.py",
        "captured_at_utc": _now_iso(),
        "platform": {
            "system": platform.system(),
            "qt_qpa_platform": os.environ.get("QT_QPA_PLATFORM", ""),
            "pyside6": pyside_version,
            "python": platform.python_version(),
        },
        "run": {"argv": _mask_argv(sys.argv), "env": _env_snapshot()},
        "window": {"width": window.width(), "height": window.height()},
    }

    results = []

    def wait_idle() -> None:
        t0 = time.monotonic()
        while window.runner.busy() and time.monotonic() - t0 < args.timeout:
            app.processEvents()
            time.sleep(0.05)
        app.processEvents()
        if window.runner.busy():
            raise TimeoutError("GUI worker still busy after %.0f s" % args.timeout)

    def show_tab(index: int) -> None:
        window.tabs.setCurrentIndex(index)
        app.processEvents()

    def capture(name: str, tab_index: int, description: str,
                parameters: dict, seed, labels, sources) -> None:
        show_tab(tab_index)
        app.processEvents()
        pix = window.grab()
        png = out_dir / (name + ".png")
        ok = pix.save(str(png), "PNG")
        if not ok or not png.exists() or png.stat().st_size <= 0:
            raise RuntimeError("could not save %s" % png)
        meta = dict(common)
        meta.update({
            "file": png.name,
            "image": {"width": pix.width(), "height": pix.height(),
                      "bytes": png.stat().st_size},
            "tab": {"index": tab_index, "title": TAB_TITLES[tab_index]},
            "description": description,
            "parameters": parameters,
            "seed": seed,
            "data_labels": labels,
            "data_sources": sources,
        })
        sidecar = out_dir / (name + ".json")
        sidecar.write_text(json.dumps(meta, ensure_ascii=False, indent=2,
                                      default=str), encoding="utf-8")
        results.append((png, sidecar))
        print("PASS capture %s (tab %d, %d bytes)" % (png.name, tab_index,
                                                     png.stat().st_size))

    # 1 -- 首启: the window exactly as the user first sees it.
    capture(
        "01_startup", 0, "首启：Qt 桌面启动状态（未运行任何计算）",
        parameters={
            "active_tab": TAB_TITLES[0],
            "note": "window grabbed right after QMainWindow.show(); "
                    "no service task has run yet",
        },
        seed=None,
        labels=["GUI-BETA"],
        sources=["desktop.qt_app:main -> desktop.gui:run_gui (offscreen)"],
    )

    # 2 -- CCD / PSF: real synthetic-detector run, PSF montage visible.
    window.run_ccd()
    wait_idle()
    if window.psf is None or window.last_ccd is None:
        raise RuntimeError("CCD task produced no PSF stack")
    window.preview_tabs.setCurrentIndex(1)   # "PSF 5 帧"
    last_ccd = window.last_ccd or {}
    ccd_meta = last_ccd.get("meta") or {}
    capture(
        "02_ccd_psf", 0,
        "CCD/PSF：物理探测器链合成 5 帧离焦星像（真实 offscreen 运行）",
        parameters={
            "c4_waves": _finite(window.c4.value()),
            "c8_waves": _finite(window.c8.value()),
            "c9_waves": _finite(window.c9.value()),
            "noise_e": _finite(window.noise.value()),
            "stars": int(window.stars.value()),
            "seed": int(window.seed_box.value()),
            "defocus_waves": [float(x) for x in window._defocus()],
            "exposure_s": _finite(window.exposure.value()),
            "seeing_arcsec": _finite(window.seeing.value()),
            "n_frames": int(len(window.psf)) if window.psf is not None else 0,
            "psf_shape": [int(s) for s in getattr(window.psf, "shape", ())],
            "n_stars_rendered": _finite(ccd_meta.get("n_stars_rendered")),
        },
        seed=int(window.seed_box.value()),
        labels=[last_ccd.get("label", "SYNTHETIC-VALIDATED")],
        sources=["products.ccd.service.run_ccd_pipeline (synthetic detector chain)"],
    )

    # 3 -- PD inversion bar chart (3-term default path, unchanged CORE contract).
    window.run_pd()
    wait_idle()
    last_pd = window.last_pd or {}
    if not last_pd.get("zernike"):
        raise RuntimeError("PD task produced no Zernike result")
    capture(
        "03_pd_inversion", 1,
        "相位差反演：BOBYQA 多起点反演 5 帧 PSF，Z4/Z8/Z9 柱状结果",
        parameters={
            "zernike_waves": {k: _finite(v) for k, v
                              in (last_pd.get("zernike") or {}).items()},
            "terms": list(last_pd.get("terms") or []),
            "nfev": _finite(last_pd.get("nfev")),
            "cost": _finite(last_pd.get("cost")),
            "residual_rms": _finite(last_pd.get("residual_rms")),
            "defocus_waves": [float(x) for x in (window.defocus or [])],
        },
        seed=int(window.seed_box.value()),
        labels=["CORE-VERIFIED"],
        sources=["products.pd.service.invert_psf (products/optics/forward.py)"],
    )

    # 4 -- FEA surface + Zernike bar chart.
    case_id = "M1_distributed_0deg"
    window.load_case(case_id)
    wait_idle()
    last_fea = window.last_fea or {}
    case = last_fea.get("case") or {}
    if not (last_fea.get("fit") or {}).get("terms"):
        raise RuntimeError("FEA task produced no 66-term fit")
    is_synthetic = bool(case.get("synthetic", False))
    fea_label = "SYNTHETIC-VALIDATED" if is_synthetic else "FEA-PROVISIONAL"
    capture(
        "04_fea_surface", 2,
        "FEA：M1 面形（nm）+ 66 项 Zernike 拟合柱状图（Abaqus/CalculiX 工况）",
        parameters={
            "case_id": case_id,
            "load_case": case.get("load_case"),
            "surface": case.get("surface"),
            "synthetic": is_synthetic,
            "n_points": _finite(case.get("n_points")),
            "targets_nm": _ztargets(last_fea),
            "fit_rms_nm": _finite((last_fea.get("fit") or {}).get("rms_nm")),
            "residual_rms_nm": _finite(
                (last_fea.get("fit") or {}).get("residual_rms_nm")),
        },
        seed=None,
        labels=[fea_label],
        sources=[_rel_or_star(ROOT / "data" / "fea_cases" / str(case.get("file", ""))),
                 "products.sensitivity.service.case_detail (66-term fit)"],
    )

    # 5 -- ZMX layout (real proprietary prescription when supplied, else example).
    parsed, real_zmx, zmx_source = _resolve_zmx(args)
    window._on_zmx((Path(zmx_source).name if real_zmx else "example.zmx", parsed))
    wait_idle()
    zmx_meta = getattr(window, "last_zmx", {}) or {}
    zmx_parsed = zmx_meta.get("parsed") or parsed
    if not zmx_parsed.get("surfaces"):
        raise RuntimeError("ZMX layout produced no surfaces")
    capture(
        "05_zmx_layout", 3,
        ("ZMX 布局：光路 2D 剖面 + 3D 渲染（真实 ZMX 处方由 GUI 解析并渲染）"
         if real_zmx else
         "ZMX 布局：内置 3 面示例处方的 2D 剖面 + 3D 渲染（本机未提供专有 "
         "ZMX；走真实 GUI 解析与渲染路径）"),
        parameters={
            "zmx_supplied": real_zmx,
            "zmx_path": ("***" if real_zmx
                         else "example (built-in 3-surface prescription)"),
            "surface_count": len(zmx_parsed.get("surfaces") or []),
            "aperture_mm": _finite(zmx_parsed.get("aperture_mm")),
            "stop": zmx_parsed.get("stop"),
            "wavelengths_um": list(zmx_parsed.get("wavelengths_um") or []),
        },
        seed=None,
        labels=["EXTERNAL-CHECK" if real_zmx else "SYNTHETIC-VALIDATED"],
        sources=[zmx_source,
                 "products.zemax.zmx_parser -> products.zemax.layout "
                 "(real GUI worker task zmx_layout)"],
    )

    # 6 -- S / control: heatmap + provenance, with the u solve appended.
    window.run_s()
    wait_idle()
    last_s = window.last_s or {}
    if not last_s.get("values"):
        raise RuntimeError("S task produced no sensitivity matrix")
    window.run_u()
    wait_idle()
    u_log = window.ctrl_log.toPlainText()
    # Re-render the S view so the provenance line (source/label/rank/cond)
    # is visible in the screenshot, then append the control-solve log.
    window._on_s(last_s)
    window.ctrl_log.append("\n" + u_log)
    show_tab(4)
    app.processEvents()
    capture(
        "06_s_control", 4,
        "S / 控制：灵敏度矩阵热图 + 来源标注（EXTERNAL-CHECK Zemax S）+ 控制量 u",
        parameters={
            "source": last_s.get("source"),
            "label": last_s.get("label"),
            "rank": _finite(last_s.get("rank")),
            "condition": _finite(last_s.get("condition")),
            "nullspace": last_s.get("nullspace"),
            "target_names": list(last_s.get("target_names") or []),
            "control_names": list(last_s.get("control_names") or []),
            "control_log": u_log,
        },
        seed=None,
        labels=[last_s.get("label", "EXTERNAL-CHECK")],
        sources=["data/zemax/sensitivity_zemax_full.json (EXTERNAL-CHECK)",
                 "products.control.service.sensitivity/control"],
    )

    # 7 -- State model / truth chain (post-WP7): info log + DoE-node compare.
    window.run_state_info()
    wait_idle()
    info = window.last_state_info or {}
    model_doc = info.get("model") or {}
    if model_doc.get("label") != "SIM-TRUTH":
        raise RuntimeError("state model label is not SIM-TRUTH")
    window.state_h.setValue(30.0)
    window.state_dt.setValue(0.0)
    window.run_state_predict()
    wait_idle()
    last_state = window.last_state or {}
    if not last_state.get("prediction"):
        raise RuntimeError("state predict produced no prediction")
    capture(
        "07_state_truth", 5,
        "状态模型 / 真值链：a_i(h,ΔT) 预测与 SIM-TRUTH 真值在 DoE 节点对比；"
        "非实测标定（D7 caveat 与 holdout 门限见日志）",
        parameters={
            "h_deg": _finite(last_state.get("h_deg")),
            "dT": _finite(last_state.get("dT")),
            "case": last_state.get("case"),
            "model_label": last_state.get("model_label"),
            "features": last_state.get("features"),
            "prediction_keys": sorted(
                (last_state.get("prediction") or {}).keys(),
                key=lambda k: int(k[1:]) if k.startswith("N") and k[1:].isdigit() else 999),
            "truth_at_doe_node": isinstance(last_state.get("truth"), dict),
            "holdout_max_abs_err_waves": _finite(
                (model_doc.get("holdout_validation") or {}).get("max_abs_err_waves")),
            "d7_verdict": ((model_doc.get("d7_linearity") or {})
                           .get("surface_level") or {}).get("verdict"),
            "state_log": window.state_log.toPlainText(),
        },
        seed=None,
        labels=["SIM-TRUTH"],
        sources=["data/state_model/state_model.json (SIM-TRUTH)",
                 "data/state_model/grid_sag_truth_chain.json (SIM-TRUTH truth chain)",
                 "products.state_model.predict"],
    )

    # 8 -- S_15 (12x5) + data-driven control-row selection, EXTERNAL-CHECK.
    window.run_s15()
    wait_idle()
    last_s15 = window.last_s15 or {}
    s15 = last_s15.get("s") or {}
    sel15 = last_s15.get("selection") or {}
    if s15.get("label") != "EXTERNAL-CHECK" or not s15.get("matrix"):
        raise RuntimeError("S_15 task did not return the measured EXTERNAL-CHECK matrix")
    capture(
        "08_s15_selection", 4,
        "S_15：ZOS-API 外部核对 12×5 灵敏度矩阵 + D3/D4 数据驱动选行（N4/N8/N7），"
        "来源为许可 Zemax 的 EXTERNAL-CHECK 数据",
        parameters={
            "s15_source": s15.get("source"),
            "label": s15.get("label"),
            "shape": [len(s15.get("targets") or []),
                      len(s15.get("control_names") or [])],
            "selected": list(sel15.get("selected") or []),
            "threshold_abs": _finite(sel15.get("threshold_abs")),
            "max_modes": int(window.ctrl_max_modes.value()),
            "rank": _finite(sel15.get("rank")),
            "condition": _finite(sel15.get("condition")),
            "near_tie": sel15.get("near_tie"),
            "rescue_used": sel15.get("rescue_used"),
            "ok": sel15.get("ok"),
            "s15_log": window.ctrl15_log.toPlainText(),
        },
        seed=None,
        labels=["EXTERNAL-CHECK"],
        sources=["data/zemax/sensitivity_zemax_full15.json (EXTERNAL-CHECK)",
                 "products.control.service.sensitivity15/select_control_modes"],
    )

    # 9 -- control15 from the state-model prediction; routing + u solve.
    window.ctrl_source.setCurrentIndex(window.ctrl_source.findData("state"))
    window.run_control15()
    wait_idle()
    c15 = window.last_control15 or {}
    if c15.get("ok") is not True:
        raise RuntimeError("control15(state) failed: %s" % c15.get("note"))
    c15_sel = c15.get("selection") or {}
    capture(
        "09_control15_routing", 4,
        "control15：以状态模型 12 模态预测为 a_full12，选行后求解控制量 u "
        "并给出模态→控制通道的路由（部分模态归入 background）",
        parameters={
            "source": "state_model prediction (SIM-TRUTH)",
            "selected": list(c15.get("selected") or []),
            "selected_norms": {k: _finite(v) for k, v
                               in (c15_sel.get("selected_norms") or {}).items()},
            "rank": _finite(c15.get("rank")),
            "condition": _finite(c15.get("condition")),
            "threshold_abs": _finite(c15_sel.get("threshold_abs")),
            "threshold": _finite(getattr(window, "_c15_threshold", None)),
            "max_modes": int(getattr(window, "_c15_max_modes", 0) or 0),
            "u": [float(v) for v in (c15.get("u") or [])],
            "targets": list(c15.get("targets") or []),
            "control_names": list(c15.get("control_names") or []),
            "control15_log": window.ctrl15_log.toPlainText(),
        },
        seed=None,
        labels=["EXTERNAL-CHECK", "SIM-TRUTH"],
        sources=["data/zemax/sensitivity_zemax_full15.json (EXTERNAL-CHECK)",
                 "data/state_model/state_model.json (SIM-TRUTH a_full12)",
                 "products.control.service.control15"],
    )

    # close the window deterministically (stops the task runner)
    try:
        window.close()
        app.processEvents()
    except Exception as exc:  # pragma: no cover - shutdown best effort
        print("WARNING: window close: %s" % exc, file=sys.stderr)

    elapsed = time.perf_counter() - t_start
    print("SCREENSHOTS_OK %d images in %s (%.1f s)"
          % (len(results), out_dir, elapsed))
    for png, sidecar in results:
        print("  %s + %s" % (png.name, sidecar.name))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
