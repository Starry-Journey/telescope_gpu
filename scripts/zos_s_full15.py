r"""Full 12-term M2 sensitivity measurement: S_15 (12x5) + pointing P (2x5).

WP2 of《Agent工作指令_15项扩展与全局状态辨识_20261203.md》: extend the
zos_s_full.py probe protocol from the 4-term raw table (Noll 4/7/8/11) to
Noll 4..15 (12 modes, decision D1/D2 — true Noll numbering, see
products/optics/zernike.py::NOLL_TERM_MAP).  The probe protocol is unchanged:
fresh reload per perturbed state, central difference at delta=0.01,
mrad->deg for tilts, waves @ 0.7 um (Zemax native) — the 632.8 nm scale
factor is applied downstream by products/control/service.py.

Output: data/zemax/sensitivity_zemax_full15.json
    S_Z15: 12x5 (Noll 4..15 rows x 5 control columns)
    P:     2x5 pointing rows (identical protocol to the full.json file)
    stacked: optional [S_Z15; P] 17x5 rank/cond diagnostics
    label = EXTERNAL-CHECK, note carries the Noll mapping.

Run (licensed Zemax environment, Windows):
    py -3.13 scripts\zos_s_full15.py --out data\zemax
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from zos_sensitivity import (CONTROLS, DEFAULT_ZMX, ZOS_DIR, connect,
                             read_table)

F_SYS_MM = 20625.0                 # system effective focal length (document p.13)
ARCSEC_PER_RAD = 206264.806

# Noll 4..15 -> ZernikeStandardCoefficients term index (= Noll j).
# N12..N15 follow the published Noll table (see zernike.py; the instruction's
# table tail had (4,±1) modes that violate Zernike parity and do not exist).
NOLL15 = {"N%d" % j: j for j in range(4, 16)}
ASTIG_TARGETS = ("N5", "N6")       # blindness-evidence rows (kept from v2 口径)


def _isnum(q: str) -> bool:
    try:
        float(q)
        return True
    except ValueError:
        return False


def onaxis_chief_image_mm(system, ZOSAPI, tag: str):
    """像坐标 of field (0,0) from the StandardSpot report (chief-ray position)."""
    ana = system.Analyses.New_Analysis(ZOSAPI.Analysis.AnalysisIDM.StandardSpot)
    ana.ApplyAndWaitForCompletion()
    txt = Path(r"C:\temp") / ("zs_%s.txt" % tag)
    ana.GetResults().GetTextFile(str(txt))
    ana.Close()
    vals = None
    cur_field = None
    for enc in ("utf-16", "utf-8", "latin-1"):
        try:
            with open(txt, encoding=enc) as fh:
                for line in fh:
                    s = line.strip()
                    if s.startswith("视场坐标"):
                        nums = [q for q in s.replace(":", " ").split() if _isnum(q)]
                        cur_field = ((float(nums[-2]), float(nums[-1]))
                                     if len(nums) >= 2 else None)
                    elif s.startswith("像坐标") and cur_field is not None:
                        nums = [q for q in s.replace(":", " ").split() if _isnum(q)]
                        if (len(nums) >= 2 and abs(cur_field[0]) < 1e-12
                                and abs(cur_field[1]) < 1e-12):
                            vals = (float(nums[-2]), float(nums[-1]))
                        cur_field = None
            break
        except UnicodeError:
            continue
    return vals


def probe(ZOSAPI, system, zmx: Path, tmp: Path, surface: int,
          control: str, delta: float, tag: str):
    """Fresh-load one perturbed state -> Noll 4..15 table + chief image (mm)."""
    from zos_sensitivity import apply_perturbation
    if not system.LoadFile(str(zmx), False):
        raise RuntimeError("reload failed")
    if control != "__base__":
        apply_perturbation(system, surface, control, delta)
    ana = system.Analyses.New_Analysis(
        ZOSAPI.Analysis.AnalysisIDM.ZernikeStandardCoefficients)
    ana.ApplyAndWaitForCompletion()
    ana.GetResults().GetTextFile(str(tmp))
    ana.Close()
    table = read_table(tmp)
    z = {t: float(table.get(j, 0.0)) for t, j in NOLL15.items()}
    img = onaxis_chief_image_mm(system, ZOSAPI, tag)
    return z, img


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zmx", default=DEFAULT_ZMX)
    ap.add_argument("--out", default="data/zemax")
    ap.add_argument("--surface", type=int, default=4)
    ap.add_argument("--delta", type=float, default=0.01)
    ap.add_argument("--zos-dir", default=ZOS_DIR)
    ap.add_argument("--tmp", default=r"C:\temp\zos_full15.txt")
    args = ap.parse_args()

    zmx = Path(args.zmx)
    if not zmx.exists():
        print("ZMX not found:", zmx)
        return 2
    tmp = Path(args.tmp)
    tmp.parent.mkdir(parents=True, exist_ok=True)
    d = float(args.delta)

    ZOSAPI, app = connect(args.zos_dir)
    system = app.PrimarySystem
    if system is None or not system.LoadFile(str(zmx), False):
        print("LoadFile failed / no PrimarySystem")
        app.CloseApplication()
        return 3

    t0 = time.time()
    zb, imgb = probe(ZOSAPI, system, zmx, tmp, args.surface, "__base__", 0.0,
                     "base15")
    print("baseline " + " ".join("%s=%.6f" % (t, zb[t]) for t in NOLL15)
          + " | img=%s" % (imgb,))
    if imgb is None:
        print("pointing observable unavailable")
        app.CloseApplication()
        return 3

    rows = {t: {} for t in NOLL15}
    prot = {"theta_x": {}, "theta_y": {}}
    for control in CONTROLS:
        zm = zp = None
        im_m = im_p = None
        for sign, tag in ((-1.0, "n"), (+1.0, "p")):
            z, img = probe(ZOSAPI, system, zmx, tmp, args.surface,
                           control, sign * d, control + tag)
            if sign < 0:
                zm, im_m = z, img
            else:
                zp, im_p = z, img
        for t in NOLL15:
            rows[t][control] = (zp[t] - zm[t]) / (2.0 * d)
        for ax, k in (("theta_x", 0), ("theta_y", 1)):
            shift = im_p[k] - im_m[k]
            prot[ax][control] = shift / F_SYS_MM * ARCSEC_PER_RAD / (2.0 * d)
        print("%-15s " % control + " ".join(
            "d%s=%+.6f" % (t, zp[t] - zm[t]) for t in NOLL15)
            + " dimg=(%+.4f, %+.4f) mm" % (im_p[0] - im_m[0], im_p[1] - im_m[1]))

    controls = list(CONTROLS)
    S15 = [[rows[t][c] for c in controls] for t in NOLL15]
    P = [[prot["theta_x"][c] for c in controls],
         [prot["theta_y"][c] for c in controls]]
    Astig = [[rows[t][c] for c in controls] for t in ASTIG_TARGETS]
    A_full = np.asarray(S15 + P, dtype=float)
    sv = np.linalg.svd(A_full, compute_uv=False)
    rank = int(np.sum(sv > 1e-10 * max(float(sv[0]), 1e-12)))
    cond = float(sv[0] / sv[-1]) if sv[-1] > 0 else float("inf")

    units = {"m2_focus": "mm", "m2_decenter_x": "mm", "m2_decenter_y": "mm",
             "m2_tilt_x": "mrad", "m2_tilt_y": "mrad"}
    doc = {
        "source": "ZOS-API Ansys Zemax OpticStudio (licensed, real ZMX)",
        "zmx": zmx.name,
        "surface": args.surface,
        "delta": d,
        "f_sys_mm": F_SYS_MM,
        "controls": controls,
        "control_units": [units[c] for c in controls],
        "noll_map": {t: NOLL15[t] for t in NOLL15},
        "noll_note": "true Noll numbering (N7 = y coma (3,-1), N8 = x coma "
                     "(3,1)); N12..N15 = (4,2),(4,-2),(4,4),(4,-4) per the "
                     "published Noll table; see "
                     "products/optics/zernike.py::NOLL_TERM_MAP",
        "wavelength_um": 0.7,
        "S_Z15": {"targets": list(NOLL15), "matrix": S15,
                  "unit": "waves/(mm or mrad) @ 0.7 um",
                  "note": "M2 pose -> exit-pupil wavefront, Noll 4..15 (12 modes)"},
        "S_astig": {"targets": list(ASTIG_TARGETS), "matrix": Astig,
                    "unit": "waves/(mm or mrad)",
                    "note": "M2->astigmatism evidence rows; near-zero supports "
                            "'M2 blind to astigmatism' without using S_F"},
        "P": {"targets": ["theta_x", "theta_y"], "matrix": P,
              "unit": "arcsec/(mm or mrad)",
              "note": "on-axis chief-ray image displacement / f_sys "
                      "(StandardSpot per-field 像坐标)"},
        "stacked17x5": {"matrix": A_full.tolist(),
                        "targets": list(NOLL15) + ["theta_x", "theta_y"],
                        "rank": rank, "condition": cond,
                        "singular_values": sv.tolist(),
                        "note": "[S_Z15; P] diagnostics; the control stack is "
                                "built by select_control_modes (WP3), not here"},
        "baseline": zb,
        "elapsed_s": round(time.time() - t0, 2),
        "label": "EXTERNAL-CHECK",
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    jp = out / "sensitivity_zemax_full15.json"
    jp.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nstacked 17x5: rank=%d cond=%.2f sv=%s" % (
        rank, cond, ["%.3g" % v for v in sv[:6]]))
    print("wrote", jp, "in %.1fs" % doc["elapsed_s"])
    system.Close(False)
    app.CloseApplication()
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc()
        sys.exit(1)
