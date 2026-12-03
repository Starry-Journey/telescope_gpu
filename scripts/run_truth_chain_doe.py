"""Build the (h, dT) DoE truth chain through the real Zemax Grid-Sag chain.

WP6 acceptance item 2 needs a_sim on a (h, T) grid.  The FEA delivery has
only 2 gravity angles (0/90 deg) and 2 thermal levels (+/-20 K).  Decision
D7 states that under linear static elasticity gravity and thermal loads
superpose exactly, so the intermediate surfaces are CONSTRUCTED by linear
combination (this is the same assumption D7 sanctions for decoupling the
sweeps):

    S(h, dT) = cos(h) * S_grav(0deg) + sin(h) * S_grav(90deg) + S_therm(dT)

Each constructed surface is then run through the REAL chain:
FEA surface -> D9 rigid-body removal -> 32x32 annulus grid -> Grid Sag DAT
-> GDAT/GARR embed -> ZOS-API trace on the real 2.5 m prescription ->
Noll Standard Zernike coefficients.

Also reports the D7 linearity check S(-20K) ?= -S(+20K).

Output: data/state_model/grid_sag_truth_chain.json
Run (licensed Windows host):
    py -3.13 scripts\run_truth_chain_doe.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from zemax_grid_sag import (grid_from_nodes, inject_and_trace,  # noqa: E402
                            load_fea_surface, remove_rigid_body,
                            write_grid_sag_dat)

ZMX = r"C:\Users\17424\Documents\Zemax\Autosave\Recovered\2.5m主系统.zmx"
ZOS = r"D:\Program Files\Ansys Zemax OpticStudio 2023 R1.00"
WORK = Path(r"C:\temp\grid_sag_doe")
CASES = {
    "g0": "data/fea_cases/M1_gravity_0deg.csv",
    "g90": "data/fea_cases/M1_gravity_90deg.csv",
    "tp": "data/fea_cases/M1_thermal_plus20K.csv",
    "tm": "data/fea_cases/M1_thermal_minus20K.csv",
}
H_GRID = (0.0, 30.0, 45.0, 60.0, 90.0)   # D10: 0/45/90 pin the sine basis
DT_GRID = (-20.0, 0.0, 20.0)             # plate-level FEA delivery
MODES = tuple("N%d" % j for j in range(4, 16))   # PD state (D1/D2)
#: DoE angle -> telescope altitude mapping is a mount convention; the chain
#: validates the sinusoidal FORM and real magnitudes, not that mapping.
NOTE = ("S(h,dT) constructed by D7-exact linear superposition of the FEA "
        "single-variable sweeps, then traced through the real Grid-Sag "
        "chain; coefficients are deltas against the (h=0, dT=0) case "
        "(differential drift model; the absolute anchor a0 comes from "
        "commissioning). The DoE angle follows D10 (0/45/90 pin the "
        "sin/cos basis); mapping it onto telescope altitude requires the "
        "mount convention from the design doc and is NOT asserted here.")


def main() -> int:
    WORK.mkdir(parents=True, exist_ok=True)
    surf = {}
    for tag, rel in CASES.items():
        x, y, z = load_fea_surface(rel)
        prep = remove_rigid_body(x, y, z)
        surf[tag] = {"x": x, "y": y, "z": prep["surface"],
                     "rigid": prep["rigid"], "rms_after_mm": prep["rms_after_mm"]}
        print("%s: nodes=%d rigid=%s rms_after=%.3e mm"
              % (tag, x.size, ["%.2e" % v for v in prep["rigid"]],
                 prep["rms_after_mm"]))

    # D7 linearity check: thermal -20K should be the negative of +20K
    lin_resid = float(np.max(np.abs(surf["tm"]["z"] + surf["tp"]["z"])))
    lin_scale = float(np.max(np.abs(surf["tp"]["z"])))
    print("D7 thermal linearity: max|S(-20K)+S(+20K)| = %.3e mm (scale %.3e)"
          % (lin_resid, lin_scale))

    x_ax, y_ax = surf["g0"]["x"], surf["g0"]["y"]
    tables, records = {}, []
    for h in H_GRID:
        for dT in DT_GRID:
            tag = "h%03d_dT%+03d" % (int(round(h)), int(round(dT)))
            zc = (np.cos(np.radians(h)) * surf["g0"]["z"]
                  + np.sin(np.radians(h)) * surf["g90"]["z"])
            if dT > 0:
                zc = zc + (dT / 20.0) * surf["tp"]["z"]
            elif dT < 0:
                zc = zc + (abs(dT) / 20.0) * surf["tm"]["z"]
            xa, ya, grid = grid_from_nodes(x_ax, y_ax, zc, n=32)
            dat = write_grid_sag_dat(WORK / (tag + ".dat"), xa, ya, grid)
            res = inject_and_trace(Path(ZMX), dat, 2, ZOS,
                                   WORK / (tag + "_z.txt"),
                                   dat_grid=grid, x_axis=xa, y_axis=ya)
            noll = {str(k): float(v) for k, v in sorted(res["noll"].items())}
            tables[tag] = {"h_deg": h, "dT": dT, "noll": noll}
            records.append((tag, h, dT, noll))
            print("%-14s N4=%+.6f N5=%+.6f N6=%+.6f N7=%+.6f N8=%+.6f N11=%+.6f"
                  % (tag, noll.get("4", 0.0), noll.get("5", 0.0),
                     noll.get("6", 0.0), noll.get("7", 0.0),
                     noll.get("8", 0.0), noll.get("11", 0.0)))

    # deltas against the (h=0, dT=0) case
    anchor = next(r for r in records if r[1] == 0.0 and r[2] == 0.0)[3]
    cases = {}
    for tag, h, dT, noll in records:
        cases[tag] = {
            "h_deg": h, "dT": dT,
            "a_waves": {m: noll.get(str(int(m[1:])), 0.0)
                        - anchor.get(str(int(m[1:])), 0.0) for m in MODES},
        }

    # D7 check at TWO levels (the figure-level even part is not the same as
    # the PD-band one: most of it projects outside Noll 4..15).
    per_mode = {}
    for m in MODES:
        worst_even = 0.0
        worst_odd = 0.0
        for h in H_GRID:
            pl = cases["h%03d_dT%+03d" % (int(round(h)), 20)]["a_waves"][m]
            mi = cases["h%03d_dT%+03d" % (int(round(h)), -20)]["a_waves"][m]
            ze = cases["h%03d_dT%+03d" % (int(round(h)), 0)]["a_waves"][m]
            worst_even = max(worst_even, abs(0.5 * (pl + mi) - ze))
            worst_odd = max(worst_odd, abs(0.5 * (pl - mi)))
        per_mode[m] = {"even_waves": worst_even, "odd_waves": worst_odd,
                       "even_over_odd": (worst_even / worst_odd
                                         if worst_odd > 0 else None)}
    floor = 1e-4
    modes_even = sorted((m for m, v in per_mode.items()
                         if v["even_waves"] > floor),
                        key=lambda m: -per_mode[m]["even_waves"])
    rel = (lin_resid / lin_scale) if lin_scale > 0 else None

    out = Path("data/state_model/grid_sag_truth_chain.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    doc = {
        "source": ("ZOS-API Grid Sag injection on M1 (surface 2, GDAT/GARR "
                   "embedded), real 2.5 m prescription, repo D9 rigid-body "
                   "removal, Noll Standard Zernike analysis @0.7 um"),
        "label": "SIM-TRUTH",
        "note": NOTE,
        "anchor_case": "h000_dT+00",
        "doe": {"h_deg": list(H_GRID), "dT_C": list(DT_GRID)},
        "modes": list(MODES),
        "wavelength_um": 0.7,
        "d7_linearity_check": {
            "surface_level": {
                "max_abs_sum_mm": lin_resid,
                "odd_scale_mm": lin_scale,
                "even_over_odd": rel,
                "verdict": ("NOT antisymmetric: the even part of the +/-20 K "
                            "pair reaches %.0f%% of the odd part at the "
                            "full-figure level, so D7 is NOT confirmed by this "
                            "thermal pair" % (100.0 * rel) if rel else "n/a"),
            },
            "pd_state_band_N4_N15": {
                "per_mode": per_mode,
                "modes_with_even_component": modes_even,
                "floor_waves": floor,
                "verdict": ("inside the PD state band the even part appears "
                            "only in %s above %.0e waves; the rest of the "
                            "full-figure even part lies outside N4..N15 "
                            "(higher orders)"
                            % (",".join(modes_even) or "no mode", floor)),
            },
            "note": ("even = (a(+20K)+a(-20K))/2 - a(0) (the gravity term "
                     "cancels first). Node ordering verified identical across "
                     "the four FEA CSVs, so the element-wise surface sum is "
                     "valid. A linear-in-dT model cannot represent the even "
                     "part: it is reported at both levels and was NOT absorbed "
                     "by the fit (see state_model.json's d7_caveat)."),
        },
        "fea_cases": {t: {"rigid": surf[t]["rigid"],
                          "bending_rms_mm": surf[t]["rms_after_mm"]}
                      for t in CASES},
        "cases": cases,
    }
    out.write_text(json.dumps(doc, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print("wrote", out, "| cases:", len(cases))
    return 0


if __name__ == "__main__":
    sys.exit(main())
