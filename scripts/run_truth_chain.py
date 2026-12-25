"""Superseded by scripts/run_truth_chain_doe.py -- kept for provenance.

This 4-case runner (gravity 0/90 deg, thermal +/-20 K) is the probe that
first proved the Grid Sag chain works end-to-end on the licensed Zemax
(commit 4adbd30). The GENERATOR OF RECORD for
data/state_model/grid_sag_truth_chain.json is now
scripts/run_truth_chain_doe.py: 15 (h, dT) DoE cases, delta semantics,
and the two-level D7 linearity check. Do not use this file to
regenerate the delivered chain.
"""
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
work = Path(r"C:\temp\grid_sag_real")
ZMX = r"C:\Users\17424\Documents\Zemax\Autosave\Recovered\2.5m主系统.zmx"
ZOS = r"D:\Program Files\Ansys Zemax OpticStudio 2023 R1.00"
cases = {
    "M1_gravity_0deg": r"data\fea_cases\M1_gravity_0deg.csv",
    "M1_gravity_90deg": r"data\fea_cases\M1_gravity_90deg.csv",
    "M1_thermal_plus20K": r"data\fea_cases\M1_thermal_plus20K.csv",
    "M1_thermal_minus20K": r"data\fea_cases\M1_thermal_minus20K.csv",
}
BASE = None
results = {}
sys.path.insert(0, r"scripts")
from zemax_grid_sag import (load_fea_surface, grid_from_nodes,  # noqa: E402
                            inject_and_trace, remove_rigid_body,
                            write_grid_sag_dat)
import numpy as np  # noqa: E402

for tag, rel in cases.items():
    x, y, z = load_fea_surface(rel)
    prep = remove_rigid_body(x, y, z)
    xa, ya, grid = grid_from_nodes(x, y, prep["surface"], n=32)
    dat = write_grid_sag_dat(work / (tag + "_gridsag.dat"), xa, ya, grid)
    res = inject_and_trace(Path(ZMX), dat, 2, ZOS,
                           work / (tag + "_zernike.txt"),
                           dat_grid=grid, x_axis=xa, y_axis=ya)
    if BASE is None:
        base_tag = tag
    results[tag] = res["noll"]
    print(tag, "done: N4=%.6f N11=%.6f" % (res["noll"].get(4, 0),
                                           res["noll"].get(11, 0)))

# a_sim = 注入工况 − 无变形基准（同一管线自差分，消除系统固有像差）
base = results[list(cases)[0]]
print("\n=== a_sim (delta vs %s, waves @0.7um, Noll) ===" % base_tag)
sim = {}
for tag in cases:
    deltas = {}
    for j in range(2, 38):
        d = results[tag].get(j, 0.0) - base.get(j, 0.0)
        if abs(d) > 1e-9:
            deltas[j] = round(d, 8)
    sim[tag] = deltas
    print(tag, deltas)

import json  # noqa: E402
out = Path(r"C:\temp\grid_sag_real\a_sim_truth_chain.json")
out.write_text(json.dumps({
    "source": "ZOS-API Grid Sag injection on M1 (surface 2), real 2.5m "
              "prescription, repo D9 rigid-body removal, Noll Standard "
              "Zernike analysis @0.7um",
    "label": "SIM-TRUTH",
    "note": "deltas = case - M1_gravity_0deg baseline (self-differenced to "
            "remove the nominal system aberrations); full-grid Noll indices",
    "cases": sim,
}, ensure_ascii=False, indent=2), encoding="utf-8")
print("wrote", out)
