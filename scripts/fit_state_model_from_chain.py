"""Fit the WP6 state model from the REAL Grid-Sag truth chain.

Consumes ``data/state_model/grid_sag_truth_chain.json`` (produced by
``scripts/run_truth_chain_doe.py``: FEA -> D9 rigid removal -> Grid Sag
GDAT/GARR -> ZOS-API trace -> Noll Standard Zernike on the real 2.5 m
prescription, label SIM-TRUTH), identifies the physical mapping

    a_i(h, T) = A_i + B_i cos h + C_i sin h + D_i dT   (+ drift)

per mode by weighted least squares, runs a holdout check, and regenerates
``data/state_model/state_model.json`` with truthful provenance.

The delivered coefficients are absolute DELTAS against the (h=0, dT=0)
anchor case of the chain (a differential environmental-drift model; the
absolute wavefront anchor a0 comes from commissioning / PD measurement).

Usage:
    .venv/bin/python scripts/fit_state_model_from_chain.py
    .venv/bin/python scripts/fit_state_model_from_chain.py --check
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from products.optics.zernike import NOLL_STATE_TERMS  # noqa: E402
from products.state_model import (fit, predict, save_state_model,  # noqa: E402
                                  validate_holdout)

CHAIN_PATH = ROOT / "data" / "state_model" / "grid_sag_truth_chain.json"
MODEL_PATH = ROOT / "data" / "state_model" / "state_model.json"
#: Conservative single-case PD coefficient precision (waves @632.8 nm).
#: The C++ contract is "< 0.05 waves per coefficient"; a bright-star 5-frame
#: PD stack is far better than that, and the truth chain itself is ~1e-6.
PD_SIGMA_WAVES = 5e-3
#: Holdout split per the instruction: these h are NOT used for the fit.
HOLDOUT_H = (30.0, 60.0)
TRAIN_H = (0.0, 45.0, 90.0)
#: Reference temperature of the FEA sweeps (dT = T - T0).  The chain only
#: carries dT; T0 is a declared modelling assumption, not a measurement.
T0_C = 10.0


def load_chain(path: Path = CHAIN_PATH) -> dict:
    if not path.exists():
        raise FileNotFoundError(
            f"missing {path}; run scripts/run_truth_chain_doe.py on a "
            "licensed Zemax host first")
    chain = json.loads(path.read_text(encoding="utf-8"))
    if chain.get("label") != "SIM-TRUTH":
        raise ValueError("truth chain must carry label SIM-TRUTH")
    for key in ("cases", "modes", "doe"):
        if key not in chain:
            raise ValueError(f"truth chain is missing '{key}'")
    return chain


def records_from_chain(chain: dict, modes=None) -> list:
    """Chain cases -> state-model records (a in waves, delta vs the anchor)."""
    modes = tuple(modes or chain["modes"])
    recs = []
    for tag, case in chain["cases"].items():
        a = {m: float(case["a_waves"][m]) for m in modes}
        recs.append({"tag": tag, "h_deg": float(case["h_deg"]),
                     "dT": float(case["dT"]), "a": a,
                     "sigma": {m: PD_SIGMA_WAVES for m in modes}})
    recs.sort(key=lambda r: (r["h_deg"], r["dT"]))
    return recs


def d7_check(chain: dict) -> dict:
    """Antisymmetry of the thermal FEA pair (D7 verification).

    The gravity term appears identically at +20 K and -20 K, so the clean
    test subtracts the dT=0 case first:

        even = (a(+20) + a(-20))/2 - a(0)      # what D*dT cannot represent
        odd  = (a(+20) - a(-20))/2             # the linear thermal response

    A clean linear-thermoelastic pair has even == 0.  The even component is
    reported for every mode and never silently absorbed by the fit.
    """
    cases = {(c["h_deg"], c["dT"]): c["a_waves"]
             for c in chain["cases"].values()}
    hs = sorted({h for h, _ in cases})
    per_mode = {}
    for m in chain["modes"]:
        worst_even = 0.0
        worst_odd = 0.0
        for h in hs:
            if ((h, 20.0) not in cases or (h, -20.0) not in cases
                    or (h, 0.0) not in cases):
                continue
            pl = cases[(h, 20.0)][m]
            mi = cases[(h, -20.0)][m]
            ze = cases[(h, 0.0)][m]
            worst_even = max(worst_even, abs(0.5 * (pl + mi) - ze))
            worst_odd = max(worst_odd, abs(0.5 * (pl - mi)))
        per_mode[m] = {"even_component_waves": worst_even,
                       "odd_component_waves": worst_odd,
                       "even_over_odd": (worst_even / worst_odd
                                         if worst_odd > 0 else 0.0)}
    #: materially above the chain's numerical noise floor (~1e-8 waves)
    floor = 1e-4
    bad = sorted((m for m, v in per_mode.items()
                  if v["even_component_waves"] > floor),
                 key=lambda m: -per_mode[m]["even_component_waves"])
    return {"per_mode": per_mode, "modes_with_even_component": bad,
            "floor_waves": floor,
            "note": ("even = (a(+20K)+a(-20K))/2 - a(0); the gravity term is "
                     "cancelled first. A linear-in-dT model cannot represent "
                     "it: the FEA thermal pair is not perfectly "
                     "antisymmetric. Listed modes exceed 1e-4 waves and are "
                     "reported as a D7 caveat rather than hidden by the fit.")}


def fit_from_chain(chain: dict, modes=None) -> dict:
    """Identify the mapping on the train split, validate on the holdout,
    then refit on everything for delivery.  Returns a self-describing dict."""
    modes = tuple(modes or chain["modes"])
    recs = records_from_chain(chain, modes)
    train = [r for r in recs if r["h_deg"] in TRAIN_H]
    holdout = [r for r in recs if r["h_deg"] in HOLDOUT_H]
    if len(train) < 4 or not holdout:
        raise ValueError("chain does not cover the train/holdout split "
                         f"(train h={TRAIN_H}, holdout h={HOLDOUT_H})")
    fit_train = fit(train, modes=modes)
    val = validate_holdout(fit_train, holdout, modes=modes)
    fit_all = fit(recs, modes=modes)
    # in-sample residual of the delivered model (includes the even component)
    resid = {}
    for m in modes:
        worst = 0.0
        for r in recs:
            pred = predict(fit_all, r["h_deg"], r["dT"])[m]
            worst = max(worst, abs(pred - r["a"][m]))
        resid[m] = worst
    return {"features": fit_all["features"], "modes": list(modes),
            "theta": fit_all["theta"], "cov": fit_all["cov"],
            "condition": fit_all["condition"],
            "ht_correlation": fit_all["ht_correlation"],
            "well_conditioned": fit_all["well_conditioned"],
            "n_records": fit_all["n_records"],
            "train": {"h_deg": list(TRAIN_H), "n": len(train)},
            "holdout": {"h_deg": list(HOLDOUT_H), "n": len(holdout),
                        "ok": val["ok"], "max_abs_err": val["max_abs_err"],
                        "rows": val["rows"]},
            "max_insample_residual": resid,
            "d7": d7_check(chain)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chain", default=str(CHAIN_PATH))
    ap.add_argument("--out", default=str(MODEL_PATH))
    ap.add_argument("--check", action="store_true",
                    help="only report; do not rewrite state_model.json")
    args = ap.parse_args()

    chain = load_chain(Path(args.chain))
    result = fit_from_chain(chain)
    d7 = result["d7"]
    print("modes: %d | records: %d | features: %s"
          % (len(result["modes"]), result["n_records"],
             ",".join(result["features"])))
    print("condition=%.2f ht_corr=%.4f well_conditioned=%s"
          % (result["condition"], result["ht_correlation"],
             result["well_conditioned"]))
    print("holdout (h=%s): ok=%s max_abs_err=%.3e waves"
          % (result["holdout"]["h_deg"], result["holdout"]["ok"],
             result["holdout"]["max_abs_err"]))
    print("in-sample max residual per mode (waves):")
    for m, v in result["max_insample_residual"].items():
        flag = ""
        if v > 1e-4:
            flag = "   <-- above the chain noise floor (D7 even component)"
        print("  %-4s %.3e%s" % (m, v, flag))
    if d7["modes_with_even_component"]:
        print("D7 caveat: thermal pair not antisymmetric for %s"
              % ",".join(d7["modes_with_even_component"]))
    if args.check:
        return 0

    out = save_state_model(
        result, Path(args.out), label="SIM-TRUTH",
        valid_range={"h_deg": [min(chain["doe"]["h_deg"]),
                               max(chain["doe"]["h_deg"])],
                     "T_C": [min(chain["doe"]["dT_C"]) + T0_C,
                             max(chain["doe"]["dT_C"]) + T0_C]},
        extra={
            "truth_chain": ("FEA CSV -> D9 rigid-body removal -> Grid Sag "
                            "GDAT/GARR embed on M1 -> ZOS-API trace on the "
                            "real 2.5 m prescription -> Noll Standard "
                            "Zernike (label SIM-TRUTH)"),
            "chain_file": str(Path(args.chain).relative_to(ROOT)
                              if Path(args.chain).is_absolute() else
                              args.chain),
            "chain_label": chain["label"],
            "chain_source": chain["source"],
            "chain_anchor_case": chain.get("anchor_case"),
            "reference_temperature_C": T0_C,
            "reference_temperature_note": (
                "dT = T - T0 with T0 a declared modelling assumption of the "
                "FEA sweeps; the coefficients are waves per K of dT and the "
                "intercept is anchored at dT = 0 (T = T0). Not a measurement."),
            "coefficient_semantics": (
                "deltas against the chain's (h=0, dT=0) anchor: a differential "
                "environmental-drift model; the absolute wavefront anchor a0 "
                "comes from commissioning (a = a0 + drift)"),
            "doe": chain["doe"],
            "holdout_validation": {
                "train_h_deg": result["train"]["h_deg"],
                "holdout_h_deg": result["holdout"]["h_deg"],
                "ok": result["holdout"]["ok"],
                "max_abs_err_waves": result["holdout"]["max_abs_err"],
                "gate": "max(3*sigma_PD, 5%|a|)",
                "sigma_PD_waves": PD_SIGMA_WAVES,
            },
            "max_insample_residual_waves": result["max_insample_residual"],
            "d7_linearity": chain.get("d7_linearity_check"),
            "d7_caveat": {
                "modes_with_even_component": d7["modes_with_even_component"],
                "note": d7["note"],
            },
            "regenerate_with": "scripts/fit_state_model_from_chain.py",
        })
    print("wrote", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
