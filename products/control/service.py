"""Framework service for the FastAPI mini-app.

This is the Python-side adapter of the C++ `framework/` contracts:

  ParameterSpace -> ForwardModel (3x5 linear) -> SensitivityBuilder
  -> ControlSolver

It deliberately uses the *same* 3x5 matrix and units as the C++ demo so the
frontend sees the reference behavior.  For production, replace the calls with
the pybind11/C++ framework; the JSON contract below stays the same.
"""
from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np

from products.datapaths import data_path, repo_root
from products.instrument import DEFAULT_WAVELENGTH_NM
from products.lsq import bounded_least_squares
from products.optics.zernike import NOLL_STATE_TERMS

ROOT = repo_root()
# Real ZOS-API output, written by scripts/zos_sensitivity.py. Never faked:
# when the file is absent we fall back to the documented proxy and say so.
# WP7: resolved through products.datapaths so an installed wheel finds the
# packaged Zemax JSON and TEL_DATA_DIR can point at an external data tree.
REAL_S_PATH = data_path("zemax", "sensitivity_zemax.json")
# 口径 v2: stacked [S_Z; P] measurement (scripts/zos_s_full.py), which adds
# the 2x5 pointing matrix so the 5-DOF M2 control problem becomes unique.
FULL_S_PATH = data_path("zemax", "sensitivity_zemax_full.json")
POINTING_TARGETS = ["theta_x", "theta_y"]

CONTROL_NAMES = ["m2_focus", "m2_decenter_x", "m2_decenter_y", "m2_tilt_x", "m2_tilt_y"]
CONTROL_UNITS = ["mm", "mm", "mm", "mrad", "mrad"]
TARGET_NAMES = ["Z4", "Z8", "Z9"]
CONTROL_META = [
    {"name": "m2_focus", "physical": "M2 轴向调焦/镜间距", "unit": "mm",
     "primary_target": "Z4", "note": "主要改变离焦；Zemax 里对应 M2 focus/厚度"},
    {"name": "m2_decenter_x", "physical": "M2 沿 x 平移", "unit": "mm",
     "primary_target": "Z8", "note": "主要产生 x 彗差；实际还会带指向/像移"},
    {"name": "m2_decenter_y", "physical": "M2 沿 y 平移", "unit": "mm",
     "primary_target": "Z9", "note": "主要产生 y 彗差"},
    {"name": "m2_tilt_x", "physical": "M2 绕 x 倾斜", "unit": "mrad",
     "primary_target": "交叉项", "note": "代理矩阵里与 Z4 交叉耦合；真实 Zemax 需重新算"},
    {"name": "m2_tilt_y", "physical": "M2 绕 y 倾斜", "unit": "mrad",
     "primary_target": "交叉项", "note": "代理矩阵里与 Z4 交叉耦合；真实 Zemax 需重新算"},
]
TARGET_META = [
    {"name": "Z4", "physical": "离焦", "unit": "waves"},
    {"name": "Z8", "physical": "x 彗差（项目约定）", "unit": "waves"},
    {"name": "Z9", "physical": "y 彗差（项目约定）", "unit": "waves"},
]
A = np.array([
    [4.040, 0.083, -0.083, 0.976, -0.976],
    [0.000, -4.633, 0.000, 0.000, 0.000],
    [0.000, 0.000, -4.633, 0.000, 0.000],
], dtype=float)
DEFAULT_U = np.array([0.05, 0.02, -0.01, 0.01, -0.02], dtype=float)
LOWER = np.full(5, -0.5)
UPPER = np.full(5, 0.5)


def metadata() -> dict:
    """Return parameter/control metadata and default target."""
    real = load_real_sensitivity()
    if real is not None:
        target = (real["S"] @ DEFAULT_U).tolist()
        frame_src = "zemax-zos-api"
    else:
        target = (A @ DEFAULT_U).tolist()
        frame_src = "synthetic-proxy"
    return {
        "target_names": TARGET_NAMES,
        "target_meta": TARGET_META,
        "control_names": CONTROL_NAMES,
        "control_units": CONTROL_UNITS,
        "control_meta": CONTROL_META,
        "target": target,
        "default_truth": DEFAULT_U.tolist(),
        "lower": LOWER.tolist(),
        "upper": UPPER.tolist(),
        "frame": "3x5",
        "source": frame_src,
        "note": ("M2 5-DOF linear map; source=zemax-zos-api means a real "
                 "OpticStudio solve on the design ZMX (EXTERNAL-CHECK), "
                 "source=synthetic-proxy means the placeholder matrix"
                 if real is not None else
                 "M2 5-DOF 的线性代理；数值是 synthetic 占位，不是 Zemax 实测"),
    }


@lru_cache(maxsize=4)
def load_real_sensitivity(path: Optional[str] = None) -> Optional[dict]:
    """Load the real ZOS-API 3x5 matrix; None when the file is absent."""
    p = Path(path) if path else REAL_S_PATH
    if not p.exists():
        return None
    doc = json.loads(p.read_text(encoding="utf-8"))
    S = np.asarray(doc["matrix"], dtype=float)
    if S.shape != (3, len(CONTROL_NAMES)):
        raise ValueError(f"real sensitivity matrix must be 3x{len(CONTROL_NAMES)}, "
                         f"got {S.shape}")
    if not np.all(np.isfinite(S)):
        raise ValueError("real sensitivity matrix contains non-finite values")
    return {"S": S, "doc": doc, "path": str(p)}


def _matrix(source: str = "auto") -> tuple[np.ndarray, dict]:
    """Resolve the S matrix and its provenance."""
    if source not in ("auto", "proxy", "zemax"):
        raise ValueError("source must be auto|proxy|zemax")
    if source in ("auto", "zemax"):
        real = load_real_sensitivity()
        if real is not None:
            return real["S"], {"source": "zemax-zos-api",
                               "label": real["doc"].get("label", "EXTERNAL-CHECK"),
                               "zmx": real["doc"].get("zmx", ""),
                               "delta": real["doc"].get("delta")}
        if source == "zemax":
            raise FileNotFoundError(f"missing {REAL_S_PATH}")
    return A, {"source": "synthetic-proxy", "label": "UNVERIFIED",
               "zmx": "", "delta": None}




def _wavelength_scale(s_wavelength_um: float,
                      target_wavelength_nm: Optional[float]) -> tuple[float, Optional[str]]:
    """Scale factor taking S (waves @ s_wavelength_um) to waves @ target.

    Orthonormal Zernike coefficients in waves scale as 1/lambda for the same
    physical surface: S@target = S@lambda_s * lambda_s / lambda_target.
    Returns (factor, note); factor=1.0 and a warning note when no target is
    given (legacy behaviour preserved, P1-2).
    """
    if target_wavelength_nm is None:
        return 1.0, (
            "wavelength mismatch warning: S is in waves @ %.1f nm while the "
            "control target is normally waves @ %.1f nm; pass "
            "target_wavelength_nm=%.1f to scale (factor %.4f). Unscaled by "
            "default (legacy behaviour)." % (
                s_wavelength_um * 1e3, DEFAULT_WAVELENGTH_NM,
                DEFAULT_WAVELENGTH_NM, s_wavelength_um * 1e3 / DEFAULT_WAVELENGTH_NM))
    factor = s_wavelength_um * 1e3 / float(target_wavelength_nm)
    note = ("S scaled by %.6f from waves @ %.1f nm to waves @ %.1f nm" % (
        factor, s_wavelength_um * 1e3, float(target_wavelength_nm)))
    return factor, note

def sensitivity(step: float = 1e-3, source: str = "auto",
                target_wavelength_nm: Optional[float] = None) -> dict:
    """Central-difference S at u=0 (proxy) or the measured Zemax file.

    With source="auto" the real ZOS-API matrix is used when present; the
    response always carries `source`/`label` so the UI can tell them apart.
    """
    if not (0.0 < step < 0.1):
        raise ValueError("step must be in (0, 0.1)")
    S, prov = _matrix(source)
    s_um = None
    if prov.get("source") == "zemax-zos-api":
        full = load_real_sensitivity()
        s_um = (full["doc"].get("wavelength_um") if full else None) or 0.7
    factor, wnote = _wavelength_scale(s_um or 0.7, target_wavelength_nm)
    S = S * factor
    if prov["source"] == "synthetic-proxy":
        base = np.zeros(5)
        cols = []
        for j in range(5):
            plus = base.copy()
            minus = base.copy()
            plus[j] += step
            minus[j] -= step
            cols.append((A @ plus - A @ minus) / (2.0 * step))
        S = np.stack(cols, axis=1)
    sv = np.linalg.svd(S, compute_uv=False)
    rank = int(np.sum(sv > 1e-12 * max(sv[0], 1.0)))
    cond = float(sv[0] / sv[-1]) if sv[-1] > 0 else math.inf
    return {
        "target_names": TARGET_NAMES,
        "control_names": CONTROL_NAMES,
        "control_units": CONTROL_UNITS,
        "control_meta": CONTROL_META,
        "values": np.round(S, 12).tolist(),
        "step": step,
        "rank": rank,
        "condition": cond,
        "singular_values": sv.tolist(),
        "nullspace": 5 - rank,
        "unit": "waves / (mm or mrad)",
        "wavelength_note": wnote,
        "source": prov["source"],
        "label": prov["label"],
        "zmx": prov["zmx"],
        "note": ("real OpticStudio solve" if prov["source"] == "zemax-zos-api"
                 else "synthetic proxy matrix, not a Zemax measurement"),
    }


def control(target: Sequence[float], lam: float = 1e-8,
            use_bounds: bool = True, lower: Optional[Sequence[float]] = None,
            upper: Optional[Sequence[float]] = None,
            source: str = "auto",
            target_wavelength_nm: Optional[float] = None) -> dict:
    """Weighted least squares + Tikhonov, on the real or proxy S.

    With ``use_bounds=True`` the box constraints ``lower <= u <= upper`` are
    enforced *inside* the solve via :func:`products.lsq.bounded_least_squares`
    (scipy lsq_linear) -- no longer by clipping an unconstrained lstsq result,
    which was not the bounded optimum.  ``use_bounds=False`` keeps the plain
    (unbounded) lstsq + Tikhonov semantics.  ``active_constraints`` counts the
    components of ``u`` sitting on a bound in the returned solution.
    """
    z = np.asarray(target, dtype=float).reshape(-1)
    if z.size != 3:
        raise ValueError("target must have 3 values (Z4/Z8/Z9)")
    if lam < 0:
        raise ValueError("lambda must be >= 0")
    S, prov = _matrix(source)
    s_um = None
    if prov.get("source") == "zemax-zos-api":
        full = load_real_sensitivity()
        s_um = (full["doc"].get("wavelength_um") if full else None) or 0.7
    factor, wnote = _wavelength_scale(s_um or 0.7, target_wavelength_nm)
    S = S * factor
    lo = np.asarray(lower if lower is not None else LOWER, dtype=float)
    hi = np.asarray(upper if upper is not None else UPPER, dtype=float)
    if lo.size != 5 or hi.size != 5:
        raise ValueError("bounds must have 5 values")

    if use_bounds:
        # 真正的有界最小二乘（scipy lsq_linear，见 products.lsq），
        # 不再是 lstsq 后 clip；拟合约定 S u ≈ z（residual = S u - z）。
        u, bls_info = bounded_least_squares(S, z, lo, hi, lam=lam)
        active = int(bls_info["n_active"])
    else:
        # 无界 Tikhonov 最小二乘：保持原 lstsq 语义（本就不是有界问题）。
        if lam > 0:
            Aaug = np.vstack([S, math.sqrt(lam) * np.eye(5)])
            baug = np.concatenate([z, np.zeros(5)])
        else:
            Aaug, baug = S, z
        u, *_ = np.linalg.lstsq(Aaug, baug, rcond=None)
        active = 0

    pred = S @ u
    residual = pred - z
    sv = np.linalg.svd(S, compute_uv=False)
    rank = int(np.sum(sv > 1e-12 * max(sv[0], 1.0)))
    cond = float(sv[0] / sv[-1]) if sv[-1] > 0 else math.inf
    cost = float(np.sum(residual ** 2) + lam * np.sum(u ** 2))
    return {
        "u": u.tolist(),
        "target": z.tolist(),
        "predicted": pred.tolist(),
        "residual": residual.tolist(),
        "cost": cost,
        "lambda": lam,
        "rank": rank,
        "condition": cond,
        "nullspace": 5 - rank,
        "active_constraints": active,
        "control_names": CONTROL_NAMES,
        "control_units": CONTROL_UNITS,
        "control_meta": CONTROL_META,
        "wavelength_note": wnote,
        "source": prov["source"],
        "label": prov["label"],
        "note": ("3x5 rank-3: target is reproducible, u is minimum-norm and "
                 "not unique" if prov["source"] == "synthetic-proxy" else
                 "real ZOS-API S: u is minimum-norm; check nullspace for "
                 "unobservable actuator combinations"),
    }


# ===========================================================================
# 口径 v2: stacked [S_Z; P] 5x5 control model (unique u)
# ===========================================================================

STACKED_TARGETS = TARGET_NAMES + POINTING_TARGETS      # [Z4, Z8, Z9, th_x, th_y]


@lru_cache(maxsize=4)
def load_full_sensitivity(path: Optional[str] = None) -> Optional[dict]:
    """Load the measured [S_Z; P] stack; None when the file is absent.

    The file is produced by ``scripts/zos_s_full.py`` (OpticStudio 2023 R1,
    real prescription): S_Z 3x5 (Z4/Z8/Z9 waves per unit), S_astig 2x5
    (Z5/Z6 evidence rows), P 2x5 (pointing arcsec per unit).
    """
    p = Path(path) if path else FULL_S_PATH
    if not p.exists():
        return None
    doc = json.loads(p.read_text(encoding="utf-8"))
    sz = np.asarray(doc["S_Z"]["matrix"], dtype=float)
    ast = np.asarray(doc["S_astig"]["matrix"], dtype=float)
    pt = np.asarray(doc["P"]["matrix"], dtype=float)
    if sz.shape != (3, 5) or ast.shape != (2, 5) or pt.shape != (2, 5):
        raise ValueError("full sensitivity JSON has unexpected shapes")
    if not (np.all(np.isfinite(sz)) and np.all(np.isfinite(pt))
            and np.all(np.isfinite(ast))):
        raise ValueError("full sensitivity JSON contains non-finite values")
    A = np.vstack([sz, pt])
    return {"S_Z": sz, "S_astig": ast, "P": pt, "A": A, "doc": doc,
            "path": str(p)}


def sensitivity5() -> dict:
    """Diagnostics of the stacked [S_Z; P] 5x5 model (rank/condition/uniqueness)."""
    full = load_full_sensitivity()
    if full is None:
        raise FileNotFoundError(
            f"missing {FULL_S_PATH}; run scripts/zos_s_full.py first")
    A = full["A"]
    sv = np.linalg.svd(A, compute_uv=False)
    rank = int(np.sum(sv > 1e-10 * max(float(sv[0]), 1e-12)))
    cond = float(sv[0] / sv[-1]) if sv[-1] > 0 else math.inf
    return {
        "targets": STACKED_TARGETS,
        "control_names": CONTROL_NAMES,
        "control_units": CONTROL_UNITS,
        "matrix": A.tolist(),
        "rank": rank,
        "condition": cond,
        "singular_values": sv.tolist(),
        "nullspace": A.shape[1] - rank,
        "unique_solution": rank == A.shape[1],
        "source": "zemax-zos-api",
        "label": "EXTERNAL-CHECK",
        "zmx": full["doc"].get("zmx", ""),
        "note": ("[S_Z; P] 5x5 from the real prescription; rank 5 removes the "
                 "minimum-norm ambiguity of the 3x5 S_Z (口径 v2 point 6)"),
    }


def control5(target5: Sequence[float], use_bounds: bool = True,
             lower: Optional[Sequence[float]] = None,
             upper: Optional[Sequence[float]] = None) -> dict:
    """Solve the stacked model [Z4, Z8, Z9, theta_x, theta_y] = A u.

    With the pointing rows the system is square and full rank, so the solution
    is unique (verified by the caller through ``rank``/``condition``); bounds
    are enforced with the same bounded least squares as :func:`control`.
    """
    full = load_full_sensitivity()
    if full is None:
        raise FileNotFoundError(
            f"missing {FULL_S_PATH}; run scripts/zos_s_full.py first")
    z = np.asarray(target5, dtype=float).reshape(-1)
    if z.size != 5:
        raise ValueError("target5 must have 5 values (Z4/Z8/Z9/theta_x/theta_y)")
    A = full["A"]
    lo = np.asarray(lower if lower is not None else LOWER, dtype=float)
    hi = np.asarray(upper if upper is not None else UPPER, dtype=float)
    if lo.size != 5 or hi.size != 5:
        raise ValueError("bounds must have 5 values")
    if use_bounds:
        u, bls_info = bounded_least_squares(A, z, lo, hi)
        active = int(bls_info["n_active"])
    else:
        u = np.linalg.solve(A, z)
        active = 0
    pred = A @ u
    residual = pred - z
    sv = np.linalg.svd(A, compute_uv=False)
    rank = int(np.sum(sv > 1e-10 * max(float(sv[0]), 1e-12)))
    cond = float(sv[0] / sv[-1]) if sv[-1] > 0 else math.inf
    return {
        "u": u.tolist(),
        "target": z.tolist(),
        "predicted": pred.tolist(),
        "residual": residual.tolist(),
        "wavefront_residual_waves": float(np.linalg.norm(residual[:3])),
        "pointing_residual_arcsec": float(np.linalg.norm(residual[3:])),
        "rank": rank,
        "condition": cond,
        "unique_solution": rank == A.shape[1],
        "active_constraints": active,
        "targets": STACKED_TARGETS,
        "control_names": CONTROL_NAMES,
        "control_units": CONTROL_UNITS,
        "source": "zemax-zos-api",
        "label": "EXTERNAL-CHECK",
        "note": "unique u from the stacked [S_Z; P] model (口径 v2 point 6)",
    }


# ---------------------------------------------------------------------------
# WP2: 12-term (Noll 4..15) influence function S_15 (12x5) + pointing P (2x5).
# Produced by scripts/zos_s_full15.py (same probe protocol as
# zos_s_full.py: fresh reload, central difference, delta=0.01, waves @ 0.7 um;
# the 632.8 nm scale factor is applied by the caller, see _wavelength_scale).
# The 3x5/5x5 functions above are untouched (backward compat); selection of
# the 3 control rows out of the 12 measured modes is WP3's
# select_control_modes, not this file's concern here.
# ---------------------------------------------------------------------------
FULL15_S_PATH = data_path("zemax", "sensitivity_zemax_full15.json")
NOLL15_TARGETS = tuple(NOLL_STATE_TERMS)


@lru_cache(maxsize=4)
def load_sensitivity15(path: Optional[str] = None) -> Optional[dict]:
    """Load the measured 12-term S_15 stack; None when the file is absent.

    Shapes follow scripts/zos_s_full15.py: S_Z15 12x5 (Noll 4..15 rows x
    5 control columns, waves per unit @ 0.7 um), P 2x5 (pointing arcsec per
    unit).  Returns None when the file has not been measured yet so callers
    can fall back to the 3x5/5x5 path explicitly.
    """
    p = Path(path) if path else FULL15_S_PATH
    if not p.exists():
        return None
    doc = json.loads(p.read_text(encoding="utf-8"))
    s15 = np.asarray(doc["S_Z15"]["matrix"], dtype=float)
    pt = np.asarray(doc["P"]["matrix"], dtype=float)
    if s15.shape != (12, 5) or pt.shape != (2, 5):
        raise ValueError("full15 sensitivity JSON has unexpected shapes "
                         "(S_Z15 must be 12x5, P 2x5)")
    if not (np.all(np.isfinite(s15)) and np.all(np.isfinite(pt))):
        raise ValueError("full15 sensitivity JSON contains non-finite values")
    return {"S_Z15": s15, "P": pt, "doc": doc, "path": str(p)}


def sensitivity15(path: Optional[str] = None) -> dict:
    """Diagnostics of the 12-term model: row norms / per-column modes / rank.

    - ``row_norm``: ||S_15[i, :]|| per Noll mode — the M2 control authority
      that WP3's selection threshold (5% of the max) is applied to;
    - ``column_modes``: per control DOF, the modes whose magnitude exceeds
      5% of the global max (which modes each DOF can actually drive);
    - ``rank``/``condition`` of the 12x5 S_15 (rank <= 5 by construction;
      the control stack additionally needs the P rows, see sensitivity5).
    """
    full = load_sensitivity15(path)
    if full is None:
        raise FileNotFoundError(
            f"missing {FULL15_S_PATH}; run scripts/zos_s_full15.py first")
    s15 = full["S_Z15"]
    gmax = float(np.max(np.abs(s15)))
    row_norm = {t: float(np.linalg.norm(s15[i]))
                for i, t in enumerate(NOLL15_TARGETS)}
    column_modes = {}
    for j, name in enumerate(CONTROL_NAMES):
        column_modes[name] = [t for i, t in enumerate(NOLL15_TARGETS)
                              if abs(s15[i, j]) > 0.05 * gmax]
    sv = np.linalg.svd(s15, compute_uv=False)
    rank = int(np.sum(sv > 1e-10 * max(float(sv[0]), 1e-12)))
    cond = float(sv[0] / sv[-1]) if sv[-1] > 0 else math.inf
    return {
        "targets": list(NOLL15_TARGETS),
        "control_names": CONTROL_NAMES,
        "control_units": CONTROL_UNITS,
        "matrix": s15.tolist(),
        "row_norm": row_norm,
        "row_norm_max_mode": max(row_norm, key=row_norm.get),
        "column_modes": column_modes,
        "rank": rank,
        "condition": cond,
        "singular_values": sv.tolist(),
        "wavelength_um": float(full["doc"].get("wavelength_um", 0.7)),
        "source": full["doc"].get("source", ""),
        "label": full["doc"].get("label", "EXTERNAL-CHECK"),
        "zmx": full["doc"].get("zmx", ""),
        "note": ("12-term S_15 from Noll 4..15 probes (true Noll numbering, "
                 "see NOLL_TERM_MAP); control rows are selected from these "
                 "row norms by select_control_modes (WP3, decision D3/D4)"),
    }



# ---------------------------------------------------------------------------
# WP3 (决策 D3/D4): data-driven control-row selection out of the 12 measured
# Noll modes + control15.  Selection criterion = ROW NORM ||S_15[i,:]||
# (M2's control authority over that mode), never the measured amplitude:
# a large-amplitude mode with a zero row has no M2 authority and would make
# the stacked matrix singular (D4-①).  Ties are broken by the project's
# historical slot order so the current data reproduces A=[S_Z; P]
# bit-for-bit (N7/N8 tie -> [N4, N8, N7]).
# ---------------------------------------------------------------------------
#: slot order per types.hpp kZernikeNoll (slot i holds Noll kZernikeNoll[i]);
#: used only as the deterministic tie-break, never for physics.
_NOLL_TO_SLOT = {2: 0, 3: 1, 4: 2, 5: 3, 6: 4, 9: 5, 8: 6, 7: 7}
DEFAULT_COND_LIMIT = 1.0e4


def _slot_order(label: str) -> int:
    noll = int(label[1:])
    return _NOLL_TO_SLOT.get(noll, 100 + noll)


def _tie_cluster_norms(norms: dict) -> list:
    """Norm values grouped into tie clusters (1e-9 relative)."""
    vals = sorted(norms.values(), reverse=True)
    clusters = []
    for v in vals:
        if clusters and abs(v - clusters[-1][-1]) <= 1e-9 * max(1.0, abs(v)):
            clusters[-1].append(v)
        else:
            clusters.append([v])
    return clusters


def build_s15_from_full(path: Optional[str] = None) -> tuple:
    """Assemble the 12x5 S_15 view from the measured full.json (WP2 self-check).

    Rows follow NOLL15_TARGETS order; S_Z rows (Z4, Z8, Z9 engineering order)
    land on (N4, N8, N7), S_astig rows (Z5, Z6) on (N5, N6), the modes without
    a measurement channel stay zero rows.  Returns (S15, P, doc).
    """
    full = load_full_sensitivity(path)
    if full is None:
        raise FileNotFoundError(
            f"missing {FULL_S_PATH}; run scripts/zos_s_full.py first")
    s15 = np.zeros((12, 5))
    for lab, row in zip(("N4", "N8", "N7"), full["S_Z"]):
        s15[NOLL15_TARGETS.index(lab)] = row
    for lab, row in zip(("N5", "N6"), full["S_astig"]):
        s15[NOLL15_TARGETS.index(lab)] = row
    return s15, full["P"], full["doc"]


def select_control_modes(S15: Optional[Sequence[Sequence[float]]] = None,
                         pointing: Optional[Sequence[Sequence[float]]] = None,
                         threshold: float = 0.05, max_modes: int = 3,
                         cond_limit: float = DEFAULT_COND_LIMIT,
                         previous_selection: Optional[Sequence[str]] = None,
                         path15: Optional[str] = None) -> dict:
    """Pick the strongest-authority wavefront rows and stack them with P.

    Returns the selected labels (norm-descending, slot-order tie-break), the
    5x5 stacked matrix [S_rows; P], rank/cond, the norm ranking and a
    ``near_tie`` flag (a next candidate within 5% of the cutoff — D4-③'s
    hysteresis monitor; with ``previous_selection`` the previous pick wins
    such a tie to avoid flapping between S_15 calibration updates).

    rank != 5 or cond > cond_limit triggers the D4 fallback: the lowest-norm
    selected mode is replaced by the next candidate until the check passes or
    the candidate pool is exhausted (then ok=False with the attempt log).
    """
    if S15 is None or pointing is None:
        if path15 is not None:
            # path15 points at a full15 file -> the 12x5 loader, NOT the 3x5 one.
            f15 = load_sensitivity15(path15)
            s15, pt, _doc = f15["S_Z15"], f15["P"], f15["doc"]
        else:
            # 默认源：外部核对 S_15（zos_s_full15.py，EXTERNAL-CHECK，12 行
            # 全模态）优先；文件缺失时回退到 3x5+S_astig 装配视图
            # （N4/N8/N7 行与 S_15 逐位一致）。
            f15 = load_sensitivity15()
            if f15 is not None:
                s15, pt, _doc = f15["S_Z15"], f15["P"], f15["doc"]
            else:
                s15, pt, _doc = build_s15_from_full()
    else:
        s15 = np.asarray(S15, dtype=float)
        pt = np.asarray(pointing, dtype=float)
        _doc = {}
    if s15.shape != (12, 5):
        raise ValueError("S15 must be 12x5")
    if pt.shape != (2, 5):
        raise ValueError("pointing must be 2x5")
    if not (0.0 < float(threshold) <= 1.0):
        raise ValueError("threshold must be in (0, 1]")
    if int(max_modes) < 1 or 12 - int(max_modes) < 2:
        raise ValueError("max_modes must leave the 2 pointing rows a square "
                         "stack: 1 <= max_modes <= 10")

    norms = {t: float(np.linalg.norm(s15[i]))
             for i, t in enumerate(NOLL15_TARGETS)}
    gmax = max(norms.values())
    if gmax <= 0.0:
        raise ValueError("S15 has no controllable mode (all rows zero)")
    threshold_abs = float(threshold) * gmax

    def order_key(label):
        return (-norms[label], _slot_order(label))

    candidates = [t for t in NOLL15_TARGETS if norms[t] >= threshold_abs]
    if not candidates:
        raise ValueError("no mode reaches the selection threshold "
                         f"({threshold_abs:.6g}); nothing controllable")
    candidates.sort(key=order_key)
    # D4 fallback pool: ANY measured mode with a nonzero row may be pulled in
    # when the default selection fails rank/cond (rank rescue matters more
    # than threshold cosmetics); ordered strongest-first.
    rescue_pool = [t for t in NOLL15_TARGETS
                   if norms[t] > 0.0 and t not in candidates]
    rescue_pool.sort(key=order_key)

    # D4-③ hysteresis: a near-tie (within 5%) straddling the max_modes cap
    # keeps the previously selected mode, so an S_15 calibration update cannot
    # flap the control-row set between two equally good choices.
    near_tie = False
    k = int(max_modes)
    if len(candidates) > k:
        # D4-③: flag a near-tie (5% band) straddling the max_modes cap; with
        # previous_selection the earlier pick wins the boundary to avoid
        # flapping between S_15 calibration updates.
        cut, nxt = candidates[k - 1], candidates[k]
        near_tie = (norms[cut] - norms[nxt]) <= 0.05 * norms[cut]
        if (near_tie and previous_selection
                and nxt in previous_selection and cut not in previous_selection):
            candidates[k - 1], candidates[k] = nxt, cut

    def stack_of(selected):
        rows = [s15[NOLL15_TARGETS.index(t)] for t in selected]
        return np.vstack([np.asarray(rows, dtype=float), pt])

    def check(mat):
        sv = np.linalg.svd(mat, compute_uv=False)
        rank = int(np.sum(sv > 1e-10 * max(float(sv[0]), 1e-12)))
        cond = float(sv[0] / sv[-1]) if sv[-1] > 0 else math.inf
        return rank, cond, sv

    attempts = []
    selected = list(candidates[:k])
    # 5x5 stack needs exactly k wavefront rows + 2 pointing rows: if the
    # threshold candidates are fewer, fill from the rescue pool (strongest
    # first) and say so; a stack with fewer rows is not square and would
    # lose the unique-u property (D3).
    rescue_used = False
    while len(selected) < k and rescue_pool:
        selected.append(rescue_pool.pop(0))
        rescue_used = True
    pool = list(candidates[k:]) + rescue_pool
    while True:
        mat = stack_of(selected)
        rank, cond, sv = check(mat)
        attempts.append({"selected": list(selected), "rank": rank,
                         "condition": cond})
        if rank == mat.shape[0] and cond <= float(cond_limit):
            ok = True
            break
        if not pool:
            ok = False
            break
        # D4 fallback: drop the weakest selected mode, try the next candidate.
        weakest = min(selected, key=lambda t: norms[t])
        selected.remove(weakest)
        selected.append(pool.pop(0))
        selected.sort(key=order_key)

    result = {
        "selected": selected,
        "selected_norms": {t: norms[t] for t in selected},
        "stacked": mat.tolist(),
        "rank": rank,
        "condition": cond,
        "singular_values": sv.tolist(),
        "row_norms": norms,
        "threshold_abs": threshold_abs,
        "near_tie": near_tie,
        "rescue_used": rescue_used,
        "attempts": attempts,
        "ok": ok,
        "targets": list(NOLL15_TARGETS),
        "control_names": CONTROL_NAMES,
        "control_units": CONTROL_UNITS,
        "source": "zemax-zos-api",
        "label": "EXTERNAL-CHECK",
        "note": ("data-driven row selection (D3/D4): row-norm threshold "
                 f"{threshold:.0%} of max, top {max_modes} modes, slot-order "
                 "tie-break; rescue pool/fallback engaged as needed"
                 if ok else
                 "no mode combination satisfied rank/cond limits"),
    }
    if _doc:
        result["zmx"] = _doc.get("zmx", "")
    return result


def control15(a_full12: Sequence[float],
              theta_target: Sequence[float] = (0.0, 0.0),
              mode_targets: Optional[Sequence[float]] = None,
              threshold: float = 0.05, max_modes: int = 3,
              cond_limit: float = DEFAULT_COND_LIMIT,
              use_bounds: bool = True,
              lower: Optional[Sequence[float]] = None,
              upper: Optional[Sequence[float]] = None,
              path15: Optional[str] = None) -> dict:
    """Compensate a measured 12-mode state through the auto-selected 5x5 stack.

    Semantics follow the lsq 补偿约定: solve [S_rows; P] u = b with
    b = [mode_target_i − a_i (selected rows); theta_target], i.e. drive the
    selected measured modes to their targets (default 0) while holding the
    pointing command.  ``a_full12`` is in NOLL15_TARGETS order (waves).

    Unselected measured modes are never dropped (D4-⑤): they come back in the
    ``routing`` table with amplitude, row norm and attribution —
    ``insensitive`` (row norm below the selection threshold), ``alignment``
    (N5/N6 astigmatism -> 装调), ``background`` (Noll >= 9 -> FEA/背景),
    ``unselected`` otherwise.
    """
    a = np.asarray(a_full12, dtype=float).reshape(-1)
    if a.size != 12:
        raise ValueError("a_full12 must have 12 values (Noll 4..15)")
    if not np.all(np.isfinite(a)):
        raise ValueError("a_full12 contains non-finite values")
    theta = np.asarray(theta_target, dtype=float).reshape(-1)
    if theta.size != 2:
        raise ValueError("theta_target must have 2 values (theta_x, theta_y)")

    sel = select_control_modes(threshold=threshold, max_modes=max_modes,
                               cond_limit=cond_limit, path15=path15)
    if not sel["ok"]:
        return {"ok": False, "selection": sel,
                "note": "selection failed rank/cond checks; nothing solved",
                "source": "zemax-zos-api", "label": "EXTERNAL-CHECK"}

    if path15 is not None:
        s15 = np.asarray(load_sensitivity15(path15)["S_Z15"], dtype=float)
    else:
        f15 = load_sensitivity15()
        if f15 is not None:
            s15 = np.asarray(f15["S_Z15"], dtype=float)
        else:
            s15, _pt, _doc = build_s15_from_full()
    labels = sel["selected"]
    rows = [s15[NOLL15_TARGETS.index(t)] for t in labels]
    A = np.asarray(sel["stacked"], dtype=float)
    mt = np.zeros(len(labels)) if mode_targets is None else \
        np.asarray(mode_targets, dtype=float).reshape(-1)
    if mt.size != len(labels):
        raise ValueError("mode_targets must match the selected mode count")
    b = np.concatenate([mt - a[[NOLL15_TARGETS.index(t) for t in labels]],
                        theta])
    lo = np.asarray(lower if lower is not None else LOWER, dtype=float)
    hi = np.asarray(upper if upper is not None else UPPER, dtype=float)
    if lo.size != 5 or hi.size != 5:
        raise ValueError("bounds must have 5 values")
    if use_bounds:
        u, bls_info = bounded_least_squares(A, b, lo, hi)
        active = int(bls_info["n_active"])
    else:
        u = np.linalg.solve(A, b)
        active = 0
    pred = A @ u
    residual = pred - b

    threshold_abs = float(sel["threshold_abs"])
    routing = []
    for i, t in enumerate(NOLL15_TARGETS):
        if t in labels:
            continue
        norm = float(sel["row_norms"][t])
        # 口径 v2 归属优先级：像散 (N5/N6) 永远是装调项（M2 不敏感不影响
        # 它的归属）；Noll>=9 是 FEA/背景项；其余未达阈值的是灵敏度不足。
        if t in ("N5", "N6"):
            attr = "alignment"
        elif int(t[1:]) >= 9:
            attr = "background"
        elif norm < threshold_abs:
            attr = "insensitive"
        else:
            attr = "unselected"
        routing.append({"mode": t, "amplitude_waves": float(a[i]),
                        "row_norm": norm, "attribution": attr})

    return {
        "ok": True,
        "u": u.tolist(),
        "selected": labels,
        "target": b.tolist(),
        "predicted": pred.tolist(),
        "residual": residual.tolist(),
        "wavefront_residual_waves": float(np.linalg.norm(residual[:3])),
        "pointing_residual_arcsec": float(np.linalg.norm(residual[3:])),
        "rank": int(sel["rank"]),
        "condition": float(sel["condition"]),
        "unique_solution": sel["rank"] == 5,
        "active_constraints": active,
        "near_tie": bool(sel["near_tie"]),
        "routing": routing,
        "targets": list(labels) + ["theta_x", "theta_y"],
        "control_names": CONTROL_NAMES,
        "control_units": CONTROL_UNITS,
        "source": "zemax-zos-api",
        "label": "EXTERNAL-CHECK",
        "note": ("control15: data-driven selected rows + pointing, unique u "
                 "(口径 v2 point 6); unselected modes routed, not dropped"),
    }

