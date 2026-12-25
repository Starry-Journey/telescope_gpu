"""WP6: global state identification  a = f(h, T; theta_map) + drift.

决策 D5（概念修正）：h（高度角）与 T（温度）由编码器/温度计测量，是回归
输入，不是被估状态；被辨识的是映射参数 theta_map。PD 观测的是 a，不是
h/T。决策 D6：h 用物理正弦基（重力矢量方向余弦），T 线性 + 梯度项：

    a_i(h, T, t) = A_i + B_i·cos h + C_i·sin h + D_i·(T−T₀) + E_i·∇T + δ_i(t)

δ_i(t) 是慢漂移（装调残差蠕变），随机游走建模，由递推（RLS/卡尔曼）跟踪。
可分离性依据（D7）：线弹性静力下重力与温度都是线性载荷，叠加严格成立，
仿真单变量扫掠解耦是精确的；实机交互（α(T)、接触刚度）二阶，用交叉工况
验证（见 tests 的 additive 交叉用例）。

已知风险（必须写进文档）：真实场地 h 与 T 强相关（夜间降温伴随高度角
变化）→ D_i 不可辨识；必须安排独立于 h 的 T 变化（不同夜晚/恒温实验）。
:func:`fit` 返回设计矩阵条件数与 h/T 相关性诊断，供调用方把关。
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from products.optics.zernike import NOLL_STATE_TERMS

#: 基础设计特征（D6：h 物理正弦基 + T 线性；梯度项"另列"，仅当数据
#: 含 grad_T 变化时进入设计矩阵，见 fit()）。
BASE_FEATURES = ("1", "cos_h", "sin_h", "dT")
GRAD_FEATURE = "gradT"
FEATURES = BASE_FEATURES + (GRAD_FEATURE,)  # 全集（向后兼容的枚举）
#: 数据库 schema 版本。
SCHEMA_VERSION = 1
#: 留出验证的验收线：|a_pred − a_true| < max(3σ_PD, 5%|a|)。
HOLDOUT_REL = 0.05
HOLDOUT_NSIGMA = 3.0


def design_row(h_deg: float, dT: float, grad_t: float = 0.0) -> np.ndarray:
    """One design-matrix row [1, cos h, sin h, dT, gradT] (D6)."""
    h = math.radians(float(h_deg))
    return np.array([1.0, math.cos(h), math.sin(h),
                     float(dT), float(grad_t)], dtype=float)


def design_matrix(records: Sequence[dict],
                  features: Sequence[str] = BASE_FEATURES) -> np.ndarray:
    """(n_samples, len(features)) 设计矩阵；按 features 选择列。

    record 需要 h_deg/dT 键；选 gradT 列时需要 grad_T。这样无梯度观测的
    网格不会引入全零列（奇异正规矩阵），符合 D6"梯度项另列"。
    """
    rows = []
    for r in records:
        full = design_row(r["h_deg"], r.get("dT", 0.0), r.get("grad_T", 0.0))
        idx = [FEATURES.index(f) for f in features]
        rows.append(full[idx])
    return np.vstack(rows)


def _mode_vector(records: Sequence[dict], mode: str) -> np.ndarray:
    return np.asarray([float(r["a"][mode]) for r in records], dtype=float)


def _mode_sigma(records: Sequence[dict], mode: str, n: int) -> np.ndarray:
    sig = np.asarray([float(r.get("sigma", {}).get(mode, 1.0))
                      for r in records], dtype=float)
    if np.any(sig <= 0) or not np.all(np.isfinite(sig)):
        raise ValueError(f"mode {mode}: sigma must be positive and finite")
    return sig


def ht_correlation(X: np.ndarray, features: Sequence[str]) -> float:
    """dT 与 h 基函数张成空间的相关度 sqrt(R²)（场地最大实际风险）。

    dT 能被 [1, cos h, sin h] 线性组合解释的比例越高（T 变化只是随高度角
    一起走的夜间降温），D_i 越不可辨识。dT 恒定（无 T 工况）时返回 0。
    """
    if "dT" not in features:
        return 0.0
    j = features.index("dT")
    t_part = X[:, j]
    if float(np.std(t_part)) <= 0.0:
        return 0.0
    keep = [i for i, f in enumerate(features) if f != "dT"]
    basis = X[:, keep]
    beta, *_ = np.linalg.lstsq(basis, t_part, rcond=None)
    resid = t_part - basis @ beta
    tot = float(np.sum((t_part - t_part.mean()) ** 2))
    if tot <= 0:
        return 0.0
    r2 = 1.0 - float(np.sum(resid ** 2)) / tot
    return math.sqrt(min(max(r2, 0.0), 1.0))


def fit(records: Sequence[dict],
        modes: Sequence[str] = NOLL_STATE_TERMS) -> dict:
    """加权最小二乘辨识 theta_map（权 = 1/σ²，逐模态独立）。

    返回逐模态系数（FEATURES 顺序）、协方差（(XᵀWX)⁻¹）、设计矩阵
    条件数与 h/T 相关诊断。条件数过高（h/T 强相关或网格退化）时给出
    ``well_conditioned=False``——此时 D_i 不可辨识，按指令必须先补独立
    的 T 变化工况再下结论。
    """
    if len(records) < len(FEATURES):
        raise ValueError(f"need >= {len(FEATURES)} records to identify "
                         f"{len(FEATURES)} features per mode")
    # D6"另列"规则：dT/gradT 列只在数据携带变化时进入设计矩阵——常值列
    # 与常数列共线（奇异正规矩阵），且对辨识毫无信息量。
    features = ["1", "cos_h", "sin_h"]
    if len(records) >= 4:
        if float(np.std([float(r.get("dT", 0.0)) for r in records])) > 0.0:
            features.append("dT")
        if float(np.std([float(r.get("grad_T", 0.0)) for r in records])) > 0.0:
            features.append(GRAD_FEATURE)
    X = design_matrix(records, features)
    # 条件数（未加权；加权只改尺度，不改变相关性结构）
    cond = float(np.linalg.cond(X))
    corr = ht_correlation(X, features)
    theta: Dict[str, List[float]] = {}
    cov: Dict[str, List[List[float]]] = {}
    for mode in modes:
        y = _mode_vector(records, mode)
        sig = _mode_sigma(records, mode, len(records))
        W = 1.0 / sig ** 2
        Xw = X * W[:, None]
        AtW = X.T @ Xw
        try:
            cov_m = np.linalg.inv(AtW)
        except np.linalg.LinAlgError:
            raise ValueError(f"mode {mode}: singular normal matrix "
                             "(h/T correlation or degenerate grid)")
        theta[mode] = (cov_m @ (Xw.T @ y)).tolist()
        cov[mode] = cov_m.tolist()
    return {
        "features": features,
        "modes": list(modes),
        "theta": theta,
        "cov": cov,
        "condition": cond,
        "ht_correlation": corr,
        "well_conditioned": bool(cond < 1e6 and corr < 0.995),
        "n_records": len(records),
        "note": ("WLS identification of the mapping parameters (D5/D6); "
                 "h/T correlation is the dominant field risk (night cooling "
                 "tracks elevation) - independent T variations are required"),
    }


def predict(fit_result: dict, h_deg: float, dT: float,
            grad_t: float = 0.0) -> Dict[str, float]:
    """Predict a_i(h, T) from the identified mapping parameters."""
    full = design_row(h_deg, dT, grad_t)
    idx = [FEATURES.index(f) for f in fit_result["features"]]
    x = full[idx]
    return {mode: float(x @ np.asarray(coef, dtype=float))
            for mode, coef in fit_result["theta"].items()}


class RecursiveLeastSquares:
    """递推最小二乘 + 遗忘因子（在线跟踪慢漂移 δ(t)，D5 随机游走）。"""

    def __init__(self, n_features: int = len(FEATURES),
                 forgetting: float = 0.995,
                 delta: float = 1e3):
        if not (0.98 <= forgetting <= 0.999):
            raise ValueError("forgetting factor must be in [0.98, 0.999] "
                             "(instruction D5 range)")
        self.theta = np.zeros(n_features)
        self.P = np.eye(n_features) * float(delta)
        self.lam = float(forgetting)
        self.n = 0

    def update(self, x: np.ndarray, y: float, weight: float = 1.0) -> float:
        x = np.asarray(x, dtype=float)
        w = float(weight)
        Px = self.P @ x
        k = Px / (self.lam / w + x @ Px)
        resid = y - float(x @ self.theta)
        self.theta = self.theta + k * resid
        self.P = (self.P - np.outer(k, Px)) / self.lam
        self.n += 1
        return resid

    @property
    def theta_list(self) -> List[float]:
        return self.theta.tolist()


def validate_holdout(fit_result: dict, holdout: Sequence[dict],
                     modes: Sequence[str] = NOLL_STATE_TERMS) -> dict:
    """留出验证：|a_pred − a_true| < max(3σ_PD, 5%|a|)（指令 WP6 验收 1）。"""
    rows = []
    ok_all = True
    for r in holdout:
        pred = predict(fit_result, r["h_deg"], r.get("dT", 0.0),
                       r.get("grad_T", 0.0))
        for mode in modes:
            truth = float(r["a"][mode])
            sigma = float(r.get("sigma", {}).get(mode, 1.0))
            err = abs(pred[mode] - truth)
            gate = max(HOLDOUT_NSIGMA * sigma, HOLDOUT_REL * abs(truth))
            ok = err < gate
            ok_all = ok_all and ok
            rows.append({"mode": mode, "h_deg": r["h_deg"],
                         "dT": r.get("dT", 0.0), "truth": truth,
                         "pred": pred[mode], "abs_err": err,
                         "gate": gate, "ok": ok})
    return {"ok": ok_all, "rows": rows,
            "max_abs_err": max((r["abs_err"] for r in rows), default=0.0)}


def save_state_model(fit_result: dict, out_path: str | Path, *,
                     wavelength_nm: float = 632.8,
                     label: str = "SIM-TRUTH",
                     valid_range: Optional[dict] = None,
                     extra: Optional[dict] = None) -> Path:
    """写 data/state_model/state_model.json（指令 WP6 schema）。"""
    has_grad = GRAD_FEATURE in fit_result["features"]

    def coef_map(coef: List[float]) -> dict:
        vals = dict(zip(fit_result["features"], coef))
        return {"A": vals.get("1", 0.0), "B": vals.get("cos_h", 0.0),
                "C": vals.get("sin_h", 0.0), "D": vals.get("dT", 0.0),
                "E": (vals.get("gradT", 0.0) if has_grad else None)}
    doc = {
        "schema_version": SCHEMA_VERSION,
        "model": "a_i = A + B cos h + C sin h + D dT + E gradT + drift",
        "features": list(fit_result["features"]),
        "modes": {mode: {**coef_map(coef),
                         "cov": fit_result["cov"][mode],
                         "label": label}
                  for mode, coef in fit_result["theta"].items()},
        "valid_range": valid_range or {"h_deg": [0, 90], "T_C": [-20, 20]},
        "wavelength_nm": wavelength_nm,
        "condition": fit_result["condition"],
        "ht_correlation": fit_result["ht_correlation"],
        "well_conditioned": fit_result["well_conditioned"],
        "n_records": fit_result["n_records"],
        "label": label,
        "note": ("coefficients identified against the simulation truth "
                 "chain (label SIM-TRUTH); measured identification awaits "
                 "the DoE campaigns - do not read as as-built constants"),
    }
    if extra:
        doc.update(extra)
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(doc, ensure_ascii=False, indent=2),
                 encoding="utf-8")
    return p


def load_state_model(path: str | Path) -> dict:
    """读回 state_model.json（predict 兼容形态）。

    E=None（无梯度观测）的模式按"梯度列不存在"重建特征表，保证
    theta 向量宽度与 features 严格一致（predict 的矩阵乘法要求）。
    """
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    e_present = any(c.get("E") is not None for c in doc["modes"].values())
    features = list(BASE_FEATURES) + ([GRAD_FEATURE] if e_present else [])
    theta = {}
    for mode, c in doc["modes"].items():
        vals = {"1": c["A"], "cos_h": c["B"], "sin_h": c["C"],
                "dT": c["D"], "gradT": 0.0 if c.get("E") is None else c["E"]}
        theta[mode] = [vals[f] for f in features]
    return {"features": features, "modes": list(theta),
            "theta": theta, "condition": doc.get("condition"),
            "ht_correlation": doc.get("ht_correlation"),
            "well_conditioned": doc.get("well_conditioned"),
            "doc": doc}
