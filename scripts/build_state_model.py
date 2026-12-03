"""Build the WP6 state-model database from the simulation truth chain.

真实链条：FEA(h,T) → Grid Sag → Zemax → OPD → Noll 4..15 拟合 → a_sim(h,T)
（scripts/zemax_grid_sag.py，需 Zemax 许可）。本机无许可：库以**解析合成
真值链**生成（线弹性静力下重力+温度严格线性叠加，D7 —— 单变量扫掠解耦
在仿真内是精确的），全部系数标 SIM-TRUTH，未测模态不写入；真实
FEA→Zemax 链就绪后用同一脚本重跑替换并更新 label。

用法：
    .venv/bin/python scripts/build_state_model.py --out data/state_model
    .venv/bin/python scripts/build_state_model.py --out data/state_model \
        --seed 7 --sigma 0.001
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from products.optics.zernike import NOLL_STATE_TERMS
from products.state_model import (fit, predict, save_state_model,
                                  validate_holdout)

# 合成真值映射（SIM-TRUTH；量级对标实测行范数与经验热漂移）：
#   重力项 B/C：与实测行范数成比例（N4 主导 23.3，N7/N8 2.16 的百分位）
#   温度项 D：铝合金镜座 α~23e-6，ΔT=10K 的焦移 ~ 十分位 waves 量级
TRUE_THETA = {
    "N4": [0.05, 0.90, 0.25, 0.012, 0.002],
    "N5": [0.00, 0.00, 0.00, 0.000, 0.000],   # 像散：M2/重力不驱动（装调项）
    "N6": [0.00, 0.00, 0.00, 0.000, 0.000],
    "N7": [0.02, 0.30, -0.12, 0.004, 0.001],
    "N8": [-0.03, 0.28, 0.15, -0.005, 0.001],
    "N9": [0.00, 0.00, 0.00, 0.000, 0.000],   # 三叶草：预期 ≈0（保留零行）
    "N10": [0.00, 0.00, 0.00, 0.000, 0.000],
    "N11": [0.00, 0.02, 0.01, 0.002, 0.000],  # 球差：小幅重力/热响应
    "N12": [0.00, 0.00, 0.00, 0.000, 0.000],
    "N13": [0.00, 0.00, 0.00, 0.000, 0.000],
    "N14": [0.00, 0.00, 0.00, 0.000, 0.000],
    "N15": [0.00, 0.00, 0.00, 0.000, 0.000],
}
#: 已辨识（写入数据库）的模式：非零真值行。零行（像散/三叶草等）写进去
#: 也全是 0，写明"未测/不驱动"更诚实——只收辨识过且非平凡的模式。
IDENTIFIED = ("N4", "N7", "N8", "N11")
SIGMA = {m: 0.001 for m in IDENTIFIED}  # PD 单工况精度（waves）


def truth_record(h_deg: float, t_ref: float, dT: float) -> dict:
    x = np.array([1.0, np.cos(np.radians(h_deg)), np.sin(np.radians(h_deg)),
                  dT], dtype=float)
    a = {}
    for m in IDENTIFIED:
        a[m] = float(x @ np.asarray(TRUE_THETA[m])[:4])
    return {"h_deg": h_deg, "T_C": t_ref + dT, "dT": dT, "a": a}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/state_model")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--t0", type=float, default=10.0, help="参考温度 T0 (C)")
    args = ap.parse_args()

    # DoE（指令 WP6）：h ∈ {0,15,30,45,60,75,90} × T 三水平（T0−5/0/+5）。
    # 留出 (h=30/60, T=+5) 不入训练（验收 1）。
    holdout_h = (30.0, 60.0)
    holdout_dT = 5.0
    train, holdout = [], []
    for h in (0.0, 15.0, 30.0, 45.0, 60.0, 75.0, 90.0):
        for dT in (-5.0, 0.0, 5.0):
            rec = truth_record(h, args.t0, dT)
            rec["sigma"] = dict(SIGMA)
            if h in holdout_h and abs(dT - holdout_dT) < 1e-12:
                holdout.append(rec)
            else:
                train.append(rec)

    rng = np.random.default_rng(args.seed)
    for rec in train:  # PD 测量噪声（真值链本身无噪声；测量才有）
        for m in rec["a"]:
            rec["a"][m] += float(rng.normal(0.0, SIGMA[m]))

    res = fit(train, modes=IDENTIFIED)
    val = validate_holdout(res, holdout, modes=IDENTIFIED)
    print("condition=%.2f ht_corr=%.4f well_conditioned=%s"
          % (res["condition"], res["ht_correlation"], res["well_conditioned"]))
    print("holdout ok=%s max_abs_err=%.2e (%d rows)"
          % (val["ok"], val["max_abs_err"], len(val["rows"])))
    if not val["ok"]:
        for r in val["rows"]:
            if not r["ok"]:
                print("  FAIL", r)
        return 1

    out = Path(args.out)
    path = save_state_model(
        res, out / "state_model.json", label="SIM-TRUTH",
        valid_range={"h_deg": [0, 90], "T_C": [args.t0 - 5, args.t0 + 5]},
        extra={
            "truth_chain": "analytic linear superposition (D7) standing in "
                           "for FEA->GridSag->Zemax; rerun with the real "
                           "chain when a licensed Zemax host is available",
            "doe": {"h_deg": [0, 15, 30, 45, 60, 75, 90],
                    "T_offset_C": [-5, 0, 5],
                    "holdout": {"h_deg": list(holdout_h),
                                "T_offset_C": holdout_dT}},
            "holdout_validation": {"ok": val["ok"],
                                   "max_abs_err_waves": val["max_abs_err"],
                                   "gate": "max(3*sigma_PD, 5%|a|)"},
            "seed": args.seed,
        })
    print("wrote", path)
    print(json.dumps(res["theta"], indent=2)[:400])
    return 0


if __name__ == "__main__":
    sys.exit(main())
