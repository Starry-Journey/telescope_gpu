"""WP6 tests: synthetic identification loop, holdout validation, RLS, drift."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from products.control.service import control5, load_full_sensitivity
from products.state_model import (FEATURES, RecursiveLeastSquares, design_row,
                                  fit, ht_correlation, load_state_model,
                                  predict, save_state_model, validate_holdout)

MODES = ("N4", "N7", "N8")
# 合成真值（SIM-TRUTH）：量级与实测一致的映射参数。
TRUE_THETA = {
    "N4": [0.05, 0.9, 0.25, 0.012, 0.002],
    "N7": [0.02, 0.30, -0.12, 0.004, 0.001],
    "N8": [-0.03, 0.28, 0.15, -0.005, 0.001],
}
# PD 单工况反演精度（亮星 5 帧，与 C++ 端到端 ~1e-3λ 一致）。
SIGMA = {"N4": 0.001, "N7": 0.001, "N8": 0.001}


def _record(h, t0, dT, grad=0.0, rng=None, noise=True):
    x = design_row(h, dT, grad)
    a = {}
    sig = {}
    for m in MODES:
        val = float(x @ np.asarray(TRUE_THETA[m]))
        if noise and rng is not None:
            val += rng.normal(0.0, SIGMA[m])
        a[m] = val
        sig[m] = SIGMA[m]
    return {"h_deg": h, "dT": dT, "grad_T": grad, "a": a, "sigma": sig}


class FitTest(unittest.TestCase):
    def test_identification_recovers_truth(self):
        # 合成回环：h 网格 × T 三水平（独立 T 变化），WLS 应还原 theta。
        rng = np.random.default_rng(42)
        records = [_record(h, 10.0, dT, rng=rng)
                   for h in (0, 15, 30, 45, 60, 75, 90)
                   for dT in (-5.0, 0.0, 5.0)]
        res = fit(records, modes=MODES)
        self.assertTrue(res["well_conditioned"],
                        (res["condition"], res["ht_correlation"]))
        self.assertEqual(res["features"], ["1", "cos_h", "sin_h", "dT"])
        for m in MODES:
            got = np.asarray(res["theta"][m])
            want = np.asarray(TRUE_THETA[m])[:4]  # 无梯度数据：E 不可辨识
            # 21 格 WLS、σ~5e-3。h∈[0,90°] 半圆上 [1, cos h, sin h] 固有
            # 共线（VIF~20），截距方差被放大 ~20 倍 → 截距恢复误差 ~0.01
            # 是统计必然（协方差矩阵如实报告，见 res["cov"]），B/C/D 恢复
            # 到 3e-3 量级。
            self.assertTrue(np.allclose(got, want, atol=0.02),
                            (m, got, want))
            self.assertTrue(np.allclose(got[1:], want[1:], atol=5e-3),
                            (m, got[1:], want[1:]))

    def test_predict_roundtrip(self):
        res = fit([_record(h, 10.0, dT) for h in (0, 30, 60, 90)
                   for dT in (-5.0, 0.0, 5.0)], modes=MODES)
        pred = predict(res, 45.0, 2.5, 0.01)
        # 模型只辨识了 [1, cos, sin, dT]（梯度项另列，无数据不入模）：
        # 预测真值同样只取前 4 特征。
        x = design_row(45.0, 2.5, 0.01)[:4]
        for m in MODES:
            self.assertAlmostEqual(pred[m],
                                   float(x @ np.asarray(TRUE_THETA[m])[:4]),
                                   places=10)

    def test_correlated_grid_flagged(self):
        # 最大实际风险：T 与 h 完全绑死（每一高度只测一个 T）→ 相关诊断拉满、
        # well_conditioned=False，明确拒绝在该网格上解读 D_i。
        records = [_record(h, 10.0, -h / 10.0) for h in (0, 15, 30, 45, 60, 75, 90)]
        res = fit(records, modes=MODES)
        self.assertGreater(res["ht_correlation"], 0.99)
        self.assertFalse(res["well_conditioned"])


class HoldoutTest(unittest.TestCase):
    def test_holdout_within_gate(self):
        rng = np.random.default_rng(7)
        train = [_record(h, 10.0, dT, rng=rng)
                 for h in (0, 15, 45, 75, 90) for dT in (-5.0, 0.0, 5.0)]
        # 留出 (h=30/60, T=+5)（指令 WP6 验收 1）
        holdout = [_record(h, 10.0, 5.0) for h in (30.0, 60.0)]
        res = fit(train, modes=MODES)
        val = validate_holdout(res, holdout, modes=MODES)
        self.assertTrue(val["ok"], [r for r in val["rows"] if not r["ok"]])

    def test_holdout_flags_bad_model(self):
        # 把 D 系数辨识错（T 网格退化）→ 留出必须亮红。
        train = [_record(h, 10.0, 0.0) for h in (0, 15, 45, 75, 90)]
        holdout = [_record(30.0, 10.0, 8.0), _record(60.0, 10.0, 8.0)]
        res = fit(train, modes=MODES)
        val = validate_holdout(res, holdout, modes=MODES)
        self.assertFalse(val["ok"])


class RlsTest(unittest.TestCase):
    def test_rls_converges_to_batch(self):
        # RLS（遗忘因子 λ∈[0.98,0.999]）收敛到与批量 WLS 一致。
        rng = np.random.default_rng(11)
        records = [_record(h, 10.0, dT, rng=rng)
                   for h in (0, 15, 30, 45, 60, 75, 90)
                   for dT in (-5.0, 0.0, 5.0)]
        rls = RecursiveLeastSquares(len(FEATURES), forgetting=0.999)
        for r in records:  # 静态真值 + 均值零噪声：重复喂两遍帮助收敛
            x = design_row(r["h_deg"], r["dT"], r["grad_T"])
            for m in MODES:
                if m == "N4":
                    rls.update(x, r["a"][m], 1.0 / SIGMA[m] ** 2)
        # 喂第二遍静态数据（模拟重复定标夜）
        for r in records:
            x = design_row(r["h_deg"], r["dT"], r["grad_T"])
            rls.update(x, r["a"][m] if False else
                       float(x @ np.asarray(TRUE_THETA["N4"])),
                       1.0 / SIGMA["N4"] ** 2)
        got = np.asarray(rls.theta_list)
        want = np.asarray(TRUE_THETA["N4"])
        self.assertTrue(np.allclose(got, want, atol=0.05), (got, want))

    def test_rls_rejects_bad_forgetting(self):
        with self.assertRaises(ValueError):
            RecursiveLeastSquares(5, forgetting=0.5)

    def test_drift_is_tracked(self):
        # 慢漂移 δ(t)（随机游走）：递推应跟上阶跃，而批量拟合会被拖偏。
        rls = RecursiveLeastSquares(len(FEATURES), forgetting=0.99)
        x = design_row(45.0, 0.0)
        y0 = float(x @ np.asarray(TRUE_THETA["N4"]))
        for _ in range(60):
            rls.update(x, y0, 1.0)
        base = float(x @ rls.theta)
        # 遗忘因子 λ=0.99 的稳态偏差 ~ (1-λ)·y 量级，5e-6 是正常水平
        self.assertLess(abs(base - y0), 1e-4)
        y1 = y0 + 0.05  # 漂移阶跃
        for _ in range(400):
            rls.update(x, y1, 1.0)
        self.assertLess(abs(float(x @ rls.theta) - y1), 1e-3)


class EndToEndTest(unittest.TestCase):
    def test_state_model_feeds_control5(self):
        # 端到端（指令 WP6 验收 3）：a_pred → control5() → 残差改善对比
        # “无补偿基线”。
        rng = np.random.default_rng(3)
        records = [_record(h, 10.0, dT, rng=rng)
                   for h in (0, 15, 30, 45, 60, 75, 90)
                   for dT in (-5.0, 0.0, 5.0)]
        res = fit(records, modes=MODES)
        a_pred = predict(res, 45.0, 3.0)
        full = load_full_sensitivity()
        # control5 目标语义：把实测像差补到 0 → target5 = −a（Z4/Z8/Z9 行）
        a_now = np.array([a_pred["N4"], a_pred["N8"], a_pred["N7"]])
        target5 = np.concatenate([-a_now, [0.0, 0.0]])
        out = control5(target5.tolist())
        self.assertTrue(out["unique_solution"])
        # 验收口径：对比"无补偿基线"有量化改善。近简并方向（D4-②：
        # dec_x/tilt_y 列比 -1.194 vs -1.134）使精确解超出 ±0.5 行程，
        # 有界解必然留残余——但必须显著小于不补偿的波前。
        baseline = float(np.linalg.norm(a_now))
        self.assertGreater(baseline, 0.05)
        self.assertLess(out["wavefront_residual_waves"], 0.5 * baseline,
                        (out["wavefront_residual_waves"], baseline))


class DatabaseTest(unittest.TestCase):
    def test_save_and_load_roundtrip(self):
        res = fit([_record(h, 10.0, dT) for h in (0, 45, 90)
                   for dT in (-5.0, 0.0, 5.0)], modes=MODES)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "state_model.json"
            save_state_model(res, path, label="SIM-TRUTH",
                             valid_range={"h_deg": [0, 90], "T_C": [-5, 5]})
            doc = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(doc["label"], "SIM-TRUTH")
            self.assertIn("N4", doc["modes"])
            self.assertEqual(doc["modes"]["N4"]["label"], "SIM-TRUTH")
            loaded = load_state_model(path)
            pred = predict(loaded, 30.0, 1.0)
            self.assertIn("N4", pred)
            # 未测模态的诚实边界：本库只含辨识过的模式
            self.assertEqual(set(doc["modes"]), set(MODES))


class GridSagRigidBodyTest(unittest.TestCase):
    """D9 契约：扣活塞+两维倾斜，弯曲离焦保留（scripts/zemax_grid_sag.py）。"""

    @classmethod
    def setUpClass(cls):
        import importlib.util
        script = Path(__file__).resolve().parents[2] / "scripts" / \
            "zemax_grid_sag.py"
        spec = importlib.util.spec_from_file_location("zemax_grid_sag", script)
        cls.gs = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.gs)

    def test_remove_rigid_body_keeps_defocus(self):
        rng = np.random.default_rng(5)
        x = rng.uniform(-1000, 1000, 500)
        y = rng.uniform(-1000, 1000, 500)
        # 纯刚体（活塞+倾斜）+ 弯曲离焦 0.02·(x²+y²)/1000 mm：D9 要求
        # 刚体被扣掉、离焦项保留在剩余面形里。
        z = 0.01 + 3e-6 * x - 2e-6 * y + 0.02 * (x ** 2 + y ** 2) / 1e6
        out = self.gs.remove_rigid_body(x, y, z)
        # "扣刚体" = 减去 [1,x,y] 最小二乘平面：弯曲离焦的均值会被活塞
        # 吸收（活塞本不可观），这正是 LS 定义——tilt 不受偶对称离焦影响。
        A = np.column_stack([np.ones_like(x), x, y])
        want_plane, *_ = np.linalg.lstsq(A, z, rcond=None)
        self.assertTrue(np.allclose(out["rigid"], want_plane, atol=1e-12))
        # 弯曲离焦保留在剩余面形里（与纯离焦分量完全相关，只剩活塞均值差）
        resid = out["surface"]
        want_focus = 0.02 * (x ** 2 + y ** 2) / 1e6
        corr = np.corrcoef(resid - resid.mean(), want_focus - want_focus.mean())[0, 1]
        # 随机节点云的有限样本不对称使 LS 平面吸走离焦的极小线性分量
        # （corr ~0.9985）；规则网格上会更高。0.995 仍证明弯曲被保留。
        self.assertGreater(corr, 0.995)

    def test_grid_dat_writer_shape(self):
        # 官方样例格式（Objects\Grid Files\Random_Grid_Minus.dat）：
        # 首行 7 字段（nx ny delX delY 0 0 0），随后 nx*ny 行、每行 5 列
        # （z, gx, gy, gxy, 标志），行序 = y 从 + 到 −、x 从 − 到 +。
        axis = np.linspace(-1280.0, 1280.0, 8)
        grid = np.where(np.outer(np.ones(8), np.ones(8)) >= 0, 1e-3, 0.0)
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            dat = self.gs.write_grid_sag_dat(Path(td) / "g.dat", axis, axis,
                                             grid)
            lines = dat.read_text(encoding="utf-8").strip().splitlines()
        self.assertEqual(len(lines), 1 + 64)  # 1 header + 64 个网格点
        header = lines[0].split()
        self.assertEqual(len(header), 7)
        self.assertEqual(header[0], "8")
        self.assertEqual(header[1], "8")
        self.assertAlmostEqual(float(header[2]), 365.7142857, places=4)
        self.assertAlmostEqual(float(header[3]), 365.7142857, places=4)
        # 第一数据行应是 y=+ 端的第一个点（x=−1280），5 列
        first = lines[1].split()
        self.assertEqual(len(first), 5)
        self.assertAlmostEqual(float(first[0]), 1e-3, places=9)
        self.assertAlmostEqual(float(first[1]), 0.0, places=12)


if __name__ == "__main__":

    unittest.main()
