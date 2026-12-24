"""WP3 tests: data-driven mode selection (D3/D4) + control15."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from products.control.service import (CONTROL_NAMES, NOLL15_TARGETS,
                                      build_s15_from_full, control15,
                                      load_full_sensitivity,
                                      load_sensitivity15,
                                      select_control_modes)


def _write_full15(tmp: Path, s15, p, **extra):
    doc = {
        "source": "synthetic structure test",
        "zmx": "synthetic",
        "wavelength_um": 0.7,
        "controls": list(CONTROL_NAMES),
        "S_Z15": {"targets": list(NOLL15_TARGETS),
                  "matrix": np.asarray(s15, dtype=float).tolist()},
        "P": {"targets": ["theta_x", "theta_y"],
              "matrix": np.asarray(p, dtype=float).tolist()},
        "label": "SYNTHETIC",
    }
    doc.update(extra)
    path = tmp / "sensitivity_zemax_full15.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    return str(path)


# 合成 P：tilt 列取实测量级/10（80-90 arcsec/mrad），避免合成堆叠里
# 指向列与微小 N-行近共线把 cond 顶过 1e4（实测 A 的 cond=1351.8）。
P = np.array([[40.0, 20.0, -20.0, 90.0, -80.0],
              [5.0, -10.0, 10.0, 80.0, 90.0]])


class SelectionSelfCheckTest(unittest.TestCase):
    """① 现行实测数据：选行={N4,N8,N7}（范数降序、并列按工程槽位序），

    堆叠矩阵与现行 A=[S_Z; P] 逐位一致（D3 的自洽断言）。"""

    def test_real_data_selection_matches_a_bitwise(self):
        full = load_full_sensitivity()
        sel = select_control_modes()
        self.assertTrue(sel["ok"])
        self.assertEqual(sel["selected"], ["N4", "N8", "N7"])
        self.assertTrue(np.array_equal(np.asarray(sel["stacked"]), full["A"]),
                        "stacked matrix must equal A=[S_Z;P] bit-for-bit")
        self.assertEqual(sel["rank"], 5)
        self.assertFalse(sel["near_tie"])
        # 行范数（决策表 D3 的自检数字）
        self.assertAlmostEqual(sel["selected_norms"]["N4"], 23.284178, places=5)
        self.assertAlmostEqual(sel["selected_norms"]["N8"],
                               sel["selected_norms"]["N7"], places=9)

    def test_real_full15_selection_matches_a(self):
        # 外部核对 S_15（zos_s_full15.py，EXTERNAL-CHECK，OpticStudio 真实
        # 处方）：选行与堆叠必须与现行 A=[S_Z;P] 逐位一致（两次独立 ZOS
        # 核对已证实逐位可复现），且 N11 球差行 0.176 < 阈值 → 路由为背景
        # 项而非控制行。
        f15 = load_sensitivity15()
        if f15 is None:
            self.skipTest("S_15 data file not present")
        self.assertEqual(f15["doc"]["label"], "EXTERNAL-CHECK")
        sel = select_control_modes()
        self.assertTrue(sel["ok"])
        self.assertEqual(sel["selected"], ["N4", "N8", "N7"])
        self.assertTrue(np.array_equal(np.asarray(sel["stacked"]),
                                       load_full_sensitivity()["A"]),
                        "stack from the real 12-row S_15 must equal A")
        self.assertAlmostEqual(sel["row_norms"]["N11"], 0.176276, places=5)
        res = control15([0.0] * 12)
        routing = {r["mode"]: r for r in res["routing"]}
        self.assertEqual(routing["N11"]["attribution"], "background")

    def test_assembled_s15_rows_match_source(self):
        s15, p, _ = build_s15_from_full()
        self.assertEqual(s15[NOLL15_TARGETS.index("N4")].tolist(),
                         load_full_sensitivity()["S_Z"][0].tolist())
        self.assertEqual(s15[NOLL15_TARGETS.index("N5")].tolist(),
                         load_full_sensitivity()["S_astig"][0].tolist())
        self.assertTrue(np.all(s15[NOLL15_TARGETS.index("N9")] == 0.0))


class SelectionSyntheticTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def _base_s15(self):
        s15 = np.zeros((12, 5))
        s15[0] = [23.0, 0.0, 0.0, 0.0, 0.0]            # N4
        s15[3] = [0.0, -1.6, 0.0, 0.0, 1.4]            # N7
        s15[4] = [0.0, -1.6, 0.0, 0.0, 1.4]            # N8 (twin of N7)
        # N11: threshold-below rescue candidate (0.05*23=1.15 > 1.1),
        # linearly independent of N8 and well conditioned (cond ~1.1e3)
        # so the rank fallback can actually pass the rank/cond check.
        s15[7] = [0.0, 0.0, 1.1, 0.0, 0.0]
        return s15

    def test_zero_rows_never_selected(self):
        # ② 合成含零行 S_15：零行（N5/N6/N9/N10/N12..N15）永不入选。
        path = _write_full15(self.tmp_path, self._base_s15(), P)
        sel = select_control_modes(path15=path)
        self.assertTrue(sel["ok"])
        for t in sel["selected"]:
            self.assertGreater(sel["row_norms"][t], 0.0)
        self.assertNotIn("N5", sel["selected"])
        self.assertNotIn("N9", sel["selected"])

    def test_rank_deficient_top3_falls_back(self):
        # ④ rank<5 回退：N7/N8 行完全相同 → top3 堆叠秩亏 → 用 N11 替换。
        path = _write_full15(self.tmp_path, self._base_s15(), P)
        sel = select_control_modes(path15=path)
        self.assertTrue(sel["ok"])
        self.assertIn("N11", sel["selected"])
        self.assertGreaterEqual(len(sel["attempts"]), 2)
        self.assertEqual(sel["rank"], 5)

    def test_no_viable_combination_reports_failure(self):
        # 所有候选行都相同（秩 1）→ 任何组合都 rank<5 → ok=False + 尝试日志。
        s15 = np.zeros((12, 5))
        for i in range(6):
            s15[i] = [1.0 * (i + 1), 0.0, 0.0, 0.0, 0.0]
        path = _write_full15(self.tmp_path, s15, P)
        sel = select_control_modes(path15=path)
        self.assertFalse(sel["ok"])
        self.assertGreaterEqual(len(sel["attempts"]), 2)

    def test_previous_selection_hysteresis(self):
        # D4-③：近并列（5% 内）跨越 max_modes 封顶时，previous_selection
        # 优先——防止 S_15 标定更新在两个同等好的选择之间来回抖动。
        s15 = np.zeros((12, 5))
        s15[0] = [23.0, 0.0, 0.0, 0.0, 0.0]     # N4  norm 23
        s15[3] = [0.0, -1.6, 0.0, 0.0, 1.4]     # N7  norm 2.13
        # 并列行放在 decenter 列（P 在该列只有 ±20 arcsec/mm），避免与
        # tilt 列 900/800 的大指向系数近共线把 cond 顶过上限。
        s15[7] = [0.0, 0.0, 1.20, 0.0, 0.0]     # N11 norm 1.20 (rank 3)
        s15[1] = [0.0, 1.17, 0.0, 0.0, 0.0]     # N5  norm 1.17 (rank 4, 5% band)
        path = _write_full15(self.tmp_path, s15, P)
        fresh = select_control_modes(path15=path)
        self.assertEqual(fresh["selected"], ["N4", "N7", "N11"])
        self.assertTrue(fresh["near_tie"])
        held = select_control_modes(path15=path,
                                    previous_selection=["N4", "N7", "N5"])
        self.assertEqual(held["selected"], ["N4", "N7", "N5"])


class Control15Test(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_large_amplitude_zero_row_routes_not_selected(self):
        # ③ D4-①：行零但测量幅值大的模态 → 路由表（不进控制行）。
        a = np.zeros(12)
        a[NOLL15_TARGETS.index("N9")] = 0.8   # 大幅值、行范数 0
        a[NOLL15_TARGETS.index("N4")] = 0.5
        a[NOLL15_TARGETS.index("N7")] = 0.2
        a[NOLL15_TARGETS.index("N8")] = -0.2
        res = control15(a.tolist(), path15=None)  # 用实测 full.json（N9 行=0）
        self.assertTrue(res["ok"])
        self.assertNotIn("N9", res["selected"])
        routing = {r["mode"]: r for r in res["routing"]}
        self.assertIn("N9", routing)
        # N9（Noll>=9）→ 背景项：即使行范数为 0（M2 无权威），归属仍是
        # FEA/背景——路由语义回答“谁来处理”，行范数字段回答“M2 能否动”。
        self.assertEqual(routing["N9"]["attribution"], "background")
        # 外部核对 S_15 的三叶草行有极小残响应（6.6e-5，非严格零）
        self.assertLess(routing["N9"]["row_norm"], 1e-3)
        self.assertAlmostEqual(routing["N9"]["amplitude_waves"], 0.8)
        # N5/N6（像散）→ 装调；N11..N15（Noll>=9）→ 背景（口径 v2 验收：
        # “Z5/Z6→装调、j≥9→背景”，灵敏度信息在 row_norm 字段）
        self.assertEqual(routing["N5"]["attribution"], "alignment")
        self.assertEqual(routing["N6"]["attribution"], "alignment")
        self.assertEqual(routing["N11"]["attribution"], "background")
        # 外部核对 S_15（zos_s_full15.py）回填后 N11 球差行 = 0.176 waves/mm：
        # 真实、小于阈值 1.164，路由为背景项，行范数字段如实携带。
        self.assertAlmostEqual(routing["N11"]["row_norm"], 0.176276, places=5)

    def test_control15_insensitive_routing_synthetic(self):
        # 灵敏度不足标签：Noll<9、非像散、行范数低于阈值（合成数据才能
        # 构造 N8 弱行 + N9 强行的组合）。
        s15 = np.zeros((12, 5))
        s15[0] = [23.0, 0.0, 0.0, 0.0, 0.0]     # N4 strong
        s15[3] = [0.0, -1.6, 0.0, 0.0, 1.4]     # N7 strong
        s15[8] = [0.0, 0.0, 1.5, 0.0, 0.0]      # N9 strong（背景归属的行列）
        s15[4] = [0.9, 0.0, 0.0, 0.0, 0.0]      # N8 弱行 < 阈值 1.15
        path = _write_full15(self.tmp_path, s15, P)
        a = [0.0] * 12
        a[NOLL15_TARGETS.index("N8")] = 0.4     # 大幅值、弱行 → 路由不入选
        res = control15(a, path15=path)
        self.assertTrue(res["ok"])
        self.assertNotIn("N8", res["selected"])
        routing = {r["mode"]: r for r in res["routing"]}
        self.assertEqual(routing["N8"]["attribution"], "insensitive")
        self.assertAlmostEqual(routing["N8"]["amplitude_waves"], 0.4)
        self.assertEqual(routing["N9"]["attribution"], "background")

    def test_control15_nulls_selected_modes(self):
        # 全零测量：补偿后选中行应达 0、指向达指令值。
        a = [0.0] * 12
        # 无界精确解（验证 5x5 唯一性语义；有界触界行为单测见下）。
        res = control15(a, theta_target=(1.0, -2.0), use_bounds=False)
        self.assertTrue(res["ok"])
        self.assertEqual(res["selected"], ["N4", "N8", "N7"])
        self.assertLess(res["wavefront_residual_waves"], 1e-9)
        self.assertLess(res["pointing_residual_arcsec"], 1e-9)
        self.assertEqual(res["active_constraints"], 0)
        self.assertEqual(len(res["routing"]), 9)

    def test_control15_compensates_measured_state(self):
        # 非零测量（仅选中行有值）：u 应将其补偿到 0。
        a = [0.0] * 12
        a[NOLL15_TARGETS.index("N4")] = 0.6
        a[NOLL15_TARGETS.index("N8")] = 0.1
        a[NOLL15_TARGETS.index("N7")] = -0.15
        res = control15(a, use_bounds=False)
        self.assertTrue(res["ok"])
        self.assertLess(res["wavefront_residual_waves"], 1e-9)
        # 被补偿量出现在 target = 0 − a
        self.assertAlmostEqual(res["target"][0], -0.6, places=12)

    def test_control15_boundary_hit_stats(self):
        # ⑤ 触界统计：把上界压到无法补偿的位置 → active_constraints >= 1。
        a = [0.0] * 12
        a[NOLL15_TARGETS.index("N4")] = 0.49  # 默认界 ±0.5，需求 u4=-0.49/-23.28
        res = control15(a, lower=[-1.0] * 5, upper=[0.005] * 5)
        self.assertTrue(res["ok"])
        self.assertGreaterEqual(res["active_constraints"], 1)
        self.assertGreater(res["wavefront_residual_waves"], 1e-6)

    def test_control15_rejects_bad_inputs(self):
        with self.assertRaises(ValueError):
            control15([0.0] * 11)
        with self.assertRaises(ValueError):
            control15([float("nan")] + [0.0] * 11)
        with self.assertRaises(ValueError):
            control15([0.0] * 12, theta_target=(1.0,))


if __name__ == "__main__":
    unittest.main()
