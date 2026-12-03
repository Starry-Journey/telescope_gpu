"""WP2 tests: 12-term S_15 loader/diagnostics (synthetic matrix, SYNTHETIC label).

The real S_15 needs a licensed Zemax environment (scripts/zos_s_full15.py);
here the load/diagnose path is validated with an analytically constructed
synthetic matrix labelled SYNTHETIC — the numbers below are structure
checks, not physics.
"""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from products.control.service import (CONTROL_NAMES, NOLL15_TARGETS,
                                      load_sensitivity15, sensitivity15)


def _synthetic_doc():
    """12x5 S_Z15 + 2x5 P with known structure (values are NOT physics)."""
    rng = np.random.default_rng(42)
    # Row structure: N4 dominant, N7/N8 mid, N5/N6 zero (astigmatism blind),
    # N9..N15 small; columns generic so rank = 5.
    scale = {"N4": 23.0, "N5": 0.0, "N6": 0.0, "N7": 2.16, "N8": 2.16,
             "N9": 0.0, "N10": 0.0, "N11": 0.176, "N12": 0.02, "N13": 0.01,
             "N14": 0.03, "N15": 0.01}
    s15 = np.zeros((12, 5))
    for i, t in enumerate(NOLL15_TARGETS):
        s15[i] = scale[t] * (1.0 + 0.3 * rng.standard_normal(5))
    p = np.array([[40.0, 20.0, -20.0, 900.0, -800.0],
                  [5.0, -10.0, 10.0, 800.0, 900.0]])
    return {
        "source": "synthetic structure test",
        "zmx": "synthetic",
        "wavelength_um": 0.7,
        "controls": list(CONTROL_NAMES),
        "S_Z15": {"targets": list(NOLL15_TARGETS),
                  "matrix": s15.tolist(),
                  "unit": "waves/(mm or mrad) @ 0.7 um"},
        "S_astig": {"targets": ["N5", "N6"], "matrix": s15[1:3].tolist()},
        "P": {"targets": ["theta_x", "theta_y"], "matrix": p.tolist()},
        "baseline": {},
        "label": "SYNTHETIC",
    }


class Sensitivity15Test(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = str(Path(self.tmp.name) / "sensitivity_zemax_full15.json")
        Path(self.path).write_text(
            json.dumps(_synthetic_doc(), ensure_ascii=False, indent=2),
            encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def test_load_shapes_and_passthrough(self):
        full = load_sensitivity15(self.path)
        self.assertIsNotNone(full)
        self.assertEqual(full["S_Z15"].shape, (12, 5))
        self.assertEqual(full["P"].shape, (2, 5))
        self.assertEqual(full["doc"]["label"], "SYNTHETIC")

    def test_missing_file_returns_none(self):
        self.assertIsNone(load_sensitivity15(str(Path(self.tmp.name) / "no.json")))

    def test_bad_shape_rejected(self):
        doc = _synthetic_doc()
        doc["S_Z15"]["matrix"] = doc["S_Z15"]["matrix"][:11]
        bad = str(Path(self.tmp.name) / "bad.json")
        Path(bad).write_text(json.dumps(doc), encoding="utf-8")
        with self.assertRaises(ValueError):
            load_sensitivity15(bad)

    def test_nonfinite_rejected(self):
        doc = _synthetic_doc()
        doc["S_Z15"]["matrix"][3][2] = None
        bad = str(Path(self.tmp.name) / "nan.json")
        Path(bad).write_text(json.dumps(doc), encoding="utf-8")
        with self.assertRaises(ValueError):
            load_sensitivity15(bad)

    def test_diagnostics_structure(self):
        diag = sensitivity15(self.path)
        self.assertEqual(diag["targets"], list(NOLL15_TARGETS))
        # 零行（N5/N6 像散）：行范数 ~0，永不进入任何 column_modes。
        self.assertLess(diag["row_norm"]["N5"], 1e-9)
        self.assertLess(diag["row_norm"]["N6"], 1e-9)
        # 最大行范数模态是 N4（离焦），与 D3 的自洽预期一致。
        self.assertEqual(diag["row_norm_max_mode"], "N4")
        # rank(S_15 12x5) = 5（合成矩阵各列线性无关）。
        self.assertEqual(diag["rank"], 5)
        self.assertTrue(np.isfinite(diag["condition"]))
        # 每列模态清单不含零行。
        for name, modes in diag["column_modes"].items():
            self.assertNotIn("N5", modes, name)
            self.assertNotIn("N6", modes, name)
        # 透传标签（SYNTHETIC —— 不得伪装成实测）。
        self.assertEqual(diag["label"], "SYNTHETIC")

    def test_missing_real_file_raises_actionable_error(self):
        with self.assertRaises(FileNotFoundError) as ctx:
            sensitivity15(str(Path(self.tmp.name) / "no.json"))
        self.assertIn("zos_s_full15.py", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
