"""WP1 tests: 12-term PD state (Noll 4..15), backward compat, validation."""
import sys
import unittest

import numpy as np

sys.path.insert(0, "/home/legend-star/telescope_gpu")

from products.optics.forward import forward_psf_numpy
from products.optics.zernike import (DEFAULT_TERMS, NOLL_STATE_TERMS,
                                     NOLL_TERM_MAP, PROJECT_ALIAS_TO_NOLL,
                                     resolve_terms, term_grids)
from products.pd.core import term_bounds
from products.pd.service import invert_psf

DEFOCUS = (-2.0, -1.0, 0.0, 1.0, 2.0)


class Noll15TableTest(unittest.TestCase):
    def test_noll_mapping(self):
        # D2: N 标签 = 真实 Noll 编号（N7 = y 彗差，N8 = x 彗差）。
        self.assertEqual(NOLL_TERM_MAP["N4"], (2, 0))
        self.assertEqual(NOLL_TERM_MAP["N7"], (3, -1))
        self.assertEqual(NOLL_TERM_MAP["N8"], (3, 1))
        self.assertEqual(len(NOLL_TERM_MAP), 12)
        self.assertEqual(len(NOLL_STATE_TERMS), 12)
        self.assertEqual(NOLL_STATE_TERMS[0], "N4")
        self.assertEqual(NOLL_STATE_TERMS[-1], "N15")

    def test_alias_table(self):
        self.assertEqual(PROJECT_ALIAS_TO_NOLL["Z4"], "N4")
        self.assertEqual(PROJECT_ALIAS_TO_NOLL["Z8"], "N8")
        self.assertEqual(PROJECT_ALIAS_TO_NOLL["Z9"], "N7")


class Noll15ResolveTest(unittest.TestCase):
    def test_default_path_labels_unchanged(self):
        # 数值契约：terms=None 保持历史 3 项状态与标签，既有调用不受影响。
        self.assertEqual(resolve_terms(None), ("Z4", "Z8", "Z9"))
        self.assertEqual(resolve_terms(DEFAULT_TERMS), DEFAULT_TERMS)

    def test_noll_state_accepted(self):
        self.assertEqual(resolve_terms(NOLL_STATE_TERMS), NOLL_STATE_TERMS)

    def test_alias_grids_bit_identical(self):
        # Z4/N4、Z8/N8、Z9/N7 是同一天多项式：网格逐位一致（数值契约）。
        for zlab, nlab in PROJECT_ALIAS_TO_NOLL.items():
            a = term_grids(48, (zlab,))[zlab]
            b = term_grids(48, (nlab,))[nlab]
            self.assertTrue(np.array_equal(a, b), (zlab, nlab))

    def test_unknown_label_message(self):
        with self.assertRaises(ValueError) as ctx:
            resolve_terms(("N99",))
        self.assertIn("N99", str(ctx.exception))
        self.assertIn("N15", str(ctx.exception))  # 已知标签清单含 Noll 标签

    def test_double_booked_nm_rejected(self):
        with self.assertRaises(ValueError):
            resolve_terms(("Z4", "N4"))


class Noll15BoundsTest(unittest.TestCase):
    def test_bounds_contain_truth_box(self):
        # WP1 步骤 2：N4 ±1.8，其余 ±0.35；真值盒对称且含零。
        lo, hi = term_bounds(NOLL_STATE_TERMS)
        i4 = NOLL_STATE_TERMS.index("N4")
        for i, lab in enumerate(NOLL_STATE_TERMS):
            self.assertLess(lo[i], 0.0, lab)
            self.assertGreater(hi[i], 0.0, lab)
            if i != i4:
                self.assertAlmostEqual(hi[i], 0.35, places=12, msg=lab)
        self.assertAlmostEqual(hi[i4], 1.8, places=12)
        self.assertAlmostEqual(lo[i4], -1.8, places=12)


class Noll15LoopTest(unittest.TestCase):
    """12 项无噪回环：真值在界内、恢复 <1e-6 λ/项（WP1 验收①）。"""

    TRUTH = {"N4": 0.9, "N5": 0.12, "N6": -0.20, "N7": 0.30, "N8": -0.25,
             "N9": 0.10, "N10": -0.15, "N11": 0.22, "N12": 0.08,
             "N13": -0.12, "N14": 0.18, "N15": -0.09}

    def test_loop_recovery_12_terms(self):
        n = 48
        labels = NOLL_STATE_TERMS
        lo, hi = term_bounds(labels)
        coeff = [self.TRUTH[lab] for lab in labels]
        for c, l, h in zip(coeff, lo, hi):  # 真值在界内
            self.assertGreater(c, l)
            self.assertLess(c, h)
        stack = np.stack([forward_psf_numpy(coeff, d, n=n, terms=labels)
                          for d in DEFOCUS], axis=0)
        # 8 起点 + maxeval=3000 是 12 维盆地的经验下限：4 起点会落进
        # 离焦符号翻转支（N4=-0.73 vs +0.9），8 起点稳定找到真解盆地
        # （实测 ~42 s、每起点 ~740 evals 内收敛，cost ~1e-19）。
        res = invert_psf(stack.tolist(), DEFOCUS, truth=coeff, maxeval=3000,
                         n_starts=8, seed=7, terms=labels)
        self.assertEqual(res["terms"], list(labels))
        for lab, c in zip(labels, coeff):
            err = abs(res["zernike"][lab] - c)
            self.assertLess(err, 1e-6, "%s err=%.3e" % (lab, err))


if __name__ == "__main__":
    unittest.main()
