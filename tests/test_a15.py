from __future__ import annotations

import unittest

import numpy as np

from src.a15_sat import block_rows, did, error_sharing, exclusive_endorsement, keep_columns, rank_residual, subset_rows, \
    undeserved


class A15Tests(unittest.TestCase):
    def test_keep_columns(self):
        full = keep_columns("Full", 31, False)
        self.assertEqual(full, list(range(31)))
        nosat = keep_columns("-SaT", 31, False)
        self.assertNotIn(1, nosat)
        self.assertEqual(len(nosat), 30)
        self.assertEqual(keep_columns("SaT only", 32, True), [1, 31])          # paragraph flag always kept
        self.assertEqual(keep_columns("-SaT -ModernBERT", 32, True)[:2], [0, 3])
        with self.assertRaises(ValueError):
            keep_columns("Full", 30, False)

    def test_rows(self):
        np.testing.assert_array_equal(subset_rows(2, (0, 2)), [0, 2, 4, 6])
        np.testing.assert_array_equal(block_rows(np.array([1, 1]), 2), [2, 3, 2, 3])

    def test_rank_residual_sums_to_zero(self):
        rng = np.random.default_rng(0)
        r = rank_residual(rng.random(40), rng.random(40))
        self.assertAlmostEqual(float(r.sum()), 0.0)
        perfect = rank_residual(np.arange(8.0), np.arange(8.0))
        np.testing.assert_allclose(perfect, 0.0)

    def test_undeserved(self):
        f1 = np.array([0.5, 0.9, 0.7, 0.7])
        score = np.array([0.8, 0.6, 0.6, 0.6])
        w, n = undeserved(score, f1)
        # punkt is truly worst (3 pairs) and scored highest in all of them
        self.assertEqual(n[0, 0], 3)
        self.assertEqual(w[0, 0], 3)
        # stanza is worse only than sat (tie in score -> 0.5); stanza vs wtp tie in F1 -> no pair
        self.assertEqual(n[0, 2], 1)
        self.assertAlmostEqual(w[0, 2], 0.5)
        self.assertEqual(n[0, 1], 0)

    def test_error_sharing_and_endorsement(self):
        y = np.array([1, 0, 0, 1], bool)
        cmat = np.array([[1, 0, 0, 1],      # punkt: right everywhere
                         [1, 1, 0, 1],      # sat: false split at gap 1 (only it errs)
                         [1, 0, 0, 0],      # stanza: miss at gap 3 (only it errs)
                         [1, 0, 0, 1]], bool)
        p = np.array([0.9, 0.7, 0.1, 0.8])
        es = error_sharing(p, cmat, y)
        self.assertEqual(es["_evidence_errors"], 1)                          # p > 0.5 at gap 1 is the evidence's error
        self.assertAlmostEqual(es["sat"]["shared"], 1.0)
        self.assertEqual(es["sat"]["errors"], 1)
        self.assertAlmostEqual(es["stanza"]["shared"], 0.0)
        self.assertTrue(np.isnan(es["punkt"]["shared"]))
        s, c = exclusive_endorsement(p, cmat, y, np.array([0, 0, 1, 1]), 2)
        self.assertAlmostEqual(s[0, 1], 0.7)                                 # false split endorsed with p
        self.assertAlmostEqual(s[1, 2], 0.2)                                 # miss endorsed with 1 - p
        self.assertEqual(c.sum(), 2)

    def test_did(self):
        self.assertAlmostEqual(did(np.array([0.1, 0.5, 0.3, 0.0]), 1), 0.3)


if __name__ == "__main__":
    unittest.main()
