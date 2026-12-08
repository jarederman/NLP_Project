from __future__ import annotations

import unittest

import numpy as np

from src.a14_qe import auroc, average_precision, confidence_order, doc_entropy, doc_stats, ece, flag_weights, \
    item_calibration, margins, precision_recall_at, recall_threshold, review, risk_coverage


class A14Tests(unittest.TestCase):
    def test_flag_weights_break_ties_in_expectation(self):
        w = flag_weights(np.array([0.1, 0.5, 0.5, 0.9]), 2)
        np.testing.assert_allclose(w, [1, 0.5, 0.5, 0])
        self.assertAlmostEqual(w.sum(), 2)

    def test_precision_recall_at(self):
        p, r = precision_recall_at(np.array([0.1, 0.2, 0.8, 0.9]), np.array([1, 0, 1, 0], bool), 0.5)
        self.assertAlmostEqual(p, 0.5)
        self.assertAlmostEqual(r, 0.5)

    def test_auroc_matches_pairs(self):
        rng = np.random.default_rng(0)
        bad = rng.integers(0, 4, 30).astype(float)
        lab = rng.random(30) < 0.4
        pos, neg = bad[lab], bad[~lab]
        brute = np.mean([1.0 if a > b else 0.5 if a == b else 0.0 for a in pos for b in neg])
        self.assertAlmostEqual(auroc(bad, lab), brute)

    def test_average_precision_groups_ties(self):
        ap = average_precision(np.array([0.9, 0.8, 0.8, 0.1]), np.array([1, 0, 1, 0], bool))
        self.assertAlmostEqual(ap, 0.5 * 1 + 0.5 * 2 / 3)

    def test_recall_threshold_and_review(self):
        score = np.array([0.1, 0.2, 0.3, 0.4, 0.9])
        low = np.array([1, 1, 1, 1, 0], bool)
        tau = recall_threshold(score, low, 0.75)
        self.assertAlmostEqual(tau, 0.3)
        r = review(score, low, tau)
        self.assertAlmostEqual(r["recall"], 0.75)
        self.assertAlmostEqual(r["review_share"], 0.6)

    def test_entropy_and_margin(self):
        self.assertAlmostEqual(doc_entropy(np.array([0.5, 0.0])), 0.5, places=6)
        self.assertEqual(doc_entropy(np.array([0.5]), np.array([False])), 0.0)
        np.testing.assert_allclose(margins(np.array([0.9, 0.5, 0.7, 0.1])), [0.2])

    def test_doc_stats_and_full_coverage(self):
        score = np.array([0.9, 0.8, 0.1, 0.2, 0.5, 0.5, 0.5, 0.5])
        f1 = np.array([1.0, 0.9, 0.2, 0.3, 0.6, 0.9, 0.7, 0.8])
        st = doc_stats(score, f1)
        self.assertEqual(st["pair_sum"][0], 6)
        self.assertAlmostEqual(st["pair_sum"][1], 3)          # all score ties: 0.5 each
        self.assertAlmostEqual(st["top1"][1], 0.25)
        self.assertAlmostEqual(st["sat_regret"][0], 0.1)
        rc = risk_coverage(confidence_order(np.array([0.3, 0.0])), st, coverages=(0.5, 1.0))
        self.assertAlmostEqual(rc["risk"][0], 0.0)
        self.assertAlmostEqual(rc["risk"][1], 1 - 9 / 12)

    def test_calibration(self):
        e = ece(np.array([0.05, 0.05, 0.95, 0.95]), np.array([0, 0, 1, 1]))
        self.assertAlmostEqual(e["ece"], 0.05)
        c = item_calibration(np.linspace(0, 1, 20), np.linspace(0, 1, 20), np.zeros(20, bool))
        self.assertAlmostEqual(c["ece"], 0.0)
        self.assertAlmostEqual(c["monotonic_rho"], 1.0)


if __name__ == "__main__":
    unittest.main()
