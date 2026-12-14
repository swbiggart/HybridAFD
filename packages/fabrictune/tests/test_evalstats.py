# SPDX-License-Identifier: Apache-2.0
"""Independent checks for the data-free evaluation functions."""
import itertools
import math
import random
import unittest

from fabrictune import evalstats as stats


class EvaluationTests(unittest.TestCase):
    def test_holm_and_exact_sign_test(self):
        for n in range(16):
            for b in range(n + 1):
                a = n - b
                tail = sum(math.comb(n, j) for j in range(min(a, b) + 1))
                self.assertEqual(stats.exact_binomial_two_sided(a, b), min(1.0, 2 * tail / 2**n))
        self.assertEqual(stats.exact_binomial_two_sided(625, 625), 1.0)
        self.assertEqual(stats.exact_binomial_two_sided(999, 0), 2**-998)
        raw = [.035, .04, .005, .035, 1.]
        expected = [.14, .14, .025, .14, 1.]
        for indices in itertools.permutations(range(len(raw))):
            self.assertEqual(stats.holm_adjust([raw[i] for i in indices]), [expected[i] for i in indices])
        self.assertEqual(stats.holm_adjust([.0249999, .5])[0], .0499998)

    def test_marginal_and_paired_confidence(self):
        self.assertIsNone(stats.wilson_interval(0, 0))
        self.assertIsNone(stats.paired_binary_ci95(0, 0, 0))
        self.assertEqual(stats.wilson_interval(0, 12)[0], 0)
        self.assertEqual(stats.wilson_interval(12, 12)[1], 1)
        self.assertAlmostEqual(stats.wilson_interval(80, 100)[0], .711171, places=6)
        for n in (1, 164, 1250, 13000):
            radius = 100 * (1 - .0125**(1 / n))
            lo, hi = stats.paired_binary_ci95(0, 0, n)
            self.assertAlmostEqual(lo, -radius, places=10)
            self.assertAlmostEqual(hi, radius, places=10)
        # Check exact small-sample coverage by summing the trinomial mass.
        n = 12
        for pos, neg in ((.2, .1), (.01, 0.), (.4, .55), (1., 0.)):
            covered = 0.
            for a in range(n + 1):
                for b in range(n + 1 - a):
                    lo, hi = stats.paired_binary_ci95(a, b, n)
                    self.assertLessEqual(lo, 100 * (b - a) / n)
                    self.assertGreaterEqual(hi, 100 * (b - a) / n)
                    if lo <= 100 * (pos - neg) <= hi:
                        prob = neg**a * pos**b * (1 - pos - neg)**(n - a - b)
                        covered += math.comb(n, a) * math.comb(n - a, b) * prob
            self.assertGreaterEqual(covered, .95)

    def test_detectable_difference(self):
        self.assertIsNone(stats.paired_mde(2, .1))
        self.assertIsNone(stats.paired_mde(0, .15))
        self.assertAlmostEqual(stats.paired_mde(541, .1), 3.8, places=1)
        self.assertGreater(stats.paired_mde(541, .1, comparisons=16), stats.paired_mde(541, .1))
        self.assertLess(stats.paired_mde(400, .15), stats.paired_mde(200, .15))

    def test_cluster_draws_resample_whole_pairs(self):
        before = random.getstate()
        pairs = [(-2, 2), (3, 1), (0, 0)]
        a = stats.clustered_bootstrap_ci(pairs, seed=8, n_boot=256)
        self.assertEqual(a, stats.clustered_bootstrap_ci(pairs, seed=8, n_boot=256))
        self.assertEqual(before, random.getstate())
        self.assertEqual((a["ci_lo"], a["ci_hi"]), (-1, 3))
        self.assertAlmostEqual(a["mean"], 1 / 3)
        self.assertAlmostEqual(a["effective_clusters"], 9 / 5)
        self.assertAlmostEqual(stats.kish_effective_n([8e240, 1e240, 1e240]), 100 / 66)
        self.assertIsNone(stats.clustered_bootstrap_ci([])["mean"])
        self.assertIsNone(stats.clustered_bootstrap_ci([(0, 4)])["ci_lo"])

    def test_coarse_support_never_exceeds_full_divergence(self):
        p = {"a": .5, "b": .3, "c": .2}
        q = {"a": .25, "b": .35, "c": .4}
        kl = stats.coarsened_kl_lower_bound
        self.assertEqual(kl({}, {}), 0.)
        self.assertEqual(kl({"a": 1}, {"a": 0}), math.inf)
        almost = {"a": math.nextafter(1.0, 0.0)}
        self.assertEqual(kl(almost, {"a": 1.0}), 0.0)
        self.assertEqual(kl({"a": .95}, {"a": 1.0}), math.inf)
        self.assertAlmostEqual(kl({"a": .5, "b": .3}, {"a": .25, "c": .4}), .5 * math.log(4 / 3))
        full = sum(p[k] * math.log(p[k] / q[k]) for k in p)
        for m, n in itertools.product(range(4), repeat=2):
            x = kl(dict(list(p.items())[:m]), dict(list(q.items())[-n:]))
            self.assertTrue(0 <= x <= full + 1e-12)

    def test_frontier_canonicalizes_ties(self):
        rows = [dict(id=i, x=x, y=y) for i, x, y in
                (("a", 0, 3), ("b", 0, 3), ("c", 1, 3), ("d", 2, 4), ("e", 1, 2))]
        for perm in itertools.permutations(rows):
            self.assertEqual(stats.frontier_2d(perm, minimize="x", maximize="y"), [rows[0], rows[3]])

    def test_invalid_inputs_do_not_turn_into_successful_scores(self):
        bad = [lambda: stats.wilson_interval(3, 2), lambda: stats.wilson_interval(True, 1),
               lambda: stats.exact_binomial_two_sided(-1, 10), lambda: stats.holm_adjust([math.nan]),
               lambda: stats.kish_effective_n([.5, -.1]), lambda: stats.paired_binary_ci95(6, 4, 9),
               lambda: stats.clustered_bootstrap_ci([(1, 0)]), lambda: stats.paired_mde(20, .1, comparisons=0),
               lambda: stats.coarsened_kl_lower_bound({"a": .8, "b": .5}, {}),
               lambda: stats.frontier_2d([{"id": "a", "x": 2, "y": None}], minimize="x", maximize="y")]
        for call in bad:
            with self.assertRaises(ValueError):
                call()
