import os
import sys
import unittest
from fractions import Fraction as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from swarmzoo.core import (  # noqa: E402
    collision_fee_threshold,
    dist_arbitration,
    dist_correlated,
    dist_eps_mixture,
    dist_fallback,
    dist_identical,
    dist_partial_arbitration,
    dist_random,
    dist_visibility,
    expected_distinct,
    expected_makespan,
    failure_makespan,
    ordering_census,
    owned_shared_census,
    queue_mean_turnaround,
    resolver_expected_duration,
    routing_census,
    selfish_game,
    service_rate,
    stirling2,
)


class TestCollisionBasics(unittest.TestCase):
    def test_stirling(self):
        self.assertEqual([stirling2(4, k) for k in range(5)], [0, 1, 7, 6, 1])

    def test_distributions_sum_to_one(self):
        for dist in (dist_random(4, 7), dist_correlated(3, 5, F(1, 3)),
                     dist_eps_mixture(3, 5, F(1, 4)),
                     dist_visibility(3, 5, F(1, 2)),
                     dist_visibility(3, 5, F(1, 2), shared=True)):
            self.assertEqual(sum(dist.values()), 1)

    def test_identical_makespan_independent_of_m(self):
        for m in (1, 2, 3, 4, 8):
            self.assertEqual(expected_makespan(m, 12, dist_identical), 12)

    def test_random_beats_identical_exact(self):
        self.assertEqual(expected_makespan(2, 4, dist_random), F(8, 3))
        self.assertLess(expected_makespan(4, 12, dist_random), F(43, 10))
        self.assertEqual(expected_makespan(4, 12, dist_arbitration), 3)

    def test_expected_distinct(self):
        self.assertEqual(expected_distinct(dist_random(4, 4)), F(175, 64))
        self.assertEqual(expected_distinct(dist_random(4, 2)), F(15, 8))


class TestCorrelationExploration(unittest.TestCase):
    def test_rho_endpoints_and_monotone(self):
        vals = [expected_makespan(4, 12, lambda m, k, r=rho: dist_correlated(m, k, r))
                for rho in (F(0), F(1, 4), F(1, 2), F(3, 4), F(1))]
        self.assertEqual(vals[-1], 12)
        self.assertEqual(vals, sorted(vals))
        # convex blow-up: second half of rho costs more than the first
        self.assertGreater(vals[-1] - vals[2], vals[2] - vals[0])

    def test_shared_seed_exploration_worthless_exact(self):
        for eps in (F(0), F(1, 10), F(1, 2), F(1)):
            self.assertEqual(
                expected_makespan(4, 12, lambda m, k, e=eps: dist_eps_mixture(m, k, e, shared=True)),
                12)

    def test_independent_exploration_monotone_to_random(self):
        vals = [expected_makespan(4, 12, lambda m, k, e=eps: dist_eps_mixture(m, k, e))
                for eps in (F(0), F(1, 4), F(1, 2), F(1))]
        self.assertEqual(vals, sorted(vals, reverse=True))
        self.assertEqual(vals[-1], expected_makespan(4, 12, dist_random))


class TestVisibility(unittest.TestCase):
    def test_full_visibility_is_identical_collision(self):
        self.assertEqual(
            expected_makespan(3, 6, lambda m, k: dist_visibility(m, k, F(1))), 6)

    def test_hiding_queue_helps_independent_masks(self):
        half = expected_makespan(3, 6, lambda m, k: dist_visibility(m, k, F(1, 2)))
        quarter = expected_makespan(3, 6, lambda m, k: dist_visibility(m, k, F(1, 4)))
        self.assertLess(half, quarter)
        self.assertLess(half, F(37, 10))  # beats full visibility (6) by far

    def test_shared_mask_always_worse(self):
        for v in (F(1, 4), F(1, 2), F(3, 4)):
            indep = expected_makespan(3, 6, lambda m, k, vv=v: dist_visibility(m, k, vv))
            shared = expected_makespan(3, 6, lambda m, k, vv=v: dist_visibility(m, k, vv, shared=True))
            self.assertGreater(shared, indep)
            self.assertGreater(shared, 6)  # worse than seeing everything


class TestOrderingRouting(unittest.TestCase):
    def test_ordering_census(self):
        c = ordering_census(5, (1, 2, 3), 2)
        self.assertEqual(c["count"], 243)
        self.assertEqual(c["optimal_hits"]["arb_sjf"], 243)   # SPT optimal
        self.assertEqual(c["optimal_hits"]["identical_sjf"], 0)
        self.assertEqual(c["identical_sjf_worse_than_arb_fifo"], 243)
        self.assertEqual(c["mean"]["identical_sjf"], F(230, 9))
        self.assertLess(c["mean"]["arb_ljf"], c["mean"]["identical_sjf"])

    def test_routing_census_regret_best_greedy(self):
        c = routing_census(3, (1, 2, 4))
        self.assertEqual(c["count"], 19683)
        self.assertEqual(c["optimal_hits"]["regret"], 16248)
        self.assertEqual(c["optimal_hits"]["duration"], 13223)
        self.assertLess(c["mean_makespan"]["regret"], c["mean_makespan"]["speedup"])
        self.assertLess(c["mean_makespan"]["speedup"], c["mean_makespan"]["duration"])
        self.assertLess(c["mean_makespan"]["optimal"], c["mean_makespan"]["regret"])


class TestOwnedShared(unittest.TestCase):
    def test_sharing_never_loses_but_collision_does(self):
        c = owned_shared_census(8)
        self.assertEqual((c["gain_cases"], c["tie_cases"], c["loss_cases"]), (56, 24, 0))
        self.assertEqual(c["mean_gain"], F(5, 4))
        self.assertEqual(c["collision_worse_than_private"], 64)


class TestFailures(unittest.TestCase):
    def test_hybrid_dominates_grid(self):
        for n in (2, 6, 12, 24):
            for f in (F(1, 4), F(1, 2), F(3, 4), F(9, 10)):
                hybrid = failure_makespan(n, f, "hybrid")
                self.assertLessEqual(hybrid, failure_makespan(n, f, "distinct"))
                self.assertLessEqual(hybrid, failure_makespan(n, f, "duplicate"))

    def test_duplicate_only_endgame(self):
        # small n, high f: duplicate beats distinct
        self.assertLess(failure_makespan(6, F(9, 10), "duplicate"),
                        failure_makespan(6, F(9, 10), "distinct"))
        # large n: distinct throughput 2(1-f) > duplicate 1-f^2 wins
        self.assertGreater(failure_makespan(24, F(9, 10), "duplicate"),
                           failure_makespan(24, F(9, 10), "distinct"))
        self.assertEqual(failure_makespan(6, F(1, 2), "duplicate"), 8)


class TestSelfish(unittest.TestCase):
    def test_any_value_gap_unique_collision_nash(self):
        for vh in (F(3, 2), F(2), F(3), F(10)):
            self.assertEqual(selfish_game(vh)["nash"], [(0, 0)])

    def test_equal_values_bad_nash_coexists(self):
        self.assertEqual(len(selfish_game(F(1))["nash"]), 4)

    def test_fee_threshold_half_gap(self):
        self.assertEqual(collision_fee_threshold(F(3)), 1)
        self.assertEqual(collision_fee_threshold(F(3, 2)), F(1, 4))


class TestQueue(unittest.TestCase):
    def test_random_service_rate_tends_to_m(self):
        rates = [service_rate(4, k, "random") for k in (1, 2, 4, 8, 16, 64)]
        self.assertEqual(rates, sorted(rates))
        self.assertLess(rates[-1], 4)
        self.assertGreater(rates[-1], F(39, 10))

    def test_identical_saturates_random_does_not(self):
        turn_i, loss_i = queue_mean_turnaround(4, F(3, 2), "identical")
        turn_r, loss_r = queue_mean_turnaround(4, F(3, 2), "random")
        turn_a, _ = queue_mean_turnaround(4, F(3, 2), "arbitration")
        self.assertGreater(loss_i, F(1, 3))
        self.assertLess(loss_r, F(1, 1000))
        self.assertLess(turn_a, turn_r)
        self.assertLess(turn_r, F(13, 10))


class TestPartialAndResolver(unittest.TestCase):
    def test_one_outsider_free(self):
        self.assertEqual(
            expected_makespan(4, 12, lambda m, k: dist_partial_arbitration(m, k, 3)), 3)
        self.assertEqual(
            expected_makespan(4, 12, lambda m, k: dist_partial_arbitration(m, k, 1)), 6)

    def test_fallback_retries_equal_arbitration_at_m_minus_1(self):
        self.assertEqual(
            expected_makespan(4, 12, lambda m, k: dist_fallback(m, k, 3)), 3)
        self.assertEqual(
            expected_makespan(4, 12, lambda m, k: dist_fallback(m, k, 0)), 12)

    def test_resolver_rules(self):
        self.assertEqual(resolver_expected_duration([1, 2, 4], "priority"), 1)
        self.assertEqual(resolver_expected_duration([1, 2, 4], "fastest"), F(1, 4))
        self.assertEqual(resolver_expected_duration([1, 2, 4], "random"), F(7, 12))
        self.assertEqual(resolver_expected_duration([1, 2, 4], "round_robin"), F(7, 12))


if __name__ == "__main__":
    unittest.main()
