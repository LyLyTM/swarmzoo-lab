"""Benchmark tables for swarmzoo-lab.  All values exact Fractions,
printed as decimals rounded to 4 places (exact values in tests)."""
import os
import sys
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
)


def dec(x):
    return "  inf " if x is None else f"{float(x):.4f}"


print("== 1. Identical deterministic vs random vs arbitration (makespan) ==")
for m in (2, 3, 4):
    for n in (4, 8, 12):
        print(f"m={m} n={n:2d} identical={dec(expected_makespan(m, n, dist_identical))} "
              f"random={dec(expected_makespan(m, n, dist_random))} "
              f"arbitration={dec(expected_makespan(m, n, dist_arbitration))}")
for k in (2, 4, 8, 12):
    print(f"expected distinct claims m=4 k={k}: {dec(expected_distinct(dist_random(4, k)))}")

print("\n== 2. Choice correlation rho and exploration eps (m=4, n=12) ==")
for rho in (F(0), F(1, 4), F(1, 2), F(3, 4), F(1)):
    print(f"rho={float(rho):.2f} makespan={dec(expected_makespan(4, 12, lambda m, k, r=rho: dist_correlated(m, k, r)))}")
for eps in (F(0), F(1, 10), F(1, 4), F(1, 2), F(3, 4), F(1)):
    indep = expected_makespan(4, 12, lambda m, k, e=eps: dist_eps_mixture(m, k, e))
    shared = expected_makespan(4, 12, lambda m, k, e=eps: dist_eps_mixture(m, k, e, shared=True))
    print(f"eps={float(eps):.2f} independent={dec(indep)} shared-seed={dec(shared)}")

print("\n== 3. Partial visibility v, deterministic best-visible rule (m=3, n=6) ==")
for v in (F(1, 8), F(1, 4), F(3, 8), F(1, 2), F(5, 8), F(3, 4), F(1)):
    indep = expected_makespan(3, 6, lambda m, k, vv=v: dist_visibility(m, k, vv))
    shared = expected_makespan(3, 6, lambda m, k, vv=v: dist_visibility(m, k, vv, shared=True))
    print(f"v={float(v):.3f} independent-masks={dec(indep)} shared-mask={dec(shared)}")

print("\n== 4. Job ordering census (sizes in {1,2,3}, sum of completion times) ==")
for n, m in ((5, 2), (6, 3)):
    c = ordering_census(n, (1, 2, 3), m)
    print(f"n={n} m={m} census={c['count']} " +
          " ".join(f"{p}={dec(c['mean'][p])}(opt {c['optimal_hits'][p]})" for p in c["mean"]) +
          f" identical-SJF worse than arb-FIFO: {c['identical_sjf_worse_than_arb_fifo']}/{c['count']}")

print("\n== 5. Heterogeneous routing: greedy job-cluster pair ranking census ==")
c = routing_census(3, (1, 2, 4))
print(f"3x3 matrices census={c['count']}")
for r in ("duration", "speedup", "regret", "optimal"):
    extra = "" if r == "optimal" else f" optimal-hits={c['optimal_hits'][r]} strict-best={c['strict_best'][r]}"
    print(f"{r:9s} mean-makespan={dec(c['mean_makespan'][r])} mean-sum={dec(c['mean_sum'][r])}{extra}")

print("\n== 6. Owned vs shared clusters census (a,b in 0..8) ==")
c = owned_shared_census(8)
print(f"cases={c['count']} sharing gains={c['gain_cases']} ties={c['tie_cases']} "
      f"losses={c['loss_cases']} mean-gain={dec(c['mean_gain'])} "
      f"shared+collision worse than private={c['collision_worse_than_private']}")

print("\n== 7. Failures: distinct vs duplicate vs hybrid claims (2 dispatchers) ==")
for n in (2, 6, 12, 24):
    for f in (F(1, 4), F(1, 2), F(3, 4), F(9, 10)):
        print(f"n={n:2d} f={float(f):.2f} distinct={dec(failure_makespan(n, f, 'distinct'))} "
              f"duplicate={dec(failure_makespan(n, f, 'duplicate'))} "
              f"hybrid={dec(failure_makespan(n, f, 'hybrid'))}")

print("\n== 8. Self-interested credit game (2 dispatchers, 2 jobs) ==")
for vh in (F(1), F(3, 2), F(2), F(3)):
    g = selfish_game(vh)
    print(f"v_high={float(vh):.1f} Nash={g['nash']} social-cost split=2 collision=3 "
          f"fee-threshold={dec(collision_fee_threshold(vh))}")

print("\n== 9. Finite-buffer queue turnaround (m=4, capacity=16) ==")
for lam in (F(1, 2), F(9, 10), F(3, 2), F(5, 2), F(7, 2), F(9, 2)):
    row = []
    for pol in ("identical", "random", "arbitration"):
        turn, loss = queue_mean_turnaround(4, lam, pol)
        row.append(f"{pol}={dec(turn)}(loss {float(loss):.4f})")
    print(f"lambda={float(lam):.1f} " + " ".join(row))
for k in (1, 2, 4, 8, 16, 64):
    print(f"random service rate k={k}: {dec(service_rate(4, k, 'random'))}")

print("\n== 10. Partial arbitration, fallback retries, resolver rule (m=4, n=12) ==")
for a in range(5):
    print(f"arbitrated {a}/4 makespan={dec(expected_makespan(4, 12, lambda m, k, a=a: dist_partial_arbitration(m, k, a)))}")
for r in range(5):
    print(f"fallback retries={r} makespan={dec(expected_makespan(4, 12, lambda m, k, r=r: dist_fallback(m, k, r)))}")
for rule in ("priority", "fastest", "random", "round_robin"):
    print(f"resolver {rule:12s} expected duration speeds(1,2,4)={dec(resolver_expected_duration([1, 2, 4], rule))}")
