"""Exact finite models of multi-agent HPC job dispatch.

Self-formalised from the abstract of SwarmZoo (arXiv:2612.36191).
Everything is computed with fractions.Fraction over small censuses and
dynamic programs; no simulation, no floating point in results.

Model primitives
----------------
- m dispatchers claim jobs simultaneously each tick; a conflict
  resolver grants each claimed job to one claimant, losers idle.
- Unit jobs: a tick with d distinct claimed jobs completes d jobs.
- Policies differ only in the distribution of the distinct-claim
  count d given k jobs remaining, so expected makespan is an exact DP.
"""
from fractions import Fraction
from itertools import product, permutations
from math import comb, factorial

F = Fraction


# ---------------------------------------------------------------- occupancy
def stirling2(n, k):
    """Stirling numbers of the second kind, exact integers."""
    if k == 0:
        return int(n == 0)
    if k > n:
        return 0
    s = [0] * (k + 1)
    s[0] = 1
    for i in range(1, n + 1):
        for j in range(min(i, k), 0, -1):
            s[j] = j * s[j] + s[j - 1]
        s[0] = 0
    return s[k]


def dist_random(m, k):
    """Distinct-claim distribution: m dispatchers pick uniformly among k jobs."""
    if k == 0:
        return {0: F(1)}
    out = {}
    for d in range(1, min(m, k) + 1):
        out[d] = F(comb(k, d) * factorial(d) * stirling2(m, d), k ** m)
    return out


def dist_identical(m, k):
    """All dispatchers deterministically claim the same top job."""
    return {0: F(1)} if k == 0 else {1: F(1)}


def dist_arbitration(m, k):
    """Perfect conflict resolution: every dispatcher gets a distinct job."""
    return {min(m, k): F(1)}


def dist_eps_mixture(m, k, eps, shared=False):
    """Each dispatcher claims the top job, except exploration with prob eps.

    Independent: each dispatcher explores on its own (uniform job).
    Shared: one common coin -- either all explore the *same* random job
    (shared seed / shared parameters) or nobody explores.
    """
    if k == 0:
        return {0: F(1)}
    if shared:
        return {1: F(1)}  # top job or one shared random job: still 1 distinct
    p_top = (1 - eps) + eps / k
    p_other = eps / k
    out = {}
    for profile in product(range(k), repeat=m):
        prob = F(1)
        for choice in profile:
            prob *= p_top if choice == 0 else p_other
        d = len(set(profile))
        out[d] = out.get(d, F(0)) + prob
    return out


def dist_correlated(m, k, rho):
    """With prob rho all dispatchers copy one common uniform choice,
    otherwise they choose independently uniformly."""
    if k == 0:
        return {0: F(1)}
    out = {1: rho}
    for d, p in dist_random(m, k).items():
        out[d] = out.get(d, F(0)) + (1 - rho) * p
    return out


def dist_visibility(m, k, v, shared=False):
    """Each dispatcher sees each job independently with prob v and
    deterministically claims the lowest-index visible job (idle if none).

    Shared: one common visibility mask for all dispatchers.
    """
    if k == 0:
        return {0: F(1)}
    masks = list(product([0, 1], repeat=k))

    def mask_prob(mask):
        p = F(1)
        for bit in mask:
            p *= v if bit else (1 - v)
        return p

    def pick(mask):
        for i, bit in enumerate(mask):
            if bit:
                return i
        return None

    out = {}
    if shared:
        for mask in masks:
            d = 0 if pick(mask) is None else 1
            out[d] = out.get(d, F(0)) + mask_prob(mask)
        return out
    probs = [(pick(mask), mask_prob(mask)) for mask in masks]
    for combo in product(probs, repeat=m):
        prob = F(1)
        claimed = set()
        for choice, p in combo:
            prob *= p
            if choice is not None:
                claimed.add(choice)
        d = len(claimed)
        out[d] = out.get(d, F(0)) + prob
    return out


def dist_partial_arbitration(m, k, a):
    """a of m dispatchers join the arbitration protocol (distinct jobs,
    avoiding the outsiders' job); the m-a outsiders all claim the same
    top job.  a=m is full arbitration, a=0 is identical greedy."""
    if k == 0:
        return {0: F(1)}
    if a >= m:
        return {min(m, k): F(1)}
    return {min(k, a + 1): F(1)}


def dist_fallback(m, k, retries):
    """Identical ranked lists; losers re-pick the next job up to
    `retries` extra rounds inside the tick.  Each round grants at
    most one new distinct job."""
    if k == 0:
        return {0: F(1)}
    return {min(k, m, retries + 1): F(1)}


def expected_makespan(m, n, dist_fn):
    """Exact expected ticks to clear n unit jobs under a policy whose
    distinct-claim distribution given k remaining is dist_fn(m, k).
    Returns None if the policy can stall forever (P(d=0)=1)."""
    E = [F(0)] * (n + 1)
    for k in range(1, n + 1):
        dist = dist_fn(m, k)
        p0 = dist.get(0, F(0))
        if p0 == 1:
            return None
        acc = F(1)
        for d, p in dist.items():
            if d > 0:
                acc += p * E[k - d]
        E[k] = acc / (1 - p0)
    return E[n]


def expected_distinct(dist):
    return sum(F(d) * p for d, p in dist.items())


# ---------------------------------------------------------------- ordering
def list_schedule_sum_completion(order, sizes, m):
    """Sum of completion times when jobs are list-scheduled in `order`
    onto m identical machines (arbitration assigns distinct jobs)."""
    loads = [0] * m
    total = 0
    for job in order:
        i = min(range(m), key=lambda j: loads[j])
        loads[i] += sizes[job]
        total += loads[i]
    return total


def sequential_sum_completion(order, sizes):
    """Sum of completion times when only one job runs at a time
    (identical dispatchers colliding on the same job)."""
    t = total = 0
    for job in order:
        t += sizes[job]
        total += t
    return total


def ordering_census(n=5, size_values=(1, 2, 3), m=2):
    """Census over all size tuples.  Policies:
    identical-SJF (collision, one at a time, shortest first),
    arbitration-SJF / -FIFO / -LJF (list scheduling), optimal order."""
    policies = ["identical_sjf", "arb_sjf", "arb_fifo", "arb_ljf", "optimal"]
    totals = {p: F(0) for p in policies}
    wins = {p: 0 for p in policies}          # ties with optimal included
    count = 0
    sjf_destroyed = 0                        # identical-SJF worse than arb-FIFO
    for sizes in product(size_values, repeat=n):
        count += 1
        jobs = list(range(n))
        sjf = sorted(jobs, key=lambda j: (sizes[j], j))
        ljf = sorted(jobs, key=lambda j: (-sizes[j], j))
        scores = {
            "identical_sjf": sequential_sum_completion(sjf, sizes),
            "arb_sjf": list_schedule_sum_completion(sjf, sizes, m),
            "arb_fifo": list_schedule_sum_completion(jobs, sizes, m),
            "arb_ljf": list_schedule_sum_completion(ljf, sizes, m),
            "optimal": min(
                list_schedule_sum_completion(list(p), sizes, m)
                for p in set(permutations(jobs))
            ),
        }
        for p in policies:
            totals[p] += scores[p]
        for p in policies:
            if scores[p] == scores["optimal"]:
                wins[p] += 1
        if scores["identical_sjf"] > scores["arb_fifo"]:
            sjf_destroyed += 1
    return {
        "count": count,
        "mean": {p: totals[p] / count for p in policies},
        "optimal_hits": wins,
        "identical_sjf_worse_than_arb_fifo": sjf_destroyed,
    }


# ------------------------------------------------------- heterogeneous routing
def greedy_pair_assignment(durations, key):
    """One round: n jobs, n clusters, durations[job][cluster].
    Sort job-cluster pairs by `key(duration, job, cluster, durations)`
    and greedily assign unassigned jobs to free clusters.
    Returns (makespan, sum of durations)."""
    n = len(durations)
    pairs = [(j, c) for j in range(n) for c in range(n)]
    pairs.sort(key=lambda jc: (key(durations[jc[0]][jc[1]], jc[0], jc[1], durations), jc))
    job_done, cluster_used, chosen = set(), set(), []
    for j, c in pairs:
        if j not in job_done and c not in cluster_used:
            job_done.add(j)
            cluster_used.add(c)
            chosen.append(durations[j][c])
    return max(chosen), sum(chosen)


def optimal_assignment(durations):
    n = len(durations)
    best = None
    for perm in permutations(range(n)):
        chosen = [durations[j][perm[j]] for j in range(n)]
        cand = (max(chosen), sum(chosen))
        if best is None or cand < best:
            best = cand
    return best


def _key_duration(d, j, c, durations):
    return F(d)


def _key_speedup(d, j, c, durations):
    # rank by how much faster this cluster is than the job's worst cluster
    return -F(max(durations[j]), d)


def _key_regret(d, j, c, durations):
    # rank by regret of losing this cluster: second-best minus this
    others = sorted(durations[j][cc] for cc in range(len(durations)) if cc != c)
    return -(others[0] - d) if others else F(0)


PAIR_KEYS = {"duration": _key_duration, "speedup": _key_speedup, "regret": _key_regret}


def routing_census(n=3, values=(1, 2, 4)):
    """Census over all n x n duration matrices.  Compare greedy
    pair-ranking rules against the optimal assignment (makespan,
    then sum)."""
    rules = list(PAIR_KEYS)
    totals = {r: [F(0), F(0)] for r in rules + ["optimal"]}
    optimal_hits = {r: 0 for r in rules}
    strict_best = {r: 0 for r in rules}
    count = 0
    for flat in product(values, repeat=n * n):
        durations = [list(flat[i * n:(i + 1) * n]) for i in range(n)]
        count += 1
        scores = {r: greedy_pair_assignment(durations, PAIR_KEYS[r]) for r in rules}
        scores["optimal"] = optimal_assignment(durations)
        for r in rules + ["optimal"]:
            totals[r][0] += scores[r][0]
            totals[r][1] += scores[r][1]
        for r in rules:
            if scores[r] == scores["optimal"]:
                optimal_hits[r] += 1
        best = min(scores[r] for r in rules)
        for r in rules:
            if scores[r] == best and sum(scores[x] == best for x in rules) == 1:
                strict_best[r] += 1
    return {
        "count": count,
        "mean_makespan": {r: totals[r][0] / count for r in totals},
        "mean_sum": {r: totals[r][1] / count for r in totals},
        "optimal_hits": optimal_hits,
        "strict_best": strict_best,
    }


# ------------------------------------------------------------ owned vs shared
def owned_shared_census(limit=8):
    """Two clusters, a and b unit jobs arrive at each.  Private:
    makespan max(a,b).  Shared + arbitration: ceil((a+b)/2).
    Shared + identical greedy collision: a+b (one job per tick)."""
    rows = []
    gain_cases = loss_cases = tie_cases = collision_worse = 0
    total_gain = F(0)
    count = 0
    for a in range(limit + 1):
        for b in range(limit + 1):
            if a == 0 and b == 0:
                continue
            count += 1
            private = max(a, b)
            shared = -(-(a + b) // 2)
            collision = a + b
            gain = private - shared
            total_gain += gain
            if gain > 0:
                gain_cases += 1
            elif gain < 0:
                loss_cases += 1
            else:
                tie_cases += 1
            if collision > private:
                collision_worse += 1
            rows.append((a, b, private, shared, collision))
    return {
        "count": count,
        "gain_cases": gain_cases,
        "loss_cases": loss_cases,
        "tie_cases": tie_cases,
        "mean_gain": total_gain / count,
        "collision_worse_than_private": collision_worse,
        "rows": rows,
    }


# ------------------------------------------------------------------- failures
def failure_makespan(n, f, mode):
    """Two dispatchers, n unit jobs.  Each attempt fails independently
    with prob f; a failed job returns next tick.
    distinct: dispatchers claim different jobs (with one job left the
    second dispatcher idles).
    duplicate: both claim the same job (completes w.p. 1-f^2).
    hybrid: distinct while >=2 jobs remain, duplicate the last job."""
    if f == 1:
        return None
    E = [F(0)] * (n + 1)
    for k in range(1, n + 1):
        if mode == "duplicate" or (mode == "hybrid" and k == 1):
            p_done = 1 - f * f
            E[k] = (1 + p_done * E[k - 1]) / p_done
        elif k == 1:  # distinct, second dispatcher idle
            p_done = 1 - f
            E[k] = (1 + p_done * E[k - 1]) / p_done
        else:
            p2 = (1 - f) ** 2
            p1 = 2 * f * (1 - f)
            p0 = f * f
            E[k] = (1 + p1 * E[k - 1] + p2 * E[k - 2]) / (1 - p0)
    return E[n]


# ------------------------------------------------------------- selfish credit
def selfish_game(v_high, v_low=F(1)):
    """Two dispatchers, two unit jobs worth v_high >= v_low credits.
    Each dispatcher claims a job; on collision a uniform winner runs
    it this tick and the loser runs the remaining job next tick.
    Utility = credits earned.  Social cost = sum of completion times
    (2 if split, 3 if collided).  Returns utilities per profile,
    pure Nash equilibria, and social costs."""
    # profile: (claim of dispatcher 0, claim of dispatcher 1), job 0=high
    values = [v_high, v_low]
    utilities = {}
    social = {}
    for c0 in (0, 1):
        for c1 in (0, 1):
            if c0 != c1:
                utilities[(c0, c1)] = (values[c0], values[c1])
                social[(c0, c1)] = 2
            else:
                other = 1 - c0
                # winner (prob 1/2) earns claimed job, loser earns other
                u = (values[c0] + values[other]) / 2
                utilities[(c0, c1)] = (u, u)
                social[(c0, c1)] = 3
    nash = []
    for profile, (u0, u1) in utilities.items():
        dev0 = utilities[(1 - profile[0], profile[1])][0]
        dev1 = utilities[(profile[0], 1 - profile[1])][1]
        if u0 >= dev0 and u1 >= dev1:
            nash.append(profile)
    return {"utilities": utilities, "social_cost": social, "nash": sorted(nash)}


# ---------------------------------------------------------------------- queue
def service_rate(m, k, policy):
    """Completion rate with k jobs present = expected distinct claims:
    identical min(k,1); arbitration min(k,m);
    random k*(1-(1-1/k)^m), which tends to m as k grows."""
    if k == 0:
        return F(0)
    if policy == "identical":
        return F(min(k, 1))
    if policy == "arbitration":
        return F(min(k, m))
    if policy == "random":
        return k * (1 - F(k - 1, k) ** m)
    raise ValueError(policy)


def queue_mean_turnaround(m, lam, policy, capacity=16):
    """Finite-buffer birth-death queue: Poisson arrivals rate lam,
    unit exponential jobs, m dispatchers, buffer `capacity` (arrivals
    finding a full buffer are lost).  Exact stationary distribution;
    mean turnaround of admitted jobs by Little's law with the
    effective arrival rate lam*(1-pi_capacity).  Returns
    (mean_turnaround, loss_probability)."""
    w = [F(1)]
    for k in range(1, capacity + 1):
        w.append(w[-1] * lam / service_rate(m, k, policy))
    total = sum(w)
    pi = [x / total for x in w]
    mean_n = sum(F(k) * pi[k] for k in range(capacity + 1))
    lam_eff = lam * (1 - pi[capacity])
    return mean_n / lam_eff, pi[capacity]


def collision_fee_threshold(v_high, v_low=F(1)):
    """Fee charged to each dispatcher in a collision that makes the
    split profiles Nash in selfish_game: deviating from a split to
    chase the high job gains (v_high-v_low)/2 in expectation, so any
    fee above half the value gap deters it."""
    return (v_high - v_low) / 2


# ------------------------------------------------------- resolver speed/fair
def resolver_expected_duration(speeds, rule):
    """All dispatchers claim the same job; winner runs it, duration
    1/speed.  Rules: fixed priority (dispatcher 0 first), fastest,
    uniform random winner, round-robin (average over a full cycle)."""
    if rule == "priority":
        return F(1, speeds[0])
    if rule == "fastest":
        return F(1, max(speeds))
    if rule == "random":
        return sum(F(1, s) for s in speeds) / len(speeds)
    if rule == "round_robin":
        return sum(F(1, s) for s in speeds) / len(speeds)
    raise ValueError(rule)
