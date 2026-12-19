from fractions import Fraction as Q
from functools import lru_cache
from itertools import permutations, product


class Instance:
    def __init__(self, pred, b, a, tip, w, kappa=1):
        self.pred = tuple(pred)
        self.b = tuple(map(Q, b))
        self.a = tuple(map(Q, a))
        self.tip = tuple(tip)
        self.w = tuple(map(Q, w))
        self.M, self.N = len(self.b), len(self.a)
        self.kappa = kappa
        assert self.N >= 1 and isinstance(kappa, int) and kappa >= 1
        assert len(self.pred) == self.M
        assert len(self.tip) == len(self.w) == self.N
        assert all(x > 0 for x in self.a + self.b)
        assert all(0 <= self.w[n] <= self.a[n] for n in range(self.N))
        assert all(-1 <= m < self.M for m in self.tip)
        assert all(
            self.w[n] == 0
            for n in range(self.N)
            if self.tip[n] == -1
        )
        used = [m for m in self.tip if m >= 0]
        assert len(used) == len(set(used))
        self.full = (1 << self.M) - 1
        assert all(
            isinstance(p, int) and 0 <= p <= self.full
            for p in self.pred
        )

        # Transitive prerequisite masks; self-reachability detects cycles.
        anc = list(self.pred)
        for _ in range(self.M):
            for m in range(self.M):
                expanded = anc[m]
                for u in range(self.M):
                    if anc[m] & (1 << u):
                        expanded |= anc[u]
                anc[m] = expanded
        assert all(not (anc[m] & (1 << m)) for m in range(self.M))
        self.P = tuple(anc[m] | (1 << m) for m in range(self.M))
        self.ideal = tuple(
            all(
                not (S & (1 << m)) or (self.P[m] & ~S) == 0
                for m in range(self.M)
            )
            for S in range(1 << self.M)
        )
        self.bc = tuple(
            sum((self.b[m] for m in range(self.M) if S & (1 << m)), Q(0))
            for S in range(1 << self.M)
        )
        self.base = sum(self.a, Q(0))

    def check_order(self, pi):
        assert tuple(sorted(pi)) == tuple(range(self.N))

    def goal_cost(self, n, S):
        m = self.tip[n]
        return self.a[n] - (self.w[n] if m >= 0 and S & (1 << m) else 0)

    @lru_cache(None)
    def next_sets(self, S):
        assert self.ideal[S]
        remaining = self.full ^ S
        A = remaining
        result = []
        while True:
            T = S | A
            if A.bit_count() <= self.kappa and self.ideal[T]:
                result.append((T, self.bc[A]))
            if A == 0:
                break
            A = (A - 1) & remaining
        return tuple(result)

    def period_cost(self, pi, v=Q(1)):
        """Exact TP cost by period/held-set enumeration, with optional PV."""
        self.check_order(pi)
        v = Q(v)
        assert 0 < v <= 1
        states = {0: Q(0)}
        for i, n in enumerate(pi, 1):
            nxt = {}
            for S, value in states.items():
                for T, build_cost in self.next_sets(S):
                    candidate = value + v**i * (
                        build_cost + self.goal_cost(n, T)
                    )
                    if T not in nxt or candidate < nxt[T]:
                        nxt[T] = candidate
            states = nxt
        return min(states.values())

    def target_cost(self, pi):
        """Independent requirement-subset evaluation of equation (7)."""
        self.check_order(pi)
        goals = [n for n in range(self.N) if self.tip[n] >= 0]
        best_gain = Q(0)
        for mask in range(1 << len(goals)):
            selected = {
                goals[j] for j in range(len(goals)) if mask & (1 << j)
            }
            union = 0
            feasible = True
            for i, n in enumerate(pi, 1):
                if n in selected:
                    union |= self.P[self.tip[n]]
                if union.bit_count() > self.kappa * i:
                    feasible = False
                    break
            if feasible:
                gain = (
                    sum((self.w[n] for n in selected), Q(0))
                    - self.bc[union]
                )
                best_gain = max(best_gain, gain)
        return self.base - best_gain

    def disjoint_data(self):
        data, union = {}, 0
        for n, m in enumerate(self.tip):
            if m < 0:
                continue
            P = self.P[m]
            assert union & P == 0
            union |= P
            data[n] = (P.bit_count(), self.w[n] - self.bc[P])
        return data

    def disjoint_fixed(self, pi):
        self.check_order(pi)
        data = self.disjoint_data()
        values = {0: Q(0)}
        for i, n in enumerate(pi, 1):
            if n not in data:
                continue
            size, gain = data[n]
            nxt = dict(values)
            for t, value in values.items():
                u = t + size
                if u <= self.kappa * i:
                    candidate = value + gain
                    if u not in nxt or candidate > nxt[u]:
                        nxt[u] = candidate
            values = nxt
        return self.base - max(values.values())

    def disjoint_free(self):
        data = self.disjoint_data()
        budget = min(
            sum(s for s, _ in data.values()), self.kappa * self.N
        )
        values = {0: Q(0)}
        for size, gain in data.values():
            nxt = dict(values)
            for t, value in values.items():
                u = t + size
                if u <= budget:
                    candidate = value + gain
                    if u not in nxt or candidate > nxt[u]:
                        nxt[u] = candidate
            values = nxt
        return self.base - max(values.values())

    def liquidity_threshold(self, pi, inflows=None):
        """Returns R(i, S); i=0 corresponds to the first unexecuted goal."""
        self.check_order(pi)
        y = (
            tuple(map(Q, inflows))
            if inflows is not None
            else (Q(0),) * self.N
        )
        assert len(y) == self.N and all(x >= 0 for x in y)

        @lru_cache(None)
        def R(i, S):
            assert self.ideal[S]
            if i == self.N:
                return Q(0)
            n = pi[i]
            return min(
                build_cost
                + self.goal_cost(n, T)
                + max(Q(0), R(i + 1, T) - y[n])
                for T, build_cost in self.next_sets(S)
            )

        return R

    def forward_liquidity(
        self, pi, X0, inflows=None, sigma=0, steps=None
    ):
        """Independent forward enumeration; retains max stock X per ideal S."""
        self.check_order(pi)
        y = (
            tuple(map(Q, inflows))
            if inflows is not None
            else (Q(0),) * self.N
        )
        assert len(y) == self.N and all(x >= 0 for x in y)
        X0, sigma = Q(X0), Q(sigma)
        assert sigma >= 0
        steps = self.N if steps is None else steps
        assert 0 <= steps <= self.N
        states = {0: X0} if X0 > sigma else {}
        for n in pi[:steps]:
            nxt = {}
            for S, X in states.items():
                for T, build_cost in self.next_sets(S):
                    chi = build_cost + self.goal_cost(n, T)
                    if X - chi > sigma:
                        candidate = X - chi + y[n]
                        if T not in nxt or candidate > nxt[T]:
                            nxt[T] = candidate
            states = nxt
        return states

    def latest_target_cost(self, pi, v):
        """Equation (29) specialized to one enabler per goal; exponential."""
        self.check_order(pi)
        v = Q(v)
        assert 0 < v < 1
        q = {n: i for i, n in enumerate(pi, 1)}
        goals = [n for n in range(self.N) if self.tip[n] >= 0]
        pv_base = sum((v**q[n] * self.a[n] for n in range(self.N)), Q(0))
        best = pv_base
        for mask in range(1 << len(goals)):
            selected = [
                goals[j] for j in range(len(goals)) if mask & (1 << j)
            ]
            union = 0
            theta = [self.N] * self.M
            for n in selected:
                P = self.P[self.tip[n]]
                union |= P
                for m in range(self.M):
                    if P & (1 << m):
                        theta[m] = min(theta[m], q[n])
            tasks = [m for m in range(self.M) if union & (1 << m)]
            saving = sum((v**q[n] * self.w[n] for n in selected), Q(0))
            for rho in permutations(tasks):
                seen, topological = 0, True
                for m in rho:
                    if (self.P[m] ^ (1 << m)) & ~seen:
                        topological = False
                        break
                    seen |= 1 << m
                if not topological:
                    continue
                L = len(rho)
                times = [self.N] * L
                for r in range(L - 1, -1, -1):
                    bounds = [self.N, theta[rho[r]]]
                    if r + 1 < L:
                        bounds.append(times[r + 1])
                    if r + self.kappa < L:
                        bounds.append(times[r + self.kappa] - 1)
                    times[r] = min(bounds)
                if L and times[0] < 1:
                    continue
                build_pv = sum(
                    (self.b[m] * v**times[r] for r, m in enumerate(rho)),
                    Q(0),
                )
                best = min(best, pv_base - saving + build_pv)
        return best
def two_closure_probabilities(N, s1, s2, kappa):
    assert N >= 2 and s1 >= 1 and s2 >= 1 and kappa >= 1
    assert s1 + s2 <= kappa * N
    ceildiv = lambda x: (x + kappa - 1) // kappa
    tau1, tau2, tau12 = ceildiv(s1), ceildiv(s2), ceildiv(s1 + s2)
    denominator = N * (N - 1)
    p2 = Q((N - tau12 + 1) * (N + tau12 - tau1 - tau2), denominator)
    p0 = Q((tau1 - 1) * (tau2 - 1) - (min(tau1, tau2) - 1), denominator)
    return p2, p0, 1 - p0 + p2


def self_test():
    # Sharp two-link chain example (Section 4.2): costs 24 and 26.
    chain = Instance([0, 1], [1, 8], [10, 20], [0, 1], [5, 10])
    assert chain.period_cost((0, 1)) == 24
    assert chain.period_cost((1, 0)) == 26

    # Three-goal chain with one unenabled goal: cost range 21 to 35.
    three = Instance(
        [0, 1, 2], [2, 2, 2], [7, 10, 20], [-1, 0, 2], [0, 4, 18]
    )
    costs = [three.period_cost(pi) for pi in permutations(range(3))]
    assert min(costs) == 21 and max(costs) == 35

    # Four-link chain (Section 4.2): early goal misses discount while ancestors assist.
    four = Instance([0, 1, 2, 4], [1] * 4, [10] * 4, range(4), [9] * 4)
    assert four.period_cost((2, 0, 1, 3)) == 17
    assert four.target_cost((2, 0, 1, 3)) == 17

    # Identical marginal closure sizes (1, 1, 2), distinct union statistics (Section 4.1).
    shared = Instance([0, 0, 1], [1, 1, 1], [100, 100], [0, 2], [90, 90])
    separate = Instance([0, 0, 2], [1, 1, 1], [100, 100], [0, 2], [90, 90])
    assert shared.period_cost((0, 1)) == 22
    assert separate.period_cost((0, 1)) == 111

    # Build-count state compression counterexample for liquidity (Section 8.1).
    cash = Instance([0, 0, 2], [1, 2, 1], [2, 20], [0, 2], [1, 20])
    R = cash.liquidity_threshold((0, 1))
    assert R(0, 0) == 5
    assert R(1, 1 << 0) == 20
    assert R(1, 1 << 1) == 1
    assert cash.forward_liquidity((0, 1), 6)
    assert not cash.forward_liquidity((0, 1), 5)

    # Strict pre-inflow liquidity test with zero capabilities (Section 8.1).
    inflow_case = Instance([], [], [10, 2], [-1, -1], [0, 0])
    y = [0, 20]
    assert inflow_case.liquidity_threshold((1, 0), y)(0, 0) == 2
    assert inflow_case.liquidity_threshold((0, 1), y)(0, 0) == 12
    assert inflow_case.forward_liquidity((1, 0), 5, y)
    assert not inflow_case.forward_liquidity((0, 1), 5, y)

    # Cross-check distinct formulations across all permutations of each fixture.
    for instance in (chain, three, four, shared, separate, cash):
        for pi in permutations(range(instance.N)):
            assert instance.period_cost(pi) == instance.target_cost(pi)
            zero_inflow_R = instance.liquidity_threshold(pi)(0, 0)
            assert zero_inflow_R == instance.period_cost(pi)

    # Verify disjoint fixed-order and free-order DPs against exhaustive enumeration.
    for instance in (separate, cash):
        orders = list(permutations(range(instance.N)))
        for pi in orders:
            assert instance.disjoint_fixed(pi) == instance.period_cost(pi)
        assert instance.disjoint_free() == min(
            instance.period_cost(pi) for pi in orders
        )

    # Verify backward latest discounted timing against period enumeration.
    for instance in (chain, three, shared, separate):
        for pi in permutations(range(instance.N)):
            for v in (Q(1, 2), Q(9, 10)):
                assert (
                    instance.latest_target_cost(pi, v)
                    == instance.period_cost(pi, v)
                )

    # Verify Table 3 and exhaustive two-closure probabilities (Section 6).
    assert two_closure_probabilities(8, 2, 2, 1) == (Q(5, 7), Q(0), Q(12, 7))
    assert two_closure_probabilities(8, 3, 3, 1) == (
        Q(3, 7), Q(1, 28), Q(39, 28)
    )
    assert two_closure_probabilities(8, 4, 4, 1) == (
        Q(1, 7), Q(3, 28), Q(29, 28)
    )
    for N in range(2, 8):
        for kappa in range(1, 4):
            for s1 in range(1, kappa * N):
                for s2 in range(1, kappa * N - s1 + 1):
                    both = none = 0
                    for u, v in permutations(range(1, N + 1), 2):
                        both += int(
                            (u < v and s1 <= kappa * u
                             and s1 + s2 <= kappa * v)
                            or (v < u and s2 <= kappa * v
                                and s1 + s2 <= kappa * u)
                        )
                        none += int(s1 > kappa * u and s2 > kappa * v)
                    p2, p0, _ = two_closure_probabilities(N, s1, s2, kappa)
                    assert p2 == Q(both, N * (N - 1))
                    assert p0 == Q(none, N * (N - 1))

    # Exhaustive small-DAG verification (including nonlaminar overlaps).
    for M in range(1, 4):
        edges = [(u, v) for u in range(M) for v in range(u + 1, M)]
        for edge_mask in range(1 << len(edges)):
            pred = [0] * M
            for j, (u, v) in enumerate(edges):
                if edge_mask & (1 << j):
                    pred[v] |= 1 << u
            for weights in product((0, 4, 9), repeat=M):
                for kappa in range(1, 4):
                    instance = Instance(
                        pred, range(1, M + 1), [10] * M,
                        range(M), weights, kappa
                    )
                    for pi in permutations(range(M)):
                        assert (
                            instance.period_cost(pi)
                            == instance.target_cost(pi)
                        )


if __name__ == '__main__':
    self_test()
    print('All specified assertions passed in this execution.')

# Optional checks for the revised manuscript (the original suite above is unchanged).
# Run both suites with: python3 sequencing_reference.py --extended

from functools import cache
from itertools import combinations
from random import Random


def pop(s):
    return s.bit_count()


def subs(n):
    return range(1 << n)


def extended_target_checks():
    m = 4
    n = 3
    pairs = list(combinations(range(m), 2))
    count = 0
    for edges in subs(len(pairs)):
        dep = [0] * m
        for i, (a, b) in enumerate(pairs):
            if edges >> i & 1:
                dep[b] |= 1 << a
        ideals = [
            s
            for s in subs(m)
            if all(not (s >> i & 1) or p & s == p for i, p in enumerate(dep))
        ]
        for k in (1, 2):
            for r in range(n + 1):
                for t in combinations(range(m), r):
                    bits = sum(1 << i for i in t)
                    union = min(pop(s) for s in ideals if s & bits == bits)

                    # Enumerate actual round-by-round build transitions and assign at most
                    # one still-unplaced targeted goal or a remaining dummy to each round.
                    @cache
                    def exist(i, s, b):
                        if i == n:
                            return not b
                        for z in ideals:
                            if (s & z) != s or pop(z ^ s) > k:
                                continue
                            if n - i > pop(b) and exist(i + 1, z, b):
                                return True
                            if any(
                                (z & b) & (1 << j) and exist(i + 1, z, b ^ (1 << j))
                                for j in t
                            ):
                                return True
                        return False

                    assert exist(0, 0, bits) == (union <= k * n), (dep, k, t)
                    count += 1
    return count


def extended_liquidity_checks():
    rng = Random(14)
    count = 0
    for z in range(200):
        n = rng.randrange(1, 5)
        m = rng.randrange(4)
        k = 1 + rng.randrange(3)
        sr = bool(z % 2)
        dep = [rng.randrange(1 << i) for i in range(m)]
        b = [rng.randrange(1, 5) for i in range(m)]
        a = [rng.randrange(1, 12) for j in range(n)]
        y = [rng.randrange(7) for j in range(n)]
        w = [[rng.randrange(x + 1) for x in a] for i in range(m)]

        def actions(s, j):
            for t in subs(m):
                if s & t != s or pop(t ^ s) > k:
                    continue
                if any(
                    t >> i & 1 and p & (s if sr and not (s >> i & 1) else t) != p
                    for i, p in enumerate(dep)
                ):
                    continue
                yield t, sum(b[i] for i in range(m) if (t ^ s) >> i & 1) + a[j] - max(
                    [w[i][j] for i in range(m) if t >> i & 1] + [0]
                )

        @cache
        def backward(J, s):
            if not J:
                return 0
            return min(
                c + max(0, backward(J ^ (1 << j), t) - y[j])
                for j in range(n)
                if J >> j & 1
                for t, c in actions(s, j)
            )

        def forward(x):
            states = {(0, 0): x}
            for _ in range(n):
                nxt = {}
                for (I, s), cash in states.items():
                    for j in range(n):
                        if I >> j & 1:
                            continue
                        for t, c in actions(s, j):
                            if cash > c:
                                idx = (I | (1 << j), t)
                                nxt[idx] = max(nxt.get(idx, -1), cash - c + y[j])
                states = nxt
            return max(states.values(), default=None)

        paths = []

        def visit(J, s, cumulative=0, deficit=0):
            if not J:
                paths.append((deficit, cumulative))
                return
            for j in range(n):
                if J >> j & 1:
                    for t, c in actions(s, j):
                        visit(
                            J ^ (1 << j),
                            t,
                            cumulative + c - y[j],
                            max(deficit, cumulative + c),
                        )

        full = (1 << n) - 1
        visit(full, 0)
        R = backward(full, 0)
        assert R == min(t for t, _ in paths)
        for x in {0, R, R + 1, R + 5}:
            brute = max((x - cost for need, cost in paths if x > need), default=None)
            assert forward(x) == brute
        count += 1
    return count


if __name__ == "__main__":
    import sys

    if "--extended" in sys.argv[1:]:
        print("Overlap target feasibility fixtures:", extended_target_checks())
        print(
            "Liquidity threshold and terminal stock fixtures:",
            extended_liquidity_checks(),
        )
