"""
verify_free_order.py

Independent finite-instance verification of:

1. Unit-throughput horizon-capacity characterization.
2. Disjoint-closure characterization at arbitrary throughput.
3. General ordered-prefix characterization.
4. Subset dynamic programming for free-order feasibility.
5. Shared-prerequisite counterexamples.

Python 3.10+
Standard library only.

This is a verification supplement, not a scalability benchmark.
"""

from functools import lru_cache
from itertools import combinations, permutations
from random import Random
import argparse
import platform


# ============================================================
# Basic utilities
# ============================================================

def bits(mask):
    """Yield indices of set bits."""
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


def bitset(elements):
    result = 0
    for element in elements:
        result |= 1 << element
    return result


def union_of_masks(masks):
    result = 0
    for mask in masks:
        result |= mask
    return result


def require(condition, message):
    if not condition:
        raise AssertionError(message)


# ============================================================
# Prerequisite closures
# ============================================================

def compute_closures(parents):
    """
    Compute transitive prerequisite closures.

    parents[m] is the bitmask of direct prerequisites
    of capability m.
    """

    parents = tuple(parents)
    active = set()

    @lru_cache(None)
    def closure(m):
        if m in active:
            raise ValueError("The prerequisite graph contains a cycle.")

        active.add(m)

        result = 1 << m

        for p in bits(parents[m]):
            result |= closure(p)

        active.remove(m)
        return result

    return tuple(
        closure(m) for m in range(len(parents))
    )


# ============================================================
# Independent technological action enumeration
# ============================================================

def technological_actions(parents, kappa):
    """
    Generate TP actions directly from prerequisite edges.

    This procedure does not use the horizon-capacity theorem,
    the prefix-union characterization, or the subset DP.
    """

    parents = tuple(parents)
    M = len(parents)

    @lru_cache(None)
    def actions(held):

        outcomes = {held}
        visited = set()

        stack = [(held, 0)]

        while stack:
            current, used = stack.pop()

            if (current, used) in visited:
                continue

            visited.add((current, used))
            outcomes.add(current)

            if used == kappa:
                continue

            for m in range(M):

                bit = 1 << m

                if current & bit:
                    continue

                if parents[m] & ~current:
                    continue

                stack.append(
                    (current | bit, used + 1)
                )

        return tuple(sorted(outcomes))

    return actions


# ============================================================
# Method 1: Explicit period enumeration
# ============================================================

def explicit_free_order_feasible(
    parents,
    tips,
    N,
    kappa
):
    """
    Determine whether selected tips can all be held by
    their corresponding execution positions.

    The remaining N-len(tips) goals are unselected goals.

    This is an independent state-space enumeration based
    on direct technological actions.
    """

    parents = tuple(parents)
    tips = tuple(tips)

    if kappa < 1 or N < 1:
        raise ValueError("Invalid horizon or throughput.")

    if len(tips) > N:
        return False

    if len(set(tips)) != len(tips):
        raise ValueError("Selected enabling tips must be distinct.")

    if any(t < 0 or t >= len(parents) for t in tips):
        raise ValueError("Invalid enabling tip.")

    actions = technological_actions(
        parents, kappa
    )

    selected = bitset(tips)

    @lru_cache(None)
    def search(period, held, remaining_tips):

        if period == N:
            return remaining_tips == 0

        remaining_periods = N - period

        if remaining_tips.bit_count() > remaining_periods:
            return False

        for new_held in actions(held):

            # Execute an unselected mandatory goal.
            if remaining_periods > remaining_tips.bit_count():

                if search(
                    period + 1,
                    new_held,
                    remaining_tips
                ):
                    return True

            # Execute a selected goal only if its tip
            # has actually been acquired.
            available = remaining_tips & new_held

            for tip in bits(available):

                if search(
                    period + 1,
                    new_held,
                    remaining_tips ^ (1 << tip)
                ):
                    return True

        return False

    return search(
        0,
        0,
        selected
    )


# ============================================================
# Method 2: Horizon-capacity relaxation
# ============================================================

def horizon_capacity_test(
    closures,
    N,
    kappa
):
    """
    Necessary in general.

    Sufficient for:
    - distinct tips at unit throughput;
    - pairwise disjoint closures at arbitrary throughput.
    """

    union = union_of_masks(closures)

    return union.bit_count() <= kappa * N


def pairwise_disjoint(closures):

    used = 0

    for closure in closures:

        if used & closure:
            return False

        used |= closure

    return True


# ============================================================
# Method 3: General ordered-union characterization
# ============================================================

def ordered_prefix_feasible(
    closures,
    N,
    kappa
):
    """
    Enumerate every ordering of selected targets and
    test the general ordered-union characterization.
    """

    closures = tuple(closures)

    r = len(closures)

    if r > N:
        return False

    for order in permutations(range(r)):

        union = 0
        valid = True

        for j, k in enumerate(order, start=1):

            union |= closures[k]

            deadline = N - r + j

            if union.bit_count() > kappa * deadline:
                valid = False
                break

        if valid:
            return True

    return False


# ============================================================
# Method 4: Subset dynamic programming
# ============================================================

def subset_dp_feasible(
    closures,
    N,
    kappa
):
    """
    F(S) = capacity(S) AND
           OR_{k in S} F(S without k).
    """

    closures = tuple(closures)

    r = len(closures)

    if r > N:
        return False

    number_of_subsets = 1 << r

    unions = [0] * number_of_subsets
    feasible = [False] * number_of_subsets

    feasible[0] = True

    for S in range(1, number_of_subsets):

        low_bit = S & -S
        k = low_bit.bit_length() - 1

        smaller = S ^ low_bit

        unions[S] = (
            unions[smaller] | closures[k]
        )

        deadline = N - r + S.bit_count()

        if unions[S].bit_count() > kappa * deadline:
            continue

        for j in bits(S):

            if feasible[S ^ (1 << j)]:
                feasible[S] = True
                break

    return feasible[-1]


# ============================================================
# Direct cost optimization independent of target selection
# ============================================================

def explicit_minimum_cost(
    parents,
    goal_tips,
    base_costs,
    discount_values,
    build_costs,
    kappa
):
    """
    Exhaustive state-space minimization of actual cost
    over all goal orders and legal TP build actions.

    All quantities may be integers or fractions.Fraction.
    """

    parents = tuple(parents)
    goal_tips = tuple(goal_tips)
    base_costs = tuple(base_costs)
    discount_values = tuple(discount_values)
    build_costs = tuple(build_costs)

    N = len(goal_tips)

    if len(base_costs) != N:
        raise ValueError("Invalid base-cost data.")

    if len(discount_values) != N:
        raise ValueError("Invalid discount data.")

    if len(build_costs) != len(parents):
        raise ValueError("Invalid build-cost data.")

    actions = technological_actions(
        parents,
        kappa
    )

    @lru_cache(None)
    def total_build_cost(mask):

        return sum(
            build_costs[m]
            for m in bits(mask)
        )

    @lru_cache(None)
    def solve(remaining_goals, held):

        if remaining_goals == 0:
            return 0

        best = None

        for new_held in actions(held):

            newly_built = new_held & ~held

            acquisition_cost = total_build_cost(
                newly_built
            )

            for n in bits(remaining_goals):

                execution_cost = base_costs[n]
                tip = goal_tips[n]

                if (
                    tip is not None
                    and new_held & (1 << tip)
                ):
                    execution_cost -= discount_values[n]

                candidate = (
                    acquisition_cost
                    + execution_cost
                    + solve(
                        remaining_goals ^ (1 << n),
                        new_held
                    )
                )

                if best is None or candidate < best:
                    best = candidate

        return best

    return solve(
        (1 << N) - 1,
        0
    )


# ============================================================
# Counterexample regression test
# ============================================================

def test_numerical_counterexample():

    # Capability labels:
    # 0 = x
    # 1 = y
    # 2 = c1
    # 3 = c2

    parents = (
        0,
        0,
        (1 << 0) | (1 << 1),
        (1 << 0) | (1 << 1)
    )

    tips = (2, 3)

    N = 2
    kappa = 2

    all_closures = compute_closures(
        parents
    )

    closures = tuple(
        all_closures[t]
        for t in tips
    )

    horizon = horizon_capacity_test(
        closures,
        N,
        kappa
    )

    exact = explicit_free_order_feasible(
        parents,
        tips,
        N,
        kappa
    )

    ordered = ordered_prefix_feasible(
        closures,
        N,
        kappa
    )

    dynamic = subset_dp_feasible(
        closures,
        N,
        kappa
    )

    optimal_cost = explicit_minimum_cost(
        parents=parents,
        goal_tips=tips,
        base_costs=(10, 10),
        discount_values=(10, 10),
        build_costs=(1, 1, 1, 1),
        kappa=kappa
    )

    require(
        horizon is True,
        "The horizon-capacity test should accept."
    )

    require(
        exact is False,
        "Joint feasibility should be false."
    )

    require(
        ordered is False,
        "The ordered-prefix test should reject."
    )

    require(
        dynamic is False,
        "The subset DP should reject."
    )

    require(
        optimal_cost == 13,
        f"Expected cost 13, obtained {optimal_cost}."
    )

    print("Numerical counterexample")
    print("------------------------")
    print("Horizon-capacity test:", horizon)
    print("Explicit feasibility:", exact)
    print("Ordered-prefix test:", ordered)
    print("Subset DP:", dynamic)
    print("Optimal actual cost:", optimal_cost)
    print("Regression test: PASS")
    print()


# ============================================================
# General counterexample family
# ============================================================

def test_counterexample_family(
    maximum_kappa=5
):

    tested = 0

    for kappa in range(2, maximum_kappa + 1):

        root_count = 2 * kappa - 2

        roots = (1 << root_count) - 1

        parents = (
            tuple(0 for _ in range(root_count))
            + (roots, roots)
        )

        tips = (
            root_count,
            root_count + 1
        )

        all_closures = compute_closures(
            parents
        )

        closures = tuple(
            all_closures[t]
            for t in tips
        )

        N = 2

        require(
            horizon_capacity_test(
                closures, N, kappa
            ),
            f"Horizon test failed at kappa={kappa}."
        )

        require(
            not explicit_free_order_feasible(
                parents, tips, N, kappa
            ),
            f"Unexpected feasibility at kappa={kappa}."
        )

        require(
            not ordered_prefix_feasible(
                closures, N, kappa
            ),
            f"Ordered-prefix error at kappa={kappa}."
        )

        require(
            not subset_dp_feasible(
                closures, N, kappa
            ),
            f"Subset-DP error at kappa={kappa}."
        )

        tested += 1

    print(
        "Shared-root counterexample family:",
        tested,
        "instances passed."
    )


# ============================================================
# Generic cross-check
# ============================================================

def verify_instance(
    parents,
    tips,
    N,
    kappa
):

    all_closures = compute_closures(
        parents
    )

    closures = tuple(
        all_closures[t]
        for t in tips
    )

    explicit = explicit_free_order_feasible(
        parents,
        tips,
        N,
        kappa
    )

    horizon = horizon_capacity_test(
        closures,
        N,
        kappa
    )

    ordered = ordered_prefix_feasible(
        closures,
        N,
        kappa
    )

    dynamic = subset_dp_feasible(
        closures,
        N,
        kappa
    )

    description = (
        f"parents={parents}, "
        f"tips={tips}, "
        f"N={N}, "
        f"kappa={kappa}"
    )

    # The general characterization must always agree
    # with explicit period enumeration.

    require(
        explicit == ordered,
        "Ordered-prefix disagreement: " + description
    )

    require(
        explicit == dynamic,
        "Subset-DP disagreement: " + description
    )

    # Horizon capacity is always necessary.

    require(
        not explicit or horizon,
        "Necessary horizon condition failed: "
        + description
    )

    # Corrected Theorem 6.

    if kappa == 1:

        require(
            explicit == horizon,
            "Unit-throughput theorem failed: "
            + description
        )

    # Lemma 10.

    if pairwise_disjoint(closures):

        require(
            explicit == horizon,
            "Disjoint-closure theorem failed: "
            + description
        )

    return {
        "feasible": explicit,
        "horizon": horizon,
        "disjoint": pairwise_disjoint(closures),
        "unit": kappa == 1,
        "strict_relaxation": horizon and not explicit
    }


# ============================================================
# Exhaustive small-DAG enumeration
# ============================================================

def enumerate_ordered_dags(M):
    """
    Enumerate all DAGs compatible with the vertex order
    0,1,...,M-1.

    Every candidate edge has the form i -> j with i < j.
    """

    edges = [
        (i, j)
        for i in range(M)
        for j in range(i + 1, M)
    ]

    for graph_mask in range(1 << len(edges)):

        parents = [0] * M

        for index, (u, v) in enumerate(edges):

            if graph_mask & (1 << index):
                parents[v] |= 1 << u

        yield tuple(parents)


def exhaustive_small_instances(
    max_capabilities=4
):

    counts = {
        "total": 0,
        "unit": 0,
        "disjoint": 0,
        "overlap": 0,
        "strict_relaxations": 0
    }

    for M in range(1, max_capabilities + 1):

        for parents in enumerate_ordered_dags(M):

            for r in range(1, min(M, 3) + 1):

                for tips in combinations(range(M), r):

                    for N in (r, r + 1):

                        for kappa in (1, 2, 3):

                            result = verify_instance(
                                parents,
                                tips,
                                N,
                                kappa
                            )

                            counts["total"] += 1

                            if result["unit"]:
                                counts["unit"] += 1

                            if result["disjoint"]:
                                counts["disjoint"] += 1
                            else:
                                counts["overlap"] += 1

                            if result["strict_relaxation"]:
                                counts["strict_relaxations"] += 1

    print()
    print("Exhaustive small-DAG verification")
    print("---------------------------------")

    for name, value in counts.items():
        print(f"{name}: {value}")

    require(
        counts["total"] > 0,
        "No instances were tested."
    )

    if max_capabilities >= 4:

        require(
            counts["strict_relaxations"] > 0,
            "No strict horizon relaxation was detected."
        )

    return counts


# ============================================================
# Deterministic random-instance tests
# ============================================================

def randomized_instances(
    count=500,
    seed=202603
):

    rng = Random(seed)

    strict_relaxations = 0

    for _ in range(count):

        M = rng.randint(1, 6)

        parents = [0] * M

        for v in range(M):

            for u in range(v):

                if rng.random() < 0.35:
                    parents[v] |= 1 << u

        r = rng.randint(0, min(4, M))

        tips = tuple(
            rng.sample(range(M), r)
        )

        N = rng.randint(
            max(1, r),
            max(1, r) + 2
        )

        kappa = rng.randint(1, 3)

        result = verify_instance(
            tuple(parents),
            tips,
            N,
            kappa
        )

        if result["strict_relaxation"]:
            strict_relaxations += 1

    print()
    print("Deterministic random verification")
    print("---------------------------------")
    print("Seed:", seed)
    print("Instances:", count)
    print(
        "Strict horizon relaxations:",
        strict_relaxations
    )


# ============================================================
# Empty-instance boundary checks
# ============================================================

def boundary_tests():

    require(
        explicit_free_order_feasible(
            parents=(),
            tips=(),
            N=1,
            kappa=1
        ),
        "Empty capability instance failed."
    )

    require(
        subset_dp_feasible(
            closures=(),
            N=3,
            kappa=2
        ),
        "Empty target subset failed."
    )

    require(
        ordered_prefix_feasible(
            closures=(),
            N=3,
            kappa=2
        ),
        "Empty ordering failed."
    )

    require(
        horizon_capacity_test(
            closures=(),
            N=1,
            kappa=1
        ),
        "Empty horizon test failed."
    )

    print("Boundary tests: PASS")


# ============================================================
# Main entry point
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Independent verification of free-order "
            "prerequisite acquisition results."
        )
    )

    parser.add_argument(
        "--extended",
        action="store_true",
        help="Run additional deterministic random tests."
    )

    parser.add_argument(
        "--random-count",
        type=int,
        default=500,
        help="Number of random instances."
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=202603,
        help="Deterministic random seed."
    )

    args = parser.parse_args()

    print("Python:", platform.python_version())
    print()

    boundary_tests()

    print()

    test_numerical_counterexample()

    test_counterexample_family()

    exhaustive_small_instances(
        max_capabilities=4
    )

    if args.extended:

        randomized_instances(
            count=args.random_count,
            seed=args.seed
        )

    print()
    print("All executed verification checks passed.")


if __name__ == "__main__":
    main()