#!/usr/bin/env python3
"""
Courier Route & Load Planning Capstone  (Phases 1-4 code, Phase 5 = README.md)
==============================================================================
Pipeline:  Merge Sort -> 0/1 Knapsack DP -> Dijkstra -> Nearest-Neighbor TSP (+ optional 2-opt)

Python 3.10+, standard library only.

Usage:
    python courier_capstone.py            # run all phases
    python courier_capstone.py phase1     # architecture / design printout
    python courier_capstone.py phase2     # sorting + knapsack demo
    python courier_capstone.py phase3     # graph, Dijkstra, TSP demo
    python courier_capstone.py phase4     # benchmarks (N = 10, 50, 150, 300)
"""
from __future__ import annotations

import heapq
import random
import statistics
import sys
import time
from dataclasses import dataclass
from typing import Callable, Optional

# =============================================================================
# SECTION 0 - DATA MODELS
# =============================================================================
INF = float("inf")
Graph = dict[str, list[tuple[str, float]]]          # adjacency list: node -> [(neighbor, weight)]


@dataclass(frozen=True)
class Parcel:
    """A single parcel to be delivered.

    priority    : 1 = most urgent ... 5 = least urgent
    deadline_hr : hours from now until the parcel must be delivered
    value       : business value (revenue / penalty avoided)
    weight      : integer kg (integer weights are required by the DP table)
    dest        : graph node id of the customer stop, e.g. 'C3'
    """
    pid: str
    dest: str
    weight: int
    value: int
    priority: int
    deadline_hr: int


# =============================================================================
# SECTION 1 - PHASE 1: DESIGN & ARCHITECTURE
# =============================================================================
PIPELINE_DIAGRAM = r"""
   +----------------------+
   |  Raw parcel list     |   Parcel(pid, dest, weight, value, priority, deadline_hr)
   +----------+-----------+
              |
              v
   +----------------------+   key = (priority asc, deadline asc, value desc)
   | 1. MERGE SORT        |   O(n log n), stable
   +----------+-----------+
              | urgency-ordered parcels
              v
   +----------------------+   capacity = vehicle weight limit (kg)
   | 2. 0/1 KNAPSACK DP   |   O(n*W) time, table + backtracking
   +----------+-----------+
              | selected parcels -> set of customer stops
              v
   +----------------------+   graph: adjacency list, depot D0, hubs H*, customers C*
   | 3. DIJKSTRA (heapq)  |   from depot and from every stop -> distance matrix + paths
   +----------+-----------+
              | pairwise shortest distances
              v
   +----------------------+   start & end at D0
   | 4. NEAREST-NEIGHBOR  |   O(k^2) on k stops (+ optional 2-opt)
   |    TSP APPROXIMATION |
   +----------+-----------+
              v
   Final route: D0 -> ... -> D0 with leg-by-leg road paths and total distance
"""

JUSTIFICATIONS = [
    ("Merge Sort",
     "Guaranteed O(n log n) in every case (no O(n^2) worst case like naive quicksort) and "
     "STABLE, so parcels equal on the key keep their input order. Sorting by a composite key "
     "(priority, deadline, value) gives a deterministic urgency ordering."),
    ("0/1 Knapsack DP",
     "A vehicle has a hard weight limit and each parcel is either loaded or not (no splitting). "
     "Greedy by value/weight can be suboptimal for 0/1 items; DP is exact and the table allows "
     "backtracking to recover WHICH parcels were chosen."),
    ("Dijkstra",
     "City roads are a weighted graph with non-negative distances; Dijkstra with a binary heap "
     "gives O((V+E) log V) single-source shortest paths and lets us recover the actual road path."),
    ("Nearest-Neighbor TSP",
     "Exact TSP is NP-hard (O(k!) / O(k^2 2^k)). Nearest-Neighbor is a simple O(k^2) heuristic "
     "that reuses Dijkstra distances (the graph is not complete, so we need shortest-path "
     "distances between stops). 2-opt can then remove route crossings."),
]


def phase1_design() -> None:
    print_header("PHASE 1 - PROBLEM DESIGN & ARCHITECTURE")
    print("Parcel attributes : pid, dest (graph node), weight (int kg), value, "
          "priority (1=urgent..5), deadline_hr")
    print("Graph             : undirected weighted adjacency list  {node: [(neighbor, km), ...]}")
    print("Nodes             : D0 = depot, H* = road hubs, C* = customer stops")
    print("\nPipeline:")
    print(PIPELINE_DIAGRAM)
    print("Why each algorithm:")
    for name, why in JUSTIFICATIONS:
        print(f"  * {name}: {why}\n")


# =============================================================================
# SECTION 2 - PHASE 2: MERGE SORT + 0/1 KNAPSACK DP
# =============================================================================
def urgency_key(p: Parcel) -> tuple[int, int, int]:
    """Lower tuple = more urgent: priority asc, deadline asc, value desc."""
    return (p.priority, p.deadline_hr, -p.value)


def merge_sort(items: list, key: Callable = lambda x: x) -> list:
    """Stable top-down merge sort. Returns a NEW sorted list. O(n log n) time, O(n) space."""
    if len(items) <= 1:
        return list(items)
    mid = len(items) // 2
    left = merge_sort(items[:mid], key)
    right = merge_sort(items[mid:], key)
    return _merge(left, right, key)


def _merge(left: list, right: list, key: Callable) -> list:
    """Merge two sorted lists. `<=` takes from LEFT on ties => stability."""
    out: list = []
    i = j = 0
    while i < len(left) and j < len(right):
        if key(left[i]) <= key(right[j]):
            out.append(left[i]); i += 1
        else:
            out.append(right[j]); j += 1
    out.extend(left[i:])
    out.extend(right[j:])
    return out


def knapsack_dp(parcels: list[Parcel], capacity: int
                ) -> tuple[list[Parcel], int, int, list[list[int]]]:
    """Classic 0/1 knapsack with FULL table and backtracking.

    dp[i][c] = best total value using the first i parcels with capacity c.
        dp[i][c] = dp[i-1][c]                                  (skip parcel i)
                   max with dp[i-1][c - w_i] + v_i  if w_i<=c  (take parcel i)
    Returns (selected_parcels, total_weight, total_value, dp_table).
    Time O(n*W), space O(n*W).
    """
    n = len(parcels)
    dp = [[0] * (capacity + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        w, v = parcels[i - 1].weight, parcels[i - 1].value
        for c in range(capacity + 1):
            dp[i][c] = dp[i - 1][c]
            if w <= c and dp[i - 1][c - w] + v > dp[i][c]:
                dp[i][c] = dp[i - 1][c - w] + v
    # Backtrack: if the value changed between row i-1 and i, parcel i was taken.
    selected: list[Parcel] = []
    c = capacity
    for i in range(n, 0, -1):
        if dp[i][c] != dp[i - 1][c]:
            selected.append(parcels[i - 1])
            c -= parcels[i - 1].weight
    selected.reverse()
    return selected, sum(p.weight for p in selected), dp[n][capacity], dp


def knapsack_1d_value(parcels: list[Parcel], capacity: int) -> int:
    """Space-optimized knapsack (VALUE ONLY): O(W) memory instead of O(n*W).
    Iterate capacity downward so each parcel is used at most once."""
    dp = [0] * (capacity + 1)
    for p in parcels:
        for c in range(capacity, p.weight - 1, -1):
            cand = dp[c - p.weight] + p.value
            if cand > dp[c]:
                dp[c] = cand
    return dp[capacity]


def knapsack_1d_with_items(parcels: list[Parcel], capacity: int
                           ) -> tuple[list[Parcel], int]:
    """1D DP + a compact bytearray 'keep' matrix (1 byte/cell vs ~8 bytes/pointer for
    a list-of-lists of ints) so we can still backtrack. Returns (selected, value)."""
    n = len(parcels)
    dp = [0] * (capacity + 1)
    keep = [bytearray(capacity + 1) for _ in range(n)]
    for i, p in enumerate(parcels):
        row = keep[i]
        for c in range(capacity, p.weight - 1, -1):
            cand = dp[c - p.weight] + p.value
            if cand > dp[c]:
                dp[c] = cand
                row[c] = 1
    selected: list[Parcel] = []
    c = capacity
    for i in range(n - 1, -1, -1):
        if keep[i][c]:
            selected.append(parcels[i])
            c -= parcels[i].weight
    selected.reverse()
    return selected, dp[capacity]


def print_parcels(title: str, parcels: list[Parcel]) -> None:
    print(f"\n{title}")
    print(f"  {'PID':<5}{'Dest':<6}{'Wt(kg)':>7}{'Value':>7}{'Prio':>6}{'DL(h)':>7}")
    print("  " + "-" * 38)
    for p in parcels:
        print(f"  {p.pid:<5}{p.dest:<6}{p.weight:>7}{p.value:>7}{p.priority:>6}{p.deadline_hr:>7}")


def print_dp_table(parcels: list[Parcel], capacity: int, dp: list[list[int]]) -> None:
    """Readable DP table: rows = parcels considered so far, columns = capacity 0..W."""
    print("\n0/1 Knapsack DP table  (row i = first i parcels, column = capacity)")
    header = "  " + f"{'item':<10}" + "".join(f"{c:>4}" for c in range(capacity + 1))
    print(header)
    print("  " + "-" * (len(header) - 2))
    for i, row in enumerate(dp):
        label = "none" if i == 0 else f"{parcels[i-1].pid}(w{parcels[i-1].weight})"
        print("  " + f"{label:<10}" + "".join(f"{v:>4}" for v in row))


def sample_parcels() -> list[Parcel]:
    # (pid, dest, weight, value, priority, deadline_hr)
    raw = [
        ("P1", "C1", 4, 60, 1, 2), ("P2", "C2", 3, 40, 2, 4),
        ("P3", "C3", 5, 70, 1, 3), ("P4", "C4", 2, 20, 3, 6),
        ("P5", "C5", 6, 90, 2, 5), ("P6", "C6", 4, 30, 3, 8),
        ("P7", "C7", 3, 50, 1, 2), ("P8", "C8", 7, 80, 2, 6),
    ]
    return [Parcel(*r) for r in raw]


def phase2_demo() -> tuple[list[Parcel], int]:
    print_header("PHASE 2 - PACKAGE PRIORITIZATION & BOX FILLING")
    parcels = sample_parcels()
    capacity = 15
    print_parcels("Original parcel list:", parcels)
    ordered = merge_sort(parcels, key=urgency_key)
    print_parcels("After MERGE SORT (priority asc, deadline asc, value desc):", ordered)
    selected, tw, tv, dp = knapsack_dp(ordered, capacity)
    print_dp_table(ordered, capacity, dp)
    print_parcels(f"Selected parcels (capacity = {capacity} kg):", selected)
    print(f"\n  Total weight used : {tw} / {capacity} kg")
    print(f"  Total value gained: {tv}")
    # sanity: 1D version must agree
    assert knapsack_1d_value(ordered, capacity) == tv
    return selected, capacity


# =============================================================================
# SECTION 3 - PHASE 3: GRAPH, DIJKSTRA, NEAREST-NEIGHBOR TSP (+ 2-opt)
# =============================================================================
def add_edge(g: Graph, a: str, b: str, w: float) -> None:
    """Add an undirected weighted edge to the adjacency list."""
    g.setdefault(a, []).append((b, w))
    g.setdefault(b, []).append((a, w))


def build_city_graph() -> Graph:
    """Sample city: depot D0, three hubs (H1-H3) and eight customer stops (C1-C8). Weights in km."""
    g: Graph = {}
    edges = [
        ("D0", "H1", 4), ("D0", "H2", 6), ("D0", "H3", 5),
        ("H1", "H2", 3), ("H2", "H3", 4),
        ("H1", "C1", 2), ("H1", "C2", 3), ("C1", "C2", 2),
        ("H1", "C3", 5), ("H2", "C3", 2), ("C2", "C3", 4),
        ("H2", "C4", 3), ("C3", "C4", 2), ("C4", "C5", 4),
        ("H2", "C5", 4), ("H3", "C5", 3), ("C5", "C6", 3),
        ("H3", "C6", 2), ("H3", "C7", 4), ("C6", "C7", 2),
        ("C7", "C8", 3), ("H3", "C8", 5),
    ]
    for a, b, w in edges:
        add_edge(g, a, b, w)
    return g


def dijkstra(graph: Graph, source: str) -> tuple[dict[str, float], dict[str, Optional[str]]]:
    """Dijkstra with a binary heap (heapq) and lazy deletion.
    Returns (dist, prev). O((V+E) log V)."""
    dist: dict[str, float] = {v: INF for v in graph}
    prev: dict[str, Optional[str]] = {v: None for v in graph}
    dist[source] = 0.0
    heap: list[tuple[float, str]] = [(0.0, source)]
    while heap:
        d, u = heapq.heappop(heap)
        if d > dist[u]:                 # stale entry -> skip
            continue
        for v, w in graph[u]:
            nd = d + w
            if nd < dist[v]:
                dist[v] = nd
                prev[v] = u
                heapq.heappush(heap, (nd, v))
    return dist, prev


def reconstruct_path(prev: dict[str, Optional[str]], source: str, target: str) -> list[str]:
    """Walk prev[] backwards from target to source."""
    path: list[str] = []
    cur: Optional[str] = target
    while cur is not None:
        path.append(cur)
        if cur == source:
            break
        cur = prev[cur]
    path.reverse()
    return path if path and path[0] == source else []


def all_pairs_for(graph: Graph, nodes: list[str]
                  ) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, Optional[str]]]]:
    """Run Dijkstra from each node in `nodes` (only k runs, not V)."""
    dmat: dict[str, dict[str, float]] = {}
    prevs: dict[str, dict[str, Optional[str]]] = {}
    for s in nodes:
        dmat[s], prevs[s] = dijkstra(graph, s)
    return dmat, prevs


def nearest_neighbor_tsp(dmat: dict[str, dict[str, float]], depot: str, stops: list[str]
                         ) -> tuple[list[str], float]:
    """Nearest-Neighbor TSP: always go to the closest unvisited stop, then return to depot.
    Ties are broken by stop name for determinism. O(k^2)."""
    unvisited = set(stops)
    route = [depot]
    total = 0.0
    cur = depot
    while unvisited:
        nxt = min(unvisited, key=lambda s: (dmat[cur][s], s))
        total += dmat[cur][nxt]
        route.append(nxt)
        unvisited.remove(nxt)
        cur = nxt
    total += dmat[cur][depot]
    route.append(depot)
    return route, total


def route_length(route: list[str], dmat: dict[str, dict[str, float]]) -> float:
    return sum(dmat[route[i]][route[i + 1]] for i in range(len(route) - 1))


def two_opt(route: list[str], dmat: dict[str, dict[str, float]]) -> tuple[list[str], float]:
    """2-opt refinement: reverse segments while it shortens the tour. Depot stays at both ends.
    Worst case O(k^2) per pass; repeat until no improvement."""
    best = route[:]
    improved = True
    while improved:
        improved = False
        for i in range(1, len(best) - 2):
            for j in range(i + 1, len(best) - 1):
                a, b = best[i - 1], best[i]
                c, d = best[j], best[j + 1]
                delta = dmat[a][c] + dmat[b][d] - dmat[a][b] - dmat[c][d]
                if delta < -1e-9:
                    best[i:j + 1] = reversed(best[i:j + 1])
                    improved = True
    return best, route_length(best, dmat)


@dataclass
class PlanResult:
    selected: list[Parcel]
    total_weight: int
    total_value: int
    route: list[str]
    route_dist: float
    route_dist_2opt: float
    route_2opt: list[str]


def plan_route(parcels: list[Parcel], capacity: int, graph: Graph, depot: str = "D0",
               timings: Optional[dict[str, float]] = None) -> PlanResult:
    """Full pipeline. If `timings` is passed, per-stage wall time (ms) is stored in it."""
    def tick() -> float:
        return time.perf_counter()

    t0 = tick()
    ordered = merge_sort(parcels, key=urgency_key)
    t1 = tick()
    selected, tw, tv, _ = knapsack_dp(ordered, capacity)
    t2 = tick()
    stops = sorted({p.dest for p in selected})
    dmat, _ = all_pairs_for(graph, [depot] + stops)
    t3 = tick()
    route, dist = nearest_neighbor_tsp(dmat, depot, stops)
    t4 = tick()
    route2, dist2 = two_opt(route, dmat)
    t5 = tick()
    if timings is not None:
        timings.update({"sort_ms": (t1 - t0) * 1e3, "knapsack_ms": (t2 - t1) * 1e3,
                        "dijkstra_ms": (t3 - t2) * 1e3, "nn_tsp_ms": (t4 - t3) * 1e3,
                        "two_opt_ms": (t5 - t4) * 1e3})
    return PlanResult(selected, tw, tv, route, dist, dist2, route2)


def phase3_demo(selected: Optional[list[Parcel]] = None) -> None:
    print_header("PHASE 3 - ROUTE MAKER & GRAPH PROCESSING")
    graph = build_city_graph()
    print("Adjacency list (km):")
    for node in sorted(graph):
        print(f"  {node:<3} -> " + ", ".join(f"{n}({w:g})" for n, w in graph[node]))

    dist, prev = dijkstra(graph, "D0")
    print("\nDijkstra from depot D0:")
    print(f"  {'Node':<6}{'Dist':>6}   Path")
    for node in sorted(dist, key=lambda n: (dist[n], n)):
        print(f"  {node:<6}{dist[node]:>6g}   {' -> '.join(reconstruct_path(prev, 'D0', node))}")

    if selected is None:
        selected, _ = phase2_quiet()
    stops = sorted({p.dest for p in selected})
    print(f"\nStops to visit (from knapsack selection): {stops}")
    dmat, prevs = all_pairs_for(graph, ["D0"] + stops)
    route, total = nearest_neighbor_tsp(dmat, "D0", stops)
    print("\nNearest-Neighbor TSP route : " + " -> ".join(route))
    print("Leg-by-leg road paths:")
    for a, b in zip(route, route[1:]):
        path = reconstruct_path(prevs[a], a, b)
        print(f"  {a:>3} -> {b:<3} {dmat[a][b]:>5g} km   via {' -> '.join(path)}")
    print(f"TOTAL ROUTE DISTANCE (NN)  : {total:g} km")
    r2, d2 = two_opt(route, dmat)
    print(f"After 2-opt refinement     : {' -> '.join(r2)}  ({d2:g} km)")


def phase2_quiet() -> tuple[list[Parcel], int]:
    ordered = merge_sort(sample_parcels(), key=urgency_key)
    sel, _, _, _ = knapsack_dp(ordered, 15)
    return sel, 15


# =============================================================================
# SECTION 4 - PHASE 4: SYNTHETIC DATA, BENCHMARKS, SELF-CHECKS
# =============================================================================
def generate_parcels(n: int, rng: random.Random) -> list[Parcel]:
    return [Parcel(f"P{i}", f"C{i}", rng.randint(1, 20), rng.randint(10, 500),
                   rng.randint(1, 5), rng.randint(1, 24)) for i in range(1, n + 1)]


def generate_graph(n_customers: int, rng: random.Random) -> Graph:
    """Connected random graph: depot + hubs chain, each customer hangs off a hub,
    plus ~n extra customer-customer roads to make shortest paths non-trivial."""
    g: Graph = {"D0": []}
    n_hubs = max(2, n_customers // 10)
    hubs = [f"H{i}" for i in range(1, n_hubs + 1)]
    prev_hub = "D0"
    for h in hubs:
        add_edge(g, prev_hub, h, rng.randint(2, 9))
        prev_hub = h
    for _ in range(n_hubs):                                   # extra hub shortcuts
        a, b = rng.sample(hubs, 2) if n_hubs >= 2 else (hubs[0], "D0")
        add_edge(g, a, b, rng.randint(3, 12))
    customers = [f"C{i}" for i in range(1, n_customers + 1)]
    for c in customers:
        add_edge(g, rng.choice(hubs), c, rng.randint(1, 8))
    for _ in range(n_customers):
        a, b = rng.sample(customers, 2) if n_customers >= 2 else (customers[0], "D0")
        add_edge(g, a, b, rng.randint(1, 10))
    return g


def self_checks() -> None:
    """Correctness checks against brute force / built-ins (used ONLY for verification)."""
    rng = random.Random(7)
    for _ in range(50):
        items = [rng.randint(0, 20) for _ in range(rng.randint(0, 40))]
        assert merge_sort(items) == sorted(items)
    pairs = [(1, "a"), (0, "b"), (1, "c"), (0, "d")]          # stability test
    assert merge_sort(pairs, key=lambda t: t[0]) == [(0, "b"), (0, "d"), (1, "a"), (1, "c")]
    for _ in range(30):
        ps = generate_parcels(rng.randint(1, 10), rng)
        cap = rng.randint(5, 60)
        best = 0
        for mask in range(1 << len(ps)):                      # brute force 2^n
            w = sum(p.weight for i, p in enumerate(ps) if mask >> i & 1)
            if w <= cap:
                best = max(best, sum(p.value for i, p in enumerate(ps) if mask >> i & 1))
        assert knapsack_dp(ps, cap)[2] == best == knapsack_1d_value(ps, cap)
        assert sum(p.value for p in knapsack_1d_with_items(ps, cap)[0]) == best
    print("  self-checks passed (merge sort, stability, knapsack vs brute force)")


def benchmark(sizes: tuple[int, ...] = (10, 50, 150, 300), repeats: int = 3,
              seed: int = 42) -> list[dict]:
    """Time every stage for each N (median of `repeats` runs). Capacity = 40% of total weight."""
    rows: list[dict] = []
    for n in sizes:
        rng = random.Random(seed + n)
        parcels = generate_parcels(n, rng)
        graph = generate_graph(n, rng)
        capacity = int(0.4 * sum(p.weight for p in parcels))
        runs: list[dict[str, float]] = []
        result = None
        for _ in range(repeats):
            t: dict[str, float] = {}
            result = plan_route(parcels, capacity, graph, "D0", timings=t)
            # extra: space-optimized knapsack timing
            ordered = merge_sort(parcels, key=urgency_key)
            s = time.perf_counter()
            knapsack_1d_value(ordered, capacity)
            t["knapsack_1d_ms"] = (time.perf_counter() - s) * 1e3
            runs.append(t)
        row: dict = {"N": n, "capacity": capacity, "stops": len({p.dest for p in result.selected})}
        for k in runs[0]:
            row[k] = statistics.median(r[k] for r in runs)
        row["nn_km"], row["2opt_km"] = result.route_dist, result.route_dist_2opt
        rows.append(row)
    return rows


def print_benchmark(rows: list[dict]) -> None:
    cols = ["sort_ms", "knapsack_ms", "knapsack_1d_ms", "dijkstra_ms", "nn_tsp_ms", "two_opt_ms"]
    print(f"\n  {'N':>5}{'W':>6}{'stops':>6}" + "".join(f"{c:>16}" for c in cols)
          + f"{'NN km':>9}{'2opt km':>9}")
    print("  " + "-" * (17 + 16 * len(cols) + 18))
    for r in rows:
        print(f"  {r['N']:>5}{r['capacity']:>6}{r['stops']:>6}"
              + "".join(f"{r[c]:>16.3f}" for c in cols)
              + f"{r['nn_km']:>9.1f}{r['2opt_km']:>9.1f}")


BOTTLENECKS = """
Bottleneck analysis
  * Knapsack DP and the repeated Dijkstra runs dominate at large N.
    - Knapsack is O(n*W); W grows with n (capacity ~ 40% of total weight), so it behaves ~O(n^2).
      Its (n+1) x (W+1) table of Python ints also dominates memory.
    - Dijkstra runs once per stop (k+1 runs): O(k (V+E) log V), also ~quadratic as k grows with N.
  * Merge Sort (O(n log n)) is negligible. Nearest-Neighbor is O(k^2) - small vs. the rest.

Optimizations implemented
  1. 1D space-optimized knapsack: O(W) memory for value (knapsack_1d_value); a bytearray 'keep'
     matrix (knapsack_1d_with_items) keeps backtracking at ~1 byte/cell. Also faster (no 2D indexing).
  2. 2-opt refinement on the Nearest-Neighbor tour: shortens the route at O(k^2) per pass.
Further ideas: divide weights by their GCD to shrink W; stop Dijkstra early when all stops are
settled; use Or-opt / Christofides; Hirschberg-style reconstruction for O(W) memory with items.
"""


def phase4_demo() -> list[dict]:
    print_header("PHASE 4 - PERFORMANCE TESTING & OPTIMIZATION")
    self_checks()
    rows = benchmark()
    print_benchmark(rows)
    print(BOTTLENECKS)
    return rows


# =============================================================================
# SECTION 5 - HELPERS & MAIN
# =============================================================================
def print_header(title: str) -> None:
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


def main(argv: list[str]) -> None:
    which = argv[1].lower() if len(argv) > 1 else "all"
    if which in ("phase1", "all"):
        phase1_design()
    selected = None
    if which in ("phase2", "all"):
        selected, _ = phase2_demo()
    if which in ("phase3", "all"):
        phase3_demo(selected)
    if which in ("phase4", "all"):
        phase4_demo()
    if which not in ("phase1", "phase2", "phase3", "phase4", "all"):
        print(__doc__)


if __name__ == "__main__":
    main(sys.argv)
