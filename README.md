# Courier Route & Load Planning Capstone

**Student:** <Your Name> | **Roll No.:** <Your Roll No.> | **Course/Section:** <Course, Section>
**Language:** Python 3.10+ (standard library only; `matplotlib` optional for the chart)

A courier planning pipeline implemented **from scratch** (no built-in sort, no solver libraries):

```
Parcels -> Merge Sort -> 0/1 Knapsack DP -> Dijkstra (heapq) -> Nearest-Neighbor TSP (+2-opt) -> Route
```

## 1. Project Structure
| File | Purpose |
|---|---|
| `courier_capstone.py` | All algorithms + Phase 1-4 demos (single runnable file) |
| `plot_benchmarks.py` | Phase 4 chart generator -> `runtime_comparison.png`, `benchmark_results.csv` |
| `README.md` | This report |

## 2. Setup & How to Run
```bash
python --version                       # 3.10 or newer
python courier_capstone.py             # all phases
python courier_capstone.py phase1      # design / pipeline diagram
python courier_capstone.py phase2      # merge sort + knapsack table
python courier_capstone.py phase3      # Dijkstra + TSP route
python courier_capstone.py phase4      # self-checks + benchmarks
pip install matplotlib && python plot_benchmarks.py   # runtime chart
```

## 3. Phase 1 - Design
**Parcel:** `pid, dest, weight (int kg), value, priority (1 = urgent .. 5), deadline_hr`
**Graph:** undirected weighted adjacency list `{node: [(neighbor, km), ...]}` with depot `D0`, hubs `H1-H3`, customers `C1-C8`.

```
 Raw parcels -> [1 MERGE SORT] -> [2 0/1 KNAPSACK DP] -> [3 DIJKSTRA] -> [4 NN TSP (+2-opt)] -> Route
                 urgency order     choose parcels <= W    pairwise dist     visit order from/to D0
```

| Algorithm | Why it fits |
|---|---|
| Merge Sort | Guaranteed O(n log n) and stable; composite key (priority, deadline, -value) |
| 0/1 Knapsack DP | Parcels can't be split; DP is exact (greedy isn't) and backtracking recovers the chosen set |
| Dijkstra | Non-negative road distances; heap-based O((V+E) log V); gives real road paths |
| Nearest-Neighbor TSP | Exact TSP is NP-hard; NN is a simple O(k^2) heuristic over Dijkstra distances; 2-opt improves it |

## 4. Complexity Summary
n = parcels, W = capacity (kg), V/E = graph nodes/edges, k = selected stops.

| Stage | Time | Space |
|---|---|---|
| Merge Sort | O(n log n) | O(n) |
| 0/1 Knapsack (2D, with items) | O(n·W) | O(n·W) |
| 0/1 Knapsack (1D, value only) | O(n·W) | O(W) |
| Dijkstra (one source) | O((V+E) log V) | O(V) |
| Dijkstra for k+1 sources | O(k (V+E) log V) | O(k·V) |
| Nearest-Neighbor TSP | O(k²) | O(k) |
| 2-opt (per pass) | O(k²) | O(k) |

## 5. Sample Output Traces
(From `python courier_capstone.py`; reproduce on your machine for your screenshots.)

**Phase 2 - sorted parcels, DP table, selection**
```
After MERGE SORT (priority asc, deadline asc, value desc):
  P1 C1 4kg v60  prio1 dl2  | P7 C7 3kg v50 prio1 dl2 | P3 C3 5kg v70 prio1 dl3 | P2 C2 3kg v40 prio2 dl4
  P5 C5 6kg v90  prio2 dl5  | P8 C8 7kg v80 prio2 dl6 | P4 C4 2kg v20 prio3 dl6 | P6 C6 4kg v30 prio3 dl8

0/1 Knapsack DP table  (row i = first i parcels, column = capacity)
  item         0   1   2   3   4   5   6   7   8   9  10  11  12  13  14  15
  none         0   0   0   0   0   0   0   0   0   0   0   0   0   0   0   0
  P1(w4)       0   0   0   0  60  60  60  60  60  60  60  60  60  60  60  60
  P7(w3)       0   0   0  50  60  60  60 110 110 110 110 110 110 110 110 110
  P3(w5)       0   0   0  50  60  70  70 110 120 130 130 130 180 180 180 180
  P2(w3)       0   0   0  50  60  70  90 110 120 130 150 160 180 180 180 220
  ...
Selected: P1, P7, P3, P2   Total weight: 15 / 15 kg   Total value: 220
```

**Phase 3 - Dijkstra from D0 (excerpt), TSP route**
```
  Node  Dist  Path
  H1       4  D0 -> H1          C3   8  D0 -> H2 -> C3
  H3       5  D0 -> H3          C7   9  D0 -> H3 -> C7
  C1       6  D0 -> H1 -> C1    C8  10  D0 -> H3 -> C8

Stops to visit: ['C1', 'C2', 'C3', 'C7']
Nearest-Neighbor TSP route : D0 -> C1 -> C2 -> C3 -> C7 -> D0
   D0 -> C1   6 km  via D0 -> H1 -> C1
   C1 -> C2   2 km  via C1 -> C2
   C2 -> C3   4 km  via C2 -> C3
   C3 -> C7  10 km  via C3 -> H2 -> H3 -> C7
   C7 -> D0   9 km  via C7 -> H3 -> D0
TOTAL ROUTE DISTANCE (NN): 31 km   (2-opt: 31 km, already locally optimal)
```

**Phase 4 - benchmark (ms, median of 3; your numbers will differ by machine)**
```
      N     W stops  sort_ms  knapsack_ms  knapsack_1d_ms  dijkstra_ms  nn_tsp_ms  two_opt_ms  NN km  2opt km
     10    54     4    0.013        0.049           0.023        0.072      0.007       0.011   51.0     44.0
     50   203    28    0.092        1.013           0.491        1.407      0.070       0.248  198.0    189.0
    150   616    83    0.310       10.573           5.839       15.236      0.669       3.065  651.0    601.0
    300  1247   166    0.744       47.750          25.372       61.731      2.948      13.237 1241.0   1168.0
```
![Runtime comparison](runtime_comparison.png)

## 6. Performance Analysis & Optimizations
**Bottlenecks.** Merge Sort and Nearest-Neighbor are negligible. At N = 300, Knapsack (~48 ms) and the repeated Dijkstra runs (~62 ms) dominate. Knapsack is O(n·W) and W scales with n, so it grows ~quadratically; Dijkstra runs k+1 times and k also grows with N.

**Optimizations implemented**
1. **1D knapsack** - O(W) memory for the value, and ~2x faster in the benchmark; a `bytearray` keep-matrix preserves backtracking at ~1 byte/cell.
2. **2-opt** - cut route length by 5-14% vs. plain Nearest-Neighbor in the benchmark (e.g., N=300: 1241 -> 1168 km).

**Further ideas:** divide weights by their GCD to shrink W; stop Dijkstra once all stops are settled; Or-opt; Hirschberg-style reconstruction.

## 7. Correctness Checks
`phase4` runs self-checks: merge sort vs. `sorted()` on random lists, a stability test, and knapsack (2D and 1D) vs. brute-force over all 2^n subsets. (Built-ins are used **only** for verification, never in the pipeline.)

## 8. My Terminal Screenshots
> Replace these placeholders with your own screenshots (`![caption](screenshots/file.png)`).

- Phase 1 output: `![Phase 1](screenshots/phase1.png)`
- Phase 2 output (sorted list + DP table): `![Phase 2](screenshots/phase2.png)`
- Phase 3 output (Dijkstra + route): `![Phase 3](screenshots/phase3.png)`
- Phase 4 output (benchmarks): `![Phase 4](screenshots/phase4.png)`
- Chart: `![Chart](screenshots/chart.png)`

## 9. Limitations & Conclusion
Nearest-Neighbor gives no optimality guarantee (typically 20-25% above optimal; 2-opt reduces but doesn't eliminate this). The knapsack ignores per-stop routing cost and the route ignores deadlines - a natural extension is deadline-aware routing. The pipeline is correct on all tests and scales to N = 300 in well under a second.
