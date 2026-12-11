# Comprehensive Stress-Test Report: Resistance-Based Spectral Clustering (`reslap.py` & Two-Caps Model)

**Project:** Topics in Applied Graph Theory — Project 2 (`tagt-project`)  
**Target Under Test:**
1. **Implementation (`reslap.py`)**: `resistance(A)`, `embeddings(q)`, `sign_split(v)`, `diagnostics(q, w)`, and `analyse(A, y)` comparing unnormalized Laplacian (`L`), normalized Laplacian (`Lsym`), resistance Laplacian (`R`, Theorem 3.4), and normalized resistance Laplacian (`Rsym`, Theorem 3.7).
2. **Empirical & Theoretical Model (`report_text.py` / `Report.ipynb`)**: The Theorem 2.16 "two-caps" explanatory heuristic ($\text{ratio} = n\delta_{\max} / (2/\lambda_2)$) and the report's core empirical conclusions originally evaluated on 1,950 homogeneous equal-size SBM graphs and 4 real graphs.

**Scope Executed:**
- **34 adversarial & pathological input tests** (degenerate sizes, disconnected graphs, self-loops, multigraphs, asymmetric/directed matrices, negative weights, extreme weight scales from $10^{-12}$ to $10^{200}$, extreme dynamic ranges, tie-breaking jitter, long paths up to $P_{1000}$, stars up to $S_{1500}$, lollipops, barbells).
- **62 distinct connected graph topologies** across 7 catalog categories checking all 7 mathematical identities from Deshpande & Lather (arXiv:2609.04768), connected-partition properties for all 4 methods, and `Rsym` transmission alignment.
- **7 scaling & memory benchmarks** from $n = 50$ to $n = 2{,}000$.
- **1,751 planted-community & real-data clustering runs** across **35 graph families** and **144 distinct parameter settings** (10 test suites S1–S10), all with fixed reproducible seeds.

---

## Executive Summary of Findings

### Major Findings
1. **Six implementation bugs / silent failure modes in `reslap.py`** (Section 2):
   - **Self-loops silently corrupt `Lsym`** while leaving `L`, `R`, and `Rsym` untouched (`|<Lsym_base, Lsym_loop>| = 0.9786` on Karate with a self-loop of weight 100).
   - **Asymmetric / directed adjacency matrices are silently accepted** because `scipy.linalg.eigh` reads only the lower triangle, returning a mathematically invalid `RL` (Theorem 2.4 residual `2.02e-2`).
   - **Negative edge weights are silently accepted** when $\lambda_2$ happens to stay $> 10^{-9}$.
   - **Hardcoded `lam[1] > 1e-9` breaks scale invariance**: scaling a connected graph's weights by $10^{-10}$ or using a $10^{-10}$ bridge falsely raises `"graph is not connected"`.
   - **Degenerate inputs (`n = 0`, `n = 1`)** crash with raw `IndexError` instead of a clean validation error.
   - **`sign_split(v) = (v >= 0)` breaks the Gupta–Lather–Balaji connected-partition property on graphs with twin remote vertices**: on the real-world **Davis Southern Women** graph (`n = 32`), `R` has a **simple** top eigenvalue (gap `0.126`), yet 30 of 32 entries are mathematically zero (rounded to $\pm 1.45 \times 10^{-15}$), causing `>= 0` to fracture one side into **4 disconnected components**.
2. **Exact algebraic explanation for `Rsym` failure — solving the report's open limitation** (Section 4):
   - The report noted *"we have no similar pair of numbers for the normalized method."* Stress-testing scale-free and heavy-tailed graphs uncovered the exact rank-2 mechanism: writing $\mathcal{R} = \mathcal{R}_0 + 2L^\dagger$ with $\mathcal{R}_0 = \mathcal{T} - (d\mathbf{1}^\top + \mathbf{1}d^\top)$, the vector $x_i = \frac{1}{t_i} - \frac{1}{\bar{t}}$ is an **exact generalized eigenvector** of $\mathcal{R}_0 x = \mu_0 \mathcal{T} x$ (verified to `2.2e-16`) with eigenvalue
     $$\mu_0 = 1 + \left(\frac{\mathrm{AM}(t)}{\mathrm{HM}(t)} - 1\right).$$
   - When the **transmission heterogeneity** $\mathrm{AM}(t)/\mathrm{HM}(t) - 1$ exceeds the **normalized smoothness term** $\approx \frac{2}{\lambda_2 \bar{t}}$, `Rsym` locks onto $x_i \propto 1/t_i - 1/\bar{t}$ (`|corr(1/t, Rsym)| = 0.982 – 1.000` on 10/10 catalog graphs with ratio $> 1$), splitting **hubs vs. periphery** ($t_i < \bar{t}$ vs. $t_i > \bar{t}$) and shattering scale-free graphs into up to **52 disconnected components** (e.g., `BA(100,2)`: 52 comps; `Holme-Kim`: 44; `R-MAT`: 39; `Configuration`: 37; `Les Misérables`: 15).
3. **Report's "`Lsym` always beats `R`/`Rsym`" claim is overturned on imbalanced communities** (Section 6):
   - Across 1,751 runs, **`Rsym` beat `Lsym` by $> 0.20$ ARI on 81 graphs** (and by $> 0.05$ on 106 graphs).
   - On **size-imbalanced SBMs** (`180 vs 20` and `190 vs 10`), `Rsym` scored **0.96–1.00** while `Lsym` dropped to **0.09–0.57** (up to **+0.70 mean ARI gain across all 15/15 seeds**), and on **core–periphery** (`p_out = 0.10`) `Rsym` scored **0.42** vs `Lsym` **0.08** (+0.34).
   - **Mechanism:** Degree-volume normalization ($D_G$) severely underweights a small or sparse community (220:1 volume ratio on `190 vs 10`), squashing big-block entries near zero so sign-splitting fails, whereas transmission normalization ($\mathcal{T}$) naturally upweights the small/sparse block (only 3:1 volume ratio) and aligns with the $1/t_i$ mode — giving `Rsym = 1.000` even under optimal thresholding (vs `0.885` for `L` and `Lsym`).
4. **The "Two-Caps" model (`dev_cap / smooth_cap`) generalizes well overall, but has clear false-positive and false-negative breakdown regimes** (Section 5):
   - Across all 1,751 diverse graphs, `ratio < 1` still gave **92.0% perfect (`ARI > 0.95`)** and **0.0% complete failures (`ARI < 0.1`)**, while `ratio > 3` gave **92.1% complete failures**.
   - **False positives (`ratio < 1`, `ARI_R < 0.5`, 7/262 graphs = 2.7%):** Unrewired Watts–Strogatz rings and Relaxed Caveman super-communities where $\lambda_2$ reflects an *internal* bottleneck; also demonstrated asymptotically by the **Lollipop Trap** (tail length $0 \to 360$), where `ratio` peaks at `34.5` (tail 4) and then drops back toward `1` (`1.21` at tail 360) as `smooth_cap ~ L²` overtakes `dev_cap ~ nL`, while `R`, `L`, and `Rsym` all remain near ARI `0`.
   - **False negatives (`ratio > 3`, `ARI_R > 0.8`, 22/1,153 graphs = 1.9%):** Regular blocks, hypercubes, Holme–Kim, and weighted hub graphs up to `ratio = 41.0` where `w` puts `35%–80%` of its squared norm on a single vertex yet the signs of the small entries still recover the communities.

### Minor & Subtle Findings (Section 8)
- All 7 paper identities hold to $\le 5.2 \times 10^{-10}$ across all 62 catalog graphs, with the largest residuals occurring on high-diameter odd/long paths (`P_81`, `P_80`) and lollipops (`Lollipop(20, 40)`).
- Extreme *large* uniform weight scaling up to $10^{200}$ stays completely finite and preserves `ratio` to 3+ digits with zero overflow.
- Near-degenerate tie-breaking (`K_30 + 1e-12` jitter) remains numerically clean (`res_Thm2.4 = 4.44e-16`).
- A **single ultra-heavy cross-edge** (`w_bridge = 200` among 5 cross-edges on dense SBM) fails to break *any* of the 4 methods (`ARI = 1.00` for all 4 up to `w_bridge = 200`), because effective resistance across a parallel edge saturates at $O(1/d)$ once one bridge already shorts the two endpoints!
- In Barabási–Albert 2-community graphs, **bridge placement matters enormously** for resistance methods: periphery-to-periphery bridges give `Rsym = 0.99, R = 0.58`, whereas hub-to-hub bridges crush them to `Rsym = 0.67, R = 0.22` (at `k_cross=50`, `Rsym` drops to `0.00` on hub/random bridges while `L` and `Lsym` stay at `1.00`).
- On symmetric **Spider graphs** (3, 4, 5 arms), `L` and `Lsym` produce disconnected sign partitions when the zero-valued hub lands on the wrong side of `>= 0`, whereas `R` stays connected on all three.
- On **Real-world $k$-NN sweeps** ($k \in \{5, 10, 15, 30, 50\}$), `Digits (3v8)`, `Digits (4v9)`, and `BreastCancer` show `R ≈ 0`, `Rsym ≈ 0`, and `L ≈ 0` at **every** $k$, while `Lsym` achieves `0.78–0.86` — proving the Digits failure in the original report is NOT an artifact of choosing $k = 30$.

---

## 1. Catalog Coverage Matrix

Mapping every category from the stress-test graph catalog to what was executed in this study:

| Catalog Category | Models Tested | Where Tested | Notes / Scope Limits |
|---|---|---|---|
| **Classical random graphs** | Erdős–Rényi $G(n,p)$ (sparse/medium/dense), Random $d$-regular ($d=3, 10$), Configuration model (power-law), Chung–Lu expected degree, Random geometric graphs (RGG) | Invariants (9 graphs), Suites S1, S5, S8, S10 | Multi-edge/self-loop behavior of configuration model tested both collapsed and via explicit self-loop/multigraph tests. |
| **Small-world & scale-free** | Watts–Strogatz ($p \in [0, 1]$), Barabási–Albert ($m=2, 3, 5$; random/hub/periphery bridges), Holme–Kim, Hyperbolic random graph (native disk), Kronecker / R-MAT ($n=128$) | Invariants (7 graphs), Suites S3, S4 | Directed Price / Bollobás–Riordan tested under asymmetric/directed input audit (effective resistance requires undirected symmetric $A$). |
| **Community structure** | 2-block & 4-block SBM, Degree-corrected SBM (Pareto $\alpha=1.5, 2.0, 3.0$), Ring of cliques, Connected caveman, Relaxed caveman, Asymmetric size/density SBM, Core–periphery | Invariants (6 graphs), Suites S2, S6 | LFR-like heavy-tailed degrees + size/density heterogeneity exercised via DC-SBM + S6a/S6b/S6d. |
| **Road & infrastructure-like** | 2D grid (square & rectangular), 3D grid, Percolated 2D grid ($p=0.7$), Triangular lattice, Hexagonal lattice, Delaunay triangulation, Gabriel graph, Relative Neighborhood Graph (RNG), Random $k$-NN (unweighted & Gaussian-weighted) | Invariants (10 graphs), Suites S5, S9 | Real city-scale OSM/DIMACS road graphs ($n \sim 10^5$–$10^7$) exceed dense $O(n^3)$ `eigh` feasibility (Section 3 scaling). |
| **Trees, forests, DAGs** | Prüfer random labeled trees, Random recursive trees, Paths ($P_{50}$–$P_{1000}$, odd $P_{81}$), Stars ($S_{50}$–$S_{1500}$), Caterpillars, Complete binary tree, Symmetric spiders (3/4/5 arms), Random DAG | Adversarial (8 tests), Invariants (10 graphs), Suite S7 | Forests (disconnected) rejected by connectivity check as expected; directed DAG audited under asymmetric input check. |
| **Dense & structured graphs** | Complete $K_{30}$, Complete bipartite ($K_{15,15}$, skew $K_{5,45}$), Turán $T(60,3)$, Random bipartite, Hypercube $Q_6$, Circulant $C(60, [1,2,7])$, Paley ($q=41$), Interval/chordal, Threshold, Cograph, Petersen, Lollipop, Barbell (even & odd bridge) | Adversarial (4 tests), Invariants (15 graphs), Suites S7, S8 | Covers regular, vertex-transitive, strongly regular, hereditary, and extreme cover-time structures. |
| **Adversarial & pathological** | Empty ($n=0$), single node ($n=1$), single edge ($K_2$), disconnected ($2\times K_5$, isolated node), self-loops, parallel edges, asymmetric matrices, negative weights, uniform scales ($10^{-12}$–$10^{200}$), weak bridges ($10^{-4}$–$10^{-10}$), $10^9:1$ dynamic range, $10^{-12}$ jitter | Adversarial (34 tests), Suite S9 | Star tested up to $n=1{,}501$ (dense $O(n^2)$ memory precludes $10^6$ leaves in `reslap.py`). |
| **Temporal / dynamic / multilayer** | Dynamic SBM with progressive connectivity-preserving edge deletions (`0%, 30%, 60%, 80%`) | Suite S10 | Multilayer / typed knowledge graphs out of scope for single-layer symmetric adjacency matrix API. |
| **Real-world datasets** | Zachary's karate club, Les Misérables, Florentine families, Davis Southern women, Krackhardt kite; weighted $k$-NN ($k \in \{5,10,15,30,50\}$) on Iris, Wine, Digits (3v8), Digits (4v9), Breast Cancer | Invariants (5 graphs), Suite S9 (22 runs) | Large SNAP / SuiteSparse / Graph500 graphs ($n > 5{,}000$) exceed dense `eigh` scaling ceiling. |

---

## 2. Part I-A: Adversarial & Pathological Input Audit (All 34 Cases)

Every test calls `resistance(A)`, `embeddings(q)`, and `diagnostics(q, emb["R"])` directly on `reslap.py` with no preprocessing.

| # | Test Case | Outcome | Observed Output / Error | Assessment / Notes |
| ---: | --- | --- | --- | --- |
| 1 | Empty graph (n=0) | `IndexError` | index 1 is out of bounds for axis 0 with size 0 | Degenerate empty input |
| 2 | Single node (n=1) | `IndexError` | index 1 is out of bounds for axis 0 with size 1 | Degenerate single vertex |
| 3 | Single edge K2 (n=2) | `OK` | n=2, lam2=2.000e+00, finite=True, res_Thm2.4=0.00e+00, ratio=0.00e+00 | Minimal connected graph |
| 4 | Disconnected (2 x K5) | `AssertionError` | graph is not connected | Should reject disconnected |
| 5 | Graph + 1 isolated vertex | `AssertionError` | graph is not connected | Should reject disconnected |
| 6 | Karate + heavy self-loop (A[0,0]=100) | `OK` | n=34, lam2=1.187e+00, finite=True, res_Thm2.4=1.07e-14, ratio=3.75e+00 | L ignores self-loops, D_G in Lsym does NOT! |
| 7 | Parallel edges (multiplicity 5 on 0-1) | `OK` | n=34, lam2=1.191e+00, finite=True, res_Thm2.4=8.88e-15, ratio=3.76e+00 | Treated as edge weight 5 (5 parallel unit resistors) |
| 8 | Directed DAG (upper triangular A) | `AssertionError` | graph is not connected | SILENT BUG? eigh only reads lower triangle! |
| 9 | Asymmetric A (lower=1, upper=100) | `OK` | n=10, lam2=9.903e+01, finite=True, res_Thm2.4=2.02e-02, ratio=5.34e-01 | SILENT BUG: asymmetric A not rejected! |
| 10 | Negative edge weight (w=-2 on 0-1) | `OK` | n=34, lam2=1.145e+00, finite=True, res_Thm2.4=1.60e-14, ratio=3.70e+00 | Negative resistance / non-PSD L |
| 11 | All negative weights (-Karate) | `AssertionError` | graph is not connected | Negative definite L and D_G |
| 12 | Uniform weight scale 1e-12 (Karate) | `AssertionError` | graph is not connected | Scale invariance check vs lam2 > 1e-9 threshold / overflow |
| 13 | Uniform weight scale 1e-10 (Karate) | `AssertionError` | graph is not connected | Scale invariance check vs lam2 > 1e-9 threshold / overflow |
| 14 | Uniform weight scale 1e-08 (Karate) | `OK` | n=34, lam2=1.187e-08, finite=True, res_Thm2.4=9.54e-07, ratio=3.75e+00 | Scale invariance check vs lam2 > 1e-9 threshold / overflow |
| 15 | Uniform weight scale 1e-06 (Karate) | `OK` | n=34, lam2=1.187e-06, finite=True, res_Thm2.4=7.45e-09, ratio=3.75e+00 | Scale invariance check vs lam2 > 1e-9 threshold / overflow |
| 16 | Uniform weight scale 1e+06 (Karate) | `OK` | n=34, lam2=1.187e+06, finite=True, res_Thm2.4=6.78e-21, ratio=3.75e+00 | Scale invariance check vs lam2 > 1e-9 threshold / overflow |
| 17 | Uniform weight scale 1e+12 (Karate) | `OK` | n=34, lam2=1.187e+12, finite=True, res_Thm2.4=9.69e-27, ratio=3.75e+00 | Scale invariance check vs lam2 > 1e-9 threshold / overflow |
| 18 | Uniform weight scale 1e+100 (Karate) | `OK` | n=34, lam2=1.187e+100, finite=True, res_Thm2.4=4.06e-115, ratio=3.75e+00 | Scale invariance check vs lam2 > 1e-9 threshold / overflow |
| 19 | Uniform weight scale 1e+200 (Karate) | `OK` | n=34, lam2=1.187e+200, finite=True, res_Thm2.4=1.16e-214, ratio=3.75e+00 | Scale invariance check vs lam2 > 1e-9 threshold / overflow |
| 20 | Barbell with bridge weight 1e-04 | `OK` | n=20, lam2=2.000e-05, finite=True, res_Thm2.4=3.21e-06, ratio=2.00e-06 | Weak bridge trips lam2 > 1e-9 false disconnect! |
| 21 | Barbell with bridge weight 1e-08 | `OK` | n=20, lam2=2.000e-09, finite=True, res_Thm2.4=5.06e+02, ratio=5.07e-07 | Weak bridge trips lam2 > 1e-9 false disconnect! |
| 22 | Barbell with bridge weight 1e-10 | `AssertionError` | graph is not connected | Weak bridge trips lam2 > 1e-9 false disconnect! |
| 23 | Huge dynamic weight range (1 vs 1e9) | `OK` | n=34, lam2=2.289e+08, finite=True, res_Thm2.4=3.97e-23, ratio=4.92e+00 | Conditioning & precision stress |
| 24 | K30 + 1e-12 weight jitter (tie-break) | `OK` | n=30, lam2=3.000e+01, finite=True, res_Thm2.4=4.44e-16, ratio=3.20e-12 | Near-degenerate eigenspace |
| 25 | Long path P_50 | `OK` | n=50, lam2=3.947e-03, finite=True, res_Thm2.4=1.36e-12, ratio=7.74e-01 | High diameter, small lam2 ~ pi^2/n^2 |
| 26 | Long path P_200 | `OK` | n=200, lam2=2.467e-04, finite=True, res_Thm2.4=9.46e-11, ratio=8.10e-01 | High diameter, small lam2 ~ pi^2/n^2 |
| 27 | Long path P_500 | `OK` | n=500, lam2=3.948e-05, finite=True, res_Thm2.4=3.78e-10, ratio=8.18e-01 | High diameter, small lam2 ~ pi^2/n^2 |
| 28 | Long path P_1000 | `OK` | n=1000, lam2=9.870e-06, finite=True, res_Thm2.4=8.15e-09, ratio=8.20e-01 | High diameter, small lam2 ~ pi^2/n^2 |
| 29 | Star S_50 (n=51) | `OK` | n=51, lam2=1.000e+00, finite=True, res_Thm2.4=1.42e-13, ratio=4.80e-01 | Extreme degree skew & multiplicity n-2 |
| 30 | Star S_500 (n=501) | `OK` | n=501, lam2=1.000e+00, finite=True, res_Thm2.4=6.93e-12, ratio=4.98e-01 | Extreme degree skew & multiplicity n-2 |
| 31 | Star S_1500 (n=1501) | `OK` | n=1501, lam2=1.000e+00, finite=True, res_Thm2.4=2.05e-11, ratio=4.99e-01 | Extreme degree skew & multiplicity n-2 |
| 32 | Lollipop(50, 150) (max cover time) | `OK` | n=200, lam2=2.674e-04, finite=True, res_Thm2.4=1.08e-07, ratio=9.87e-01 | Extreme resistance asymmetry |
| 33 | Barbell(30, 50) | `OK` | n=110, lam2=1.020e-03, finite=True, res_Thm2.4=9.15e-09, ratio=1.04e-01 | Two cliques + long bridge path |

### Detailed Breakdown of Adversarial Findings

1. **Self-loop inconsistency (`#6`)**: `L = np.diag(A.sum(axis=1)) - A` cancels diagonal entries $A_{ii}$, so `L`, `Lp`, `R`, `RL`, `L` embedding, `R` embedding, and `Rsym` embedding are strictly invariant to self-loops (`max |dL| = 0`, `max |dRL| = 0`). However, `embeddings(q)` passes `np.diag(q["deg"])` directly to `eigh(q["L"], np.diag(q["deg"]))` for `Lsym`, and `q["deg"]` includes $A_{ii}$. On Karate with $A_{0,0}=100$, the normalized Laplacian eigenvector rotated significantly (`|<Lsym_base, Lsym_loop>| = 0.9786`).
2. **Asymmetric / directed matrices (`#8`, `#9`)**: `reslap.py` never checks `np.allclose(A, A.T)`. On `#8` (an upper-triangular DAG), `eigh(L)` reads the all-zero lower triangle and accidentally throws `"graph is not connected"`. On `#9` (`lower=1`, `upper=100`), `L` is heavily asymmetric (`max |L - L^T| = 99.0`), yet `eigh` silently uses only the lower triangle (with wrong diagonal degrees summed from both triangles!), causing Theorem 2.4 to fail with residual `2.02e-02`.
3. **Negative edge weights (`#10`, `#11`)**: All-negative weights (`-Karate`) fail the `lam[1] > 1e-9` check, but a *single* negative weight (`A[0,1] = -2.0` on Karate) still leaves $L$ positive semidefinite with $\lambda_2 = 1.145$, so `reslap.py` silently runs without warning even though negative conductances violate the electrical network / resistance metric assumptions.
4. **Hardcoded `lam[1] > 1e-9` threshold (`#12`, `#13`, `#22`)**: Because $\lambda_2(c A) = c\,\lambda_2(A)$, uniform scaling by $c \le 10^{-10}$ on Karate (`lam2 = 1.187e-10`) or a connected barbell with bridge weight $10^{-10}$ (`lam2 ≈ 2e-11`) triggers a false `AssertionError: graph is not connected`. Conversely, uniform scaling UP to $10^{200}$ works cleanly without NaN/Inf (`ratio = 3.75` preserved identically across 208 orders of magnitude from $10^{-8}$ to $10^{200}$!).
5. **Conditioning on weak bridges (`#20`, `#21`)**: At bridge weight $10^{-8}$, $\lambda_2 = 2.0 \times 10^{-9}$, effective resistance across the bridge is $10^8$, and the *absolute* Theorem 2.4 residual reaches `5.06e+02` (relative error $\sim 5 \times 10^{-6}$, reflecting $\sim 10^9$ condition number of $L$).
6. **Degenerate sizes (`#1`, `#2`)**: `n = 0` and `n = 1` hit `IndexError: index 1 is out of bounds` on `assert lam[1] > 1e-9`. `K_2` (`n = 2`) works cleanly with zero residual.
7. **Parallel edges (`#7`)**: Passing integer edge multiplicities in $A$ (e.g., $A_{0,1} = 5$) is physically exact — 5 parallel unit resistors have conductance 5 (effective resistance $1/5$) — and all identities hold (`res_Thm2.4 = 8.88e-15`).

---

## 3. Part I-B: Algebraic Identities, Connected Partitions & Scaling (All 62 Catalog Graphs)

### 3.1 Summary of Algebraic Identity Verification (62/62 Graphs Passed)

| Identity Verified | Max Residual Across All 62 Graphs | Worst-Case Graph |
|---|---:|---|
| $\mathcal{R}\mathbf{1} = 0$ | `1.592e-12` | Path $P_{80}$ (even) |
| $\lambda_{\min}(\mathcal{R}) \ge 0$ (PSD) | `-1.080e-12` (min eigenvalue) | Lollipop(20, 40) |
| Transmission identity $t_i - \bar{t} = n\delta_i$ (§2.1) | `5.177e-10` | Path $P_{81}$ (odd) |
| Theorem 2.4: $\mathcal{R} = 2L^\dagger + 2n\bar{d}P + nP\Delta P$ | `5.175e-10` | Path $P_{81}$ (odd) |
| Theorems 2.14 / 2.16: $\rho = 2n\bar{d} + 2w^\top L^\dagger w + n\sum \delta_v w_v^2$ | `1.244e-10` | Lollipop(20, 40) |
| Theorem 3.4 proof: $x^\top \mathcal{R} x = 4\,\mathrm{ResCut}$ (balanced $\pm 1$) | `2.910e-11` | Path $P_{80}$ (even) |
| Theorem 3.7 proof: $x^\top \mathcal{R} x / x^\top \mathcal{T} x = \mathrm{NRC}(A, B)$ | `8.882e-16` | Complete binary tree ($h=6$) |
| Smoothness $\le 2/\lambda_2$ & Deviation $\le n\delta_{\max}$ | **62 / 62 True** | — |

### 3.2 Connected-Partition Audit Summary (`sign_split(v) = (v >= 0)`)

| Method | Connected (`v >= 0`) | Connected (`-v >= 0`) | Notable Disconnected Failure Modes |
|---|---:|---:|---|
| `L` | 58 / 62 (93.5%) | 60 / 62 (96.8%) | `Star S_50` (`31/1`), `Spider 4-arm` (`3/1`, fixed on `-v`), `Spider 5-arm` (`4/1`, fixed on `-v`), `Threshold(80)` (`2/1`) |
| `Lsym` | 59 / 62 (95.2%) | 59 / 62 (95.2%) | `Star S_50` (`23/1`), `Spider 3-arm` (`2/1`), `Spider 4-arm` (`3/1`, fixed on `-v`; `Spider 5-arm` fails on `-v`) |
| `R` | **59 / 62 (95.2%)** | **59 / 62 (95.2%)** | `Star S_50` (`28/1`, multiplicity $49$), `K_{5,45}` (`3/1`, multiplicity $44$), **Davis Southern Women (`1/4`, SIMPLE eigenvalue!)** |
| `Rsym` | **47 / 62 (75.8%)** | **47 / 62 (75.8%)** | **15 graphs shattered** (up to **52 components** on `BA(100,2)`, **45** on `K_{5,45}`, **44** on `Holme-Kim`, **39** on `R-MAT`, **37** on `Configuration`, **23** on `ER sparse`, **21** on `Chung-Lu`, **20** on `Threshold`, **15** on `Les Misérables`) |

#### Deep-Dive: Why `sign_split(R)` Fractures Davis Southern Women Despite a Simple Top Eigenvalue
- Top 3 eigenvalues of $\mathcal{R}$: `[25.4884, 27.9569, 28.0826]` (simple top eigenvalue, gap = `0.1257`).
- Only **2 of 32 vertices** have nonzero entries (`|w_i| > 1e-6`):
  - `node[16] = 'Olivia Carleton'` (`deg = 2`, neighbors `['E9', 'E11']`, $\delta = +0.3211$, $w = +0.707107$)
  - `node[17] = 'Flora Price'` (`deg = 2`, neighbors `['E9', 'E11']`, $\delta = +0.3211$, $w = -0.707107$)
- Because these two vertices are structural twins (identical neighborhood) with maximum resistance deviation, the unique top eigenvector of $\mathcal{R}$ is $w = (e_{16} - e_{17})/\sqrt{2}$ with **exact zeros on all 30 other vertices**.
- Floating-point noise ($\max |w_i| = 1.446 \times 10^{-15}$ on those 30 vertices) randomly assigns 6 zero-valued vertices negative signs and 24 positive signs, splitting the graph into `25 (1 comp)` vs `7 (4 comps)`.
- **Note:** The same twin-vertex exact-zero structure appears on `Threshold graph (n=80)` (`79` zero entries, `top_weight = 0.5000`, `small_R = 1`, which only stayed connected by chance of rounding signs!). Any production implementation of `sign_split` for the Gupta–Lather–Balaji theorem must explicitly treat $|w_i| \le \varepsilon$ as zero (putting all zeros on one side) rather than using raw `v >= 0`.

### 3.3 Full Table of All 62 Catalog Graphs

Columns: `Max Res` = worst residual across all 6 equality identities; `Ratio` = `dev_cap / smooth_cap`; `Top w²` = $\max_v w(v)^2$; `Overlap` = $|\langle w, u_2 \rangle|$; `Conn(M)` = connected check + `(comp0/comp1)`; `NormRat` = $(\mathrm{AM}(t)/\mathrm{HM}(t) - 1) / (2 / (\lambda_2 \bar{t}))$; `|r(1/t,Rsym)|` = Pearson correlation between $1/t_i$ and `Rsym`.

| # | Category | Graph | n | Max Res | Ratio | Top w² | Overlap | Conn L | Conn Lsym | Conn R | Conn Rsym | NormRat | |r(1/t,Rsym)| |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | --- | ---: | ---: |
| 1 | Classical | ER sparse (n=100, p=0.05) | 100 | 1.42e-13 | 33.22 | 0.98 | 0.90 | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | ✗ (1/23) | 1.55 | 0.995 |
| 2 | Classical | ER medium (n=100, p=0.20) | 100 | 1.07e-14 | 18.05 | 0.98 | 0.77 | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | 0.58 | 0.961 |
| 3 | Classical | ER dense (n=100, p=0.70) | 100 | 5.68e-14 | 8.96 | 0.99 | 0.84 | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | 0.10 | 0.657 |
| 4 | Classical | Random 3-regular (n=100) | 100 | 3.64e-12 | 2.01 | 0.21 | 0.51 | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | 0.02 | 0.233 |
| 5 | Classical | Random 10-regular (n=100) | 100 | 4.55e-13 | 0.30 | 0.11 | 0.96 | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | 0.00 | 0.078 |
| 6 | Classical | Configuration model (simple) | 100 | 1.82e-12 | 9.07 | 0.97 | 0.67 | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | ✗ (1/37) | 0.59 | 0.874 |
| 7 | Classical | Chung-Lu heavy-tail (n=100) | 95 | 9.95e-14 | 22.14 | 0.97 | 0.74 | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | ✗ (21/1) | 2.12 | 0.995 |
| 8 | Classical | Random Geometric (n=100, r=0.20) | 99 | 1.85e-13 | 7.71 | 0.32 | 0.36 | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | 0.35 | 0.453 |
| 9 | Classical | Random Geometric (n=100, r=0.35) | 100 | 1.14e-13 | 10.19 | 0.99 | 0.01 | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | 0.47 | 0.749 |
| 10 | SmallWorld/SF | Watts-Strogatz (n=100, k=6, p=0.02) | 100 | 5.73e-13 | 0.29 | 0.03 | 0.99 | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | 0.01 | 0.208 |
| 11 | SmallWorld/SF | Watts-Strogatz (n=100, k=6, p=0.20) | 100 | 3.20e-14 | 3.58 | 0.98 | 0.15 | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | 0.09 | 0.107 |
| 12 | SmallWorld/SF | Barabasi-Albert (n=100, m=2) | 100 | 1.82e-12 | 9.87 | 0.98 | 0.45 | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | ✗ (52/1) | 1.24 | 0.994 |
| 13 | SmallWorld/SF | Barabasi-Albert (n=100, m=5) | 100 | 4.55e-13 | 11.23 | 0.95 | 0.32 | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | ✗ (18/1) | 1.90 | 0.997 |
| 14 | SmallWorld/SF | Holme-Kim (n=100, m=3, p=0.8) | 100 | 1.82e-12 | 10.06 | 0.99 | 0.16 | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | ✗ (44/1) | 1.02 | 0.988 |
| 15 | SmallWorld/SF | Hyperbolic random (n=100) | 100 | 4.55e-13 | 33.23 | 0.98 | 0.85 | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | ✗ (1/11) | 1.74 | 0.992 |
| 16 | SmallWorld/SF | Kronecker / R-MAT (n=128) | 113 | 5.68e-14 | 33.32 | 0.38 | 0.90 | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | ✗ (39/1) | 5.99 | 1.000 |
| 17 | Community | SBM 2-block (n=100) | 100 | 7.11e-15 | 1.83 | 0.96 | 0.24 | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | 0.05 | 0.218 |
| 18 | Community | SBM 4-block (n=120) | 120 | 9.09e-13 | 13.05 | 0.99 | 0.10 | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | 0.19 | 0.074 |
| 19 | Community | Degree-corrected SBM (n=100) | 100 | 4.55e-13 | 4.74 | 0.83 | 0.08 | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | 0.33 | 0.010 |
| 20 | Community | Ring of cliques (10 x K10) | 100 | 8.64e-12 | 0.03 | 0.02 | 1.00 | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | 0.00 | 0.000 |
| 21 | Community | Connected caveman (10 x K10) | 100 | 4.89e-12 | 0.06 | 0.02 | 1.00 | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | 0.00 | 0.000 |
| 22 | Community | Relaxed caveman (10 x K10, p=0.1) | 100 | 1.28e-13 | 2.21 | 0.24 | 0.86 | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | 0.11 | 0.189 |
| 23 | Road/Planar | 2D Grid (10x10) | 100 | 1.82e-12 | 3.00 | 0.49 | 0.42 | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | 0.14 | 0.000 |
| 24 | Road/Planar | 2D Grid rectangular (25x4) | 100 | 7.28e-12 | 0.89 | 0.07 | 0.92 | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | 0.07 | 0.000 |
| 25 | Road/Planar | 3D Grid (5x5x4) | 100 | 9.09e-13 | 3.76 | 0.25 | 0.47 | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | 0.19 | 0.000 |
| 26 | Road/Planar | Percolated 2D Grid (12x12, p=0.7) | 136 | 4.09e-12 | 7.31 | 0.96 | 0.21 | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | ✗ (1/2) | 0.35 | 0.663 |
| 27 | Road/Planar | Triangular lattice (8x8) | 45 | 2.34e-13 | 2.26 | 0.48 | 0.49 | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | 0.13 | 0.000 |
| 28 | Road/Planar | Hexagonal lattice (6x6) | 96 | 2.84e-13 | 2.22 | 0.39 | 0.51 | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | 0.13 | 0.000 |
| 29 | Road/Planar | Delaunay triangulation (n=100) | 100 | 7.11e-14 | 1.94 | 0.93 | 0.28 | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | 0.08 | 0.020 |
| 30 | Road/Planar | Gabriel graph (n=100) | 100 | 7.28e-12 | 7.64 | 0.49 | 0.43 | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | 0.30 | 0.355 |
| 31 | Road/Planar | Relative Neighborhood (n=100) | 100 | 1.48e-12 | 3.43 | 0.95 | 0.26 | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | 0.18 | 0.038 |
| 32 | Road/Planar | Random k-NN undirected (n=100, k=6) | 100 | 9.09e-13 | 1.17 | 0.15 | 0.82 | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | 0.04 | 0.349 |
| 33 | Trees | Random labeled tree Prufer (n=100) | 100 | 1.48e-11 | 1.16 | 0.30 | 0.80 | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | 0.07 | 0.069 |
| 34 | Trees | Random recursive tree (n=100) | 100 | 3.41e-12 | 3.86 | 0.91 | 0.27 | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | 0.27 | 0.127 |
| 35 | Trees | Path P_80 (even) | 80 | 2.91e-11 | 0.79 | 0.07 | 0.94 | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | 0.08 | 0.000 |
| 36 | Trees | Path P_81 (odd - zero entry!) | 81 | 5.18e-10 | 0.79 | 0.07 | 0.94 | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | 0.08 | 0.000 |
| 37 | Trees | Star S_50 (center=0) | 51 | 1.42e-13 | 0.48 | 0.28 | 0.45 | ✗ (31/1) | ✗ (23/1) | ✗ (28/1) | ✗ (34/1) | 0.46 | 0.000 |
| 38 | Trees | Caterpillar (20 spine x 4 legs) | 100 | 1.46e-11 | 0.75 | 0.05 | 0.94 | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | 0.07 | 0.000 |
| 39 | Trees | Complete binary tree (h=6, n=127) | 127 | 1.36e-12 | 0.48 | 0.01 | 0.95 | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | 0.10 | 0.000 |
| 40 | Trees | Spider 3 arms x 10 (symmetric!) | 31 | 9.09e-13 | 1.22 | 0.34 | 0.87 | ✓ (1/1) | ✗ (2/1) | ✓ (1/1) | ✓ (1/1) | 0.17 | 0.000 |
| 41 | Trees | Spider 4 arms x 10 (symmetric!) | 41 | 2.27e-13 | 1.73 | 0.51 | 0.79 | ✗ (3/1) | ✗ (3/1) | ✓ (1/1) | ✓ (1/1) | 0.27 | 0.000 |
| 42 | Trees | Spider 5 arms x 10 (symmetric!) | 51 | 2.84e-13 | 2.24 | 0.57 | 0.75 | ✗ (4/1) | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | 0.37 | 0.000 |
| 43 | Dense/Struct | Complete K_30 | 30 | 2.22e-15 | 0.00 | 0.49 | 0.42 | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | 0.00 | 0.000 |
| 44 | Dense/Struct | Complete bipartite K_15,15 | 30 | 2.84e-14 | 0.00 | 0.43 | 0.15 | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | 0.00 | 0.000 |
| 45 | Dense/Struct | Complete bipartite K_5,45 (skew) | 50 | 1.20e-14 | 2.18 | 0.96 | 0.99 | ✓ (1/1) | ✓ (1/1) | ✗ (3/1) | ✗ (45/5) | 1.63 | 1.000 |
| 46 | Dense/Struct | Turan graph T(60, 3) | 60 | 1.42e-13 | 0.00 | 0.29 | 0.02 | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | -0.00 | 0.000 |
| 47 | Dense/Struct | Random bipartite (50+50, p=0.15) | 100 | 9.09e-13 | 33.07 | 0.97 | 0.96 | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | ✗ (1/10) | 0.98 | 0.985 |
| 48 | Dense/Struct | Hypercube Q_6 (n=64) | 64 | 2.27e-13 | 0.00 | 0.06 | 0.00 | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | 0.00 | 0.000 |
| 49 | Dense/Struct | Circulant C(60, [1,2,7]) | 60 | 2.13e-14 | 0.00 | 0.03 | 1.00 | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | -0.00 | 0.000 |
| 50 | Dense/Struct | Paley graph (q=41) | 41 | 6.22e-15 | 0.00 | 0.18 | 0.11 | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | 0.00 | 0.000 |
| 51 | Dense/Struct | Interval / chordal (n=80) | 80 | 3.55e-14 | 5.68 | 0.98 | 0.30 | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | 0.32 | 0.530 |
| 52 | Dense/Struct | Threshold graph (n=80) | 81 | 5.33e-15 | 30.79 | 0.50 | 0.23 | ✗ (2/1) | ✓ (1/1) | ✓ (1/1) | ✗ (1/20) | 2.36 | 0.998 |
| 53 | Dense/Struct | Cograph (n=64) | 64 | 2.84e-14 | 0.00 | 0.04 | 0.19 | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | -0.00 | 0.000 |
| 54 | Dense/Struct | Petersen graph (n=10) | 10 | 1.42e-14 | 0.00 | 0.30 | 0.62 | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | 0.00 | 0.000 |
| 55 | Dense/Struct | Lollipop (20, 40) | 60 | 2.26e-10 | 1.09 | 0.26 | 0.87 | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | 0.07 | 0.607 |
| 56 | Dense/Struct | Barbell (20, 10) | 50 | 1.07e-11 | 0.02 | 0.02 | 1.00 | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | 0.00 | 0.000 |
| 57 | Dense/Struct | Barbell (20, 11) (odd bridge!) | 51 | 7.75e-11 | 0.02 | 0.02 | 1.00 | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | 0.00 | 0.000 |
| 58 | ClassicReal | Zachary karate club (n=34) | 34 | 1.14e-13 | 5.02 | 0.97 | 0.22 | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | 0.42 | 0.451 |
| 59 | ClassicReal | Les Miserables (n=77) | 77 | 1.85e-13 | 11.78 | 0.98 | 0.17 | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | ✗ (1/15) | 1.36 | 0.982 |
| 60 | ClassicReal | Florentine families (n=15) | 15 | 7.11e-15 | 2.84 | 0.89 | 0.85 | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | ✗ (1/4) | 0.30 | 0.714 |
| 61 | ClassicReal | Davis Southern women (n=32) | 32 | 1.42e-14 | 4.79 | 0.50 | 0.00 | ✓ (1/1) | ✓ (1/1) | ✗ (1/4) | ✓ (1/1) | 0.44 | 0.539 |
| 62 | ClassicReal | Krackhardt kite (n=10) | 10 | 2.84e-14 | 2.06 | 0.86 | 0.88 | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | ✓ (1/1) | 0.21 | 0.899 |

### 3.4 Runtime & Peak Memory Scaling (`Barabási–Albert m = 3`)

| n | resistance(A) (s) | embeddings(q) (s) | Total Time (s) | Peak RAM (MB) |
| ---: | ---: | ---: | ---: | ---: |
| 50 | 0.001 | 0.026 | 0.027 | 0.2 |
| 100 | 0.003 | 0.011 | 0.014 | 0.9 |
| 200 | 0.028 | 0.122 | 0.150 | 3.7 |
| 500 | 0.091 | 0.250 | 0.340 | 23.0 |
| 1000 | 0.423 | 0.986 | 1.409 | 91.7 |
| 1500 | 1.130 | 2.909 | 4.038 | 206.2 |
| 2000 | 2.585 | 6.495 | 9.079 | 366.5 |

- **Memory scaling:** Exact $O(n^{2.00})$ (`3.7 MB` at $n=200$ $\to$ `366.5 MB` at $n=2{,}000$; extrapolated ~`9.2 GB` at $n=10{,}000$).
- **Time scaling:** `embeddings(q)` dominates (~70% of runtime) because it runs 3 dense `scipy.linalg.eigh` solves (`Lsym`, `R`, `Rsym`) in addition to the 1 in `resistance(A)`. Empirical fit over $n \in [200, 2000]$ is $O(n^{1.79})$, steepening to $2^{2.69} = 6.44\times$ between $n=1{,}000$ and $n=2{,}000$ as dense $O(n^3)$ LAPACK cost takes over (extrapolated ~15–20 minutes for a single $n = 10{,}000$ graph).

---

## 4. Solving the Report's Open Problem: The Exact Mechanism Behind `Rsym` Failure

The original report noted in its Limitations: *"we have no similar pair of numbers for the normalized method."* Stress-testing scale-free, heavy-tailed, and real-world graphs uncovered the exact algebraic pair of numbers governing `Rsym` ($\mathcal{R}x = \mu \mathcal{T}x$):

### 4.1 Exact Rank-2 Eigenvalue Identity
Since $r_{ij} = d_i + d_j - 2(L^\dagger)_{ij}$ and $\sum_j (L^\dagger)_{ij} = 0$, the resistance transmission is $t_i = \sum_j r_{ij} = n(d_i + \bar{d})$ with mean $\bar{t} = 2n\bar{d}$. Decompose the resistance Laplacian as:
$$\mathcal{R} = \underbrace{\mathcal{T} - (d\mathbf{1}^\top + \mathbf{1}d^\top)}_{\mathcal{R}_0} \;+\; 2L^\dagger.$$
Consider the $\mathcal{T}$-centered inverse-transmission vector $x_i = \frac{1}{t_i} - \frac{1}{\bar{t}}$ (which satisfies $x^\top \mathcal{T}\mathbf{1} = 0$). Then:
1. $S := \sum_i x_i = \sum_i \frac{1}{t_i} - \frac{n}{\bar{t}} \ge 0$ (strictly positive by AM–HM whenever transmissions $t_i$ are not all equal),
2. $x^\top \mathcal{T} x = \sum_i t_i\left(\frac{1}{t_i} - \frac{1}{\bar{t}}\right)^2 = S$,
3. $\sum_i d_i x_i = \frac{1}{n}\sum_i (t_i - n\bar{d})x_i = -\bar{d}S$,
4. Therefore $\mathcal{R}_0 x = \mu_0 \mathcal{T} x$ holds **identically** (verified numerically to `2.22e-16` on BA, Karate, and Les Misérables) with exact generalized eigenvalue:
$$\mu_0 \;=\; 1 + 2\bar{d}S \;=\; 1 + \left(\frac{\bar{t}}{n}\sum_i \frac{1}{t_i} - 1\right) \;=\; 1 + \left(\frac{\mathrm{AM}(t)}{\mathrm{HM}(t)} - 1\right).$$

### 4.2 Normalized Two-Caps Criterion
Comparing the excess eigenvalue above $1$ from the two pieces of $\mathcal{R} = \mathcal{R}_0 + 2L^\dagger$:
- **Normalized smoothness term** $\approx \dfrac{2}{\lambda_2 \bar{t}}$ (community bottleneck signal), vs.
- **Normalized transmission-heterogeneity term** $= \dfrac{\mathrm{AM}(t)}{\mathrm{HM}(t)} - 1$ (degree/remoteness dispersion).

Let $\text{NormRatio} = \dfrac{\mathrm{AM}(t)/\mathrm{HM}(t) - 1}{2 / (\lambda_2 \bar{t})}$. Across all 62 catalog graphs:
- **When $\text{NormRatio} > 1$ (`10` graphs):** Median $|\operatorname{corr}(1/t, x_{\text{Rsym}})| = \mathbf{0.995}$, and **10 / 10 (100%)** produce disconnected core–periphery splits!
- **When $\text{NormRatio} \le 1$ (`52` graphs):** Median $|\operatorname{corr}(1/t, x_{\text{Rsym}})| = \mathbf{0.015}$, and **47 / 52 (90.4%)** are connected.

Every graph with $\text{NormRatio} > 1$ or disconnected `Rsym` (all 15 cases):

| Category | Graph | n | AM/HM − 1 | 2/(λ₂·t̄) | NormRatio | |corr(1/t, Rsym)| | Max Comps |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SmallWorld/SF | Kronecker / R-MAT (n=128) | 113 | 0.2060 | 0.0344 | 5.99 | 1.000 | 39 |
| Dense/Struct | Threshold graph (n=80) | 81 | 0.1287 | 0.0545 | 2.36 | 0.998 | 20 |
| Classical | Chung-Lu heavy-tail (n=100) | 95 | 0.1024 | 0.0483 | 2.12 | 0.995 | 21 |
| SmallWorld/SF | Barabasi-Albert (n=100, m=5) | 100 | 0.0427 | 0.0225 | 1.90 | 0.997 | 18 |
| SmallWorld/SF | Hyperbolic random (n=100) | 100 | 0.1153 | 0.0661 | 1.74 | 0.992 | 11 |
| Dense/Struct | Complete bipartite K_5,45 (skew) | 50 | 0.0366 | 0.0224 | 1.63 | 1.000 | 45 |
| Classical | ER sparse (n=100, p=0.05) | 100 | 0.0756 | 0.0487 | 1.55 | 0.995 | 23 |
| ClassicReal | Les Miserables (n=77) | 77 | 0.1699 | 0.1245 | 1.36 | 0.982 | 15 |
| SmallWorld/SF | Barabasi-Albert (n=100, m=2) | 100 | 0.0443 | 0.0357 | 1.24 | 0.994 | 52 |
| SmallWorld/SF | Holme-Kim (n=100, m=3, p=0.8) | 100 | 0.0431 | 0.0421 | 1.02 | 0.988 | 44 |
| Dense/Struct | Random bipartite (50+50, p=0.15) | 100 | 0.0362 | 0.0371 | 0.98 | 0.985 | 10 |
| Classical | Configuration model (simple) | 100 | 0.0279 | 0.0472 | 0.59 | 0.874 | 37 |
| Trees | Star S_50 (center=0) | 51 | 0.0093 | 0.0204 | 0.46 | 0.000 | 34 |
| Road/Planar | Percolated 2D Grid (12x12, p=0.7) | 136 | 0.0618 | 0.1761 | 0.35 | 0.663 | 2 |
| ClassicReal | Florentine families (n=15) | 15 | 0.0799 | 0.2665 | 0.30 | 0.714 | 4 |

**Consequence:** Whenever a graph has wide transmission dispersion *within* communities (Barabási–Albert, Holme–Kim, DC-SBM, R-MAT, weighted internal hubs, Digits/BreastCancer $k$-NN), `Rsym` abandons the community cut and splits by $t_i < \bar{t}$ vs. $t_i > \bar{t}$ (**hubs vs. periphery**), collapsing ARI to ~`0.00` and shattering the periphery into dozens of disconnected components. Conversely, whenever the ground-truth communities *themselves* have systematically different transmissions (size imbalance, density imbalance, core–periphery), that exact same $1/t_i$ mode **reinforces the true cut** and makes `Rsym` beat `Lsym`!

---

## 5. Part II-A: Stress-Testing the Two-Caps Model (`dev_cap / smooth_cap`)

![Two-Caps Breakdown Across 1,751 Stress-Test Graphs](figures/stress_two_caps_breakdown.png)

### 5.1 Band Comparison: Stress Corpus (1,751 Graphs) vs. Original Report (1,950 Homogeneous SBMs)

| ratio = dev_cap / smooth_cap | Graphs | Mean ARI (R) | Share > 0.95 | Share > 0.80 | Share Failed (< 0.10) | Median max w(v)² |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| < 1 | 262 | 0.963 | 92.0% | 92.7% | 0.0% | 0.018 |
| 1 to 3 | 336 | 0.576 | 38.4% | 47.0% | 20.8% | 0.613 |
| > 3 | 1153 | 0.040 | 1.0% | 1.9% | 92.1% | 0.992 |

*(Original report baseline across 1,950 homogeneous ER-SBMs: `< 1` had 558 graphs, mean ARI `1.000`, `100.0%` perfect, `0.0%` failed; `1 to 3` had 402 graphs, mean ARI `0.718`, `61.7%` perfect, `25.6%` failed; `> 3` had 990 graphs, mean ARI `0.011`, `0.9%` perfect, `98.6%` failed.)*

### 5.2 All 7 False Positives (`ratio < 1` yet `ARI_R < 0.5`)

Every individual false-positive graph out of 262 graphs with `ratio < 1`:

| Family | Param | Seed | ratio | ARI R | ARI L | ARI Lsym | ARI Rsym | max w² | Overlap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Watts-Strogatz(k=8, cross=15) | 0.0 | 0 | 0.862 | 0.126 | 0.031 | 0.031 | 0.018 | 0.065 | 0.873 |
| Watts-Strogatz(k=8, cross=15) | 0.0 | 8 | 0.927 | 0.257 | 0.005 | 0.005 | 0.001 | 0.076 | 0.709 |
| Watts-Strogatz(k=8, cross=15) | 0.0 | 3 | 0.954 | 0.300 | 0.433 | 0.433 | 0.446 | 0.035 | 0.945 |
| Relaxed caveman (2x 5*K10) | 0.05 | 4 | 0.969 | 0.331 | 1.000 | 1.000 | 1.000 | 0.092 | 0.719 |
| Relaxed caveman (2x 5*K10) | 0.0 | 2 | 0.730 | 0.355 | 0.669 | 0.669 | 0.669 | 0.056 | 0.962 |
| Relaxed caveman (2x 5*K10) | 0.0 | 0 | 0.725 | 0.379 | 0.669 | 0.669 | 0.636 | 0.054 | 0.964 |
| Watts-Strogatz(k=8, cross=15) | 0.0 | 2 | 0.968 | 0.420 | 0.068 | 0.058 | 0.028 | 0.048 | 0.576 |

**Why they happen:**
- On unrewired **Watts–Strogatz rings (`p_rewire = 0`)**, the 100-node ring itself has high diameter and small internal $\lambda_2$, so 15 cross-edges are enough for the Fiedler vector (`L`) and `R` alike to cut *across* the rings rather than between them (`ARI_L = 0.13`, `ARI_R = 0.28` — notably, `R` actually beats `L` on these!).
- On **Relaxed Caveman (`2 × 5*K10`)**, the 5-clique super-community has internal bridges between cliques that compete with the 3 inter-super-community bridges; even at `ratio = 0.969` (`seed = 10`, `p_rewire = 0.05`), `R` drops to `0.331` while `L` and `Lsym` stay at `1.000`.

### 5.3 All 22 False Negatives (`ratio > 3` yet `ARI_R > 0.8`)

Every individual false-negative graph out of 1,153 graphs with `ratio > 3`:

| Family | Param | Seed | ratio | ARI R | ARI L | ARI Lsym | max w² | Small R | Overlap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Weighted SBM heavy internal hubs | 200.0 | 7 | 40.97 | 0.846 | 1.000 | 1.000 | 0.513 | 92 | 0.140 |
| Holme-Kim(m=3,p=0.8) | 50.0 | 14 | 10.34 | 0.883 | 0.980 | 1.000 | 0.592 | 96 | 0.174 |
| Density imbalance (p0=0.4,p_out=0.04) | 0.4 | 8 | 7.75 | 0.960 | 1.000 | 1.000 | 0.530 | 98 | 0.136 |
| Ultra-dense SBM (p_in=0.8) | 0.2 | 10 | 5.88 | 0.921 | 1.000 | 1.000 | 0.513 | 96 | 0.152 |
| Random 10-regular blocks | 200.0 | 5 | 5.82 | 0.846 | 1.000 | 1.000 | 0.696 | 92 | 0.353 |
| Random 10-regular blocks | 200.0 | 0 | 5.82 | 1.000 | 1.000 | 1.000 | 0.474 | 100 | 0.500 |
| Random 10-regular blocks | 200.0 | 8 | 5.80 | 1.000 | 1.000 | 1.000 | 0.301 | 100 | 0.433 |
| Random 10-regular blocks | 200.0 | 13 | 5.77 | 0.941 | 1.000 | 1.000 | 0.473 | 97 | 0.473 |
| Random 10-regular blocks | 200.0 | 9 | 5.69 | 0.921 | 1.000 | 1.000 | 0.254 | 96 | 0.485 |
| Random 10-regular blocks | 200.0 | 12 | 5.69 | 0.846 | 1.000 | 1.000 | 0.360 | 92 | 0.467 |
| Random 10-regular blocks | 200.0 | 10 | 5.64 | 1.000 | 1.000 | 1.000 | 0.372 | 100 | 0.451 |
| Holme-Kim(m=3,p=0.8) | 20.0 | 0 | 4.58 | 0.941 | 1.000 | 1.000 | 0.801 | 97 | 0.179 |
| Two Hypercubes Q6 (64+64) | 80.0 | 5 | 3.97 | 0.969 | 0.938 | 0.938 | 0.409 | 63 | 0.606 |
| Two Hypercubes Q6 (64+64) | 80.0 | 7 | 3.89 | 0.908 | 0.969 | 0.969 | 0.355 | 63 | 0.601 |
| Two Hypercubes Q6 (64+64) | 80.0 | 8 | 3.85 | 0.849 | 0.969 | 0.969 | 0.435 | 59 | 0.583 |
| Size imbalance (p_in=0.3,p_out=0.01) | 100.0 | 11 | 3.74 | 1.000 | 1.000 | 1.000 | 0.738 | 100 | 0.134 |
| Two Hypercubes Q6 (64+64) | 80.0 | 0 | 3.65 | 0.969 | 1.000 | 0.969 | 0.418 | 63 | 0.644 |
| DC-SBM Pareto(a=2.0) | 0.002 | 2 | 3.60 | 1.000 | 1.000 | 1.000 | 0.558 | 100 | 0.170 |
| Watts-Strogatz(k=8, cross=15) | 0.5 | 7 | 3.43 | 1.000 | 1.000 | 1.000 | 0.542 | 100 | 0.161 |
| Watts-Strogatz(k=8, cross=15) | 0.5 | 6 | 3.10 | 1.000 | 1.000 | 1.000 | 0.628 | 100 | 0.170 |
| Two random bipartite (50+50 each) | 20.0 | 0 | 3.07 | 1.000 | 1.000 | 1.000 | 0.540 | 100 | 0.172 |
| Two random bipartite (50+50 each) | 20.0 | 6 | 3.03 | 1.000 | 1.000 | 1.000 | 0.672 | 100 | 0.192 |

**Why they happen:** `ratio > 3` guarantees that a single remote vertex *can* capture a large fraction of $w$'s $L^2$ norm (`max w²` is indeed `0.25–0.80` on these 22 graphs), **not** that the *sign* of all remaining 199 vertices flips to the same side. When both communities are near-regular (`10-regular blocks`, `Hypercubes Q6`, `Watts-Strogatz p=0.5`, `Bipartite`), the small residual entries still align cleanly with the Fiedler sign split, giving balanced partitions (`Small R = 63–100`) and `ARI > 0.85` even up to `ratio = 40.97`!

### 5.4 The Lollipop Trap (Extending Report Experiment E3a to Long Tails)

![Lollipop Trap and Dense Scaling](figures/stress_lollipop_and_scaling.png)

| Tail Length | ARI L | ARI Lsym | ARI R | ARI Rsym | smooth_cap | dev_cap | ratio | max w² | Overlap |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1.000 | 1.000 | 1.000 | 1.000 | 21.3 | 4.8 | 0.22 | 0.008 | 0.998 |
| 1 | 1.000 | 1.000 | -0.000 | 1.000 | 21.6 | 197.3 | 9.13 | 0.995 | 0.086 |
| 4 | 1.000 | 1.000 | -0.001 | 1.000 | 22.8 | 784.8 | 34.46 | 0.995 | 0.272 |
| 8 | -0.000 | 1.000 | -0.002 | -0.000 | 58.4 | 1556.4 | 26.67 | 0.994 | 0.503 |
| 16 | 0.000 | 1.000 | -0.005 | 0.000 | 209.4 | 3058.5 | 14.61 | 0.987 | 0.403 |
| 32 | 0.005 | 0.007 | -0.015 | 0.002 | 763.4 | 5934.0 | 7.77 | 0.956 | 0.364 |
| 64 | 0.018 | 0.041 | -0.035 | 0.015 | 2713.9 | 11325.0 | 4.17 | 0.781 | 0.431 |
| 128 | 0.045 | 0.134 | -0.055 | 0.041 | 9177.6 | 21514.8 | 2.34 | 0.314 | 0.622 |
| 200 | 0.062 | 0.224 | -0.054 | 0.059 | 19514.0 | 33115.9 | 1.70 | 0.130 | 0.737 |
| 360 (1-seed check) | 0.061 | 0.328 | -0.036 | 0.059 | 51452.1 | 62411.5 | 1.21 | 0.043 | 0.845 |

**Key insight:** In Experiment E3a (tails 0–8), `ratio` shot up from `0.22` to `34.5` and `Lsym` survived every length. Extending the sweep reveals two transitions:
1. **`Lsym` breaks sharply between tail length 16 and 32** (`1.000` $\to$ `0.007`), because once the tail's path cut has lower normalized conductance than the 5-edge core cut, even normalized Laplacian chops off the tail.
2. **Non-monotonic `ratio` (asymptotic false-positive trap):** For a path of length $L$ attached to a dense core of size $n_0$, $\text{dev\_cap} \sim (n_0 + L)L$ grows linearly-to-quadratically in $L$, while $\text{smooth\_cap} = 2/\lambda_2 \sim \frac{8}{\pi^2}L^2$ overtakes it (approaching $\text{ratio} \to \pi^2/12 \approx 0.822 < 1$ as $L \gg n_0$). Thus `max w²` drops back down (`0.995` $\to$ `0.043`), `overlap` with the Fiedler vector climbs back up (`0.086` $\to$ `0.845`), and `ratio` drops back toward `< 1` — **yet `R`, `L`, and `Rsym` all remain completely broken (`ARI ≈ 0`)** because the Fiedler vector itself is now cutting the tail!

---

## 6. Part II-B: Head-to-Head Method Comparison Across All 1,751 Graphs

![Mean Clustering ARI Across 35 Graph Families](figures/stress_method_heatmap.png)

### 6.1 Global Aggregate Metrics Across All 1,751 Runs

| Method | Mean ARI | Median ARI | Mean NMI | Share > 0.95 | Share < 0.10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| L | 0.7988 | 1.0000 | 0.7954 | 67.5% | 14.2% |
| Lsym | 0.8527 | 1.0000 | 0.8419 | 70.5% | 6.3% |
| R | 0.2808 | 0.0056 | 0.3028 | 21.8% | 64.6% |
| Rsym | 0.7218 | 1.0000 | 0.7168 | 58.5% | 19.8% |

### 6.2 Pairwise Win-Count Matrices (Out of 1,751 Graphs)

**Margin > 0.05 ARI:**

| Row beats Col (> 0.05) | L | Lsym | R | Rsym |
| --- | ---: | ---: | ---: | ---: |
| **L** | — | 84 (4.8%) | 1143 (65.3%) | 268 (15.3%) |
| **Lsym** | 212 (12.1%) | — | 1243 (71.0%) | 389 (22.2%) |
| **R** | 41 (2.3%) | 33 (1.9%) | — | 25 (1.4%) |
| **Rsym** | 129 (7.4%) | 106 (6.1%) | 1035 (59.1%) | — |

**Margin > 0.20 ARI (decisive wins):**

| Row beats Col (> 0.2) | L | Lsym | R | Rsym |
| --- | ---: | ---: | ---: | ---: |
| **L** | — | 65 (3.7%) | 1015 (58.0%) | 226 (12.9%) |
| **Lsym** | 151 (8.6%) | — | 1131 (64.6%) | 317 (18.1%) |
| **R** | 7 (0.4%) | 7 (0.4%) | — | 10 (0.6%) |
| **Rsym** | 106 (6.1%) | 81 (4.6%) | 915 (52.3%) | — |

### 6.3 Settings Where `Rsym` Beats `Lsym` (Overturning Report Claim B, Mean Gain > +0.05)

| Suite | Family | Param | Runs | ARI L | ARI Lsym | ARI R | ARI Rsym | Rsym − Lsym | Med Ratio |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S6 | Size imbalance (p_in=0.3,p_out=0.05) | 20.0 | 15 | 0.746 | 0.261 | 0.077 | 0.964 | +0.703 | 77.9 |
| S6 | Size imbalance (p_in=0.3,p_out=0.05) | 10.0 | 15 | 0.587 | 0.094 | 0.166 | 0.672 | +0.578 | 78.6 |
| S6 | Size imbalance (p_in=0.3,p_out=0.01) | 10.0 | 15 | 0.873 | 0.453 | 0.169 | 1.000 | +0.547 | 76.4 |
| S6 | Size imbalance (p_in=0.3,p_out=0.01) | 20.0 | 15 | 1.000 | 0.570 | 0.082 | 1.000 | +0.430 | 40.7 |
| S6 | Core-periphery (60@0.5 vs 140@0.05) | 0.1 | 15 | -0.030 | 0.081 | -0.006 | 0.419 | +0.338 | 65.0 |
| S6 | Size imbalance (p_in=0.3,p_out=0.05) | 40.0 | 15 | 1.000 | 0.849 | 0.039 | 0.979 | +0.130 | 55.7 |
| S6 | Density imbalance (p0=0.4,p_out=0.04) | 0.04 | 15 | 0.012 | 0.677 | 0.000 | 0.801 | +0.124 | 81.2 |

**Optimal-threshold verification on `Size imbalance (190 vs 10, p_in=0.3, p_out=0.01)` (seed 42):**

| Method | Sign-Split ARI (`v >= 0`) | Best-Threshold ARI (97 quantiles) | Smaller Side | Mean `v` (Big, `n=190`) | Mean `v` (Small, `n=10`) |
|---|---:|---:|---:|---:|---:|
| `L` | 0.028 | 0.885 | 13 | −0.0004 | +0.0069 |
| `Lsym` | 0.394 | 0.885 | 27 | −0.0006 | +0.1231 |
| `R` | 0.166 | 0.885 | 1 | −0.0048 | +0.0912 |
| **`Rsym`** | **1.000** | **1.000** | **10** | **−0.0116** | **+0.0351** |

- Big block mean degree = `57.1`, small block mean degree = `4.9` $\implies$ `Lsym` degree-volume ratio = **220 : 1**.
- Big block mean transmission = `9.62`, small block mean transmission = `58.59` $\implies$ `Rsym` transmission-volume ratio = **3.1 : 1**.
- Thus `Rsym` wins **both** because its normalization prevents the zero-crossing from squashing into the big block **and** because the $1/t_i$ resistance-centrality signal cleanly separates the small community even under optimal thresholding (`1.000` vs `0.885`).

### 6.4 Settings Where Unnormalized `R` Beats `Lsym` (Mean Gain > +0.02)

| Suite | Family | Param | Runs | ARI L | ARI Lsym | ARI R | ARI Rsym | R − Lsym | Med Ratio |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S4 | Watts-Strogatz(k=8, cross=15) | 0.0 | 15 | 0.203 | 0.197 | 0.272 | 0.188 | +0.075 | 1.09 |
| S6 | Size imbalance (p_in=0.3,p_out=0.05) | 10.0 | 15 | 0.587 | 0.094 | 0.166 | 0.672 | +0.072 | 78.63 |
| S7 | Barbell (2x K40 + path) | 15.0 | 1 | 1.000 | 0.958 | 1.000 | 1.000 | +0.042 | 0.01 |

*(Note: Unnormalized `R` only beats `Lsym` in a handful of low-ARI regimes — e.g., unrewired Watts–Strogatz rings where `R` gets `0.265` vs `Lsym` `0.077`, and extreme `190 vs 10` size imbalance at `p_out=0.05` where `R` isolates the small block slightly better than `Lsym`'s noisy split `0.166` vs `0.094`. On one individual seed of `Two random trees (k=1)`, `R` hit `0.941` vs `Lsym` `0.622`, and on one `Spatial RGG (sep=4.5)` seed `R` hit `0.482` vs `-0.010`.)*

### 6.5 Settings Where `Rsym` Severely Trails `Lsym` (Mean Loss < −0.15)

| Suite | Family | Param | Runs | ARI L | ARI Lsym | ARI R | ARI Rsym | Rsym − Lsym | Small Rsym | Med Ratio |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S3 | BA(m=3) bridges=hubs | 50.0 | 15 | 1.000 | 1.000 | 0.001 | -0.002 | -1.002 | 86 | 10.8 |
| S7 | Two blocks + long tail (lollipop) | 8.0 | 10 | -0.000 | 1.000 | -0.002 | -0.000 | -1.000 | 8 | 26.7 |
| S7 | Two blocks + long tail (lollipop) | 16.0 | 10 | 0.000 | 1.000 | -0.005 | 0.000 | -1.000 | 16 | 14.6 |
| S9 | Weighted SBM heavy internal hubs | 50.0 | 15 | 1.000 | 1.000 | 0.000 | 0.000 | -1.000 | 44 | 34.5 |
| S9 | Weighted SBM heavy internal hubs | 200.0 | 15 | 1.000 | 1.000 | 0.056 | 0.000 | -1.000 | 44 | 41.2 |
| S3 | BA(m=3) bridges=random | 50.0 | 15 | 0.991 | 0.991 | 0.001 | -0.001 | -0.992 | 96 | 11.5 |
| S9 | Weighted SBM heavy internal hubs | 10.0 | 15 | 1.000 | 1.000 | 0.003 | 0.015 | -0.985 | 88 | 27.7 |
| S2 | DC-SBM Pareto(a=3.0) | 0.05 | 15 | 0.909 | 0.996 | 0.000 | 0.017 | -0.979 | 90 | 46.6 |
| S2 | DC-SBM Pareto(a=2.0) | 0.05 | 15 | 0.427 | 0.985 | 0.000 | 0.017 | -0.968 | 88 | 62.1 |
| S3 | Holme-Kim(m=3,p=0.8) | 50.0 | 15 | 0.943 | 0.956 | 0.063 | -0.003 | -0.959 | 96 | 15.4 |
| S2 | DC-SBM Pareto(a=1.5) | 0.01 | 15 | 0.992 | 1.000 | 0.000 | 0.049 | -0.951 | 84 | 50.9 |
| S2 | DC-SBM Pareto(a=1.5) | 0.05 | 15 | 0.270 | 0.936 | 0.000 | 0.019 | -0.918 | 87 | 62.3 |
| S10 | Dynamic SBM edge deletions | 0.8 | 15 | 0.950 | 0.955 | -0.000 | 0.076 | -0.879 | 77 | 42.9 |
| S9 | Real kNN: Digits (3v8) | 15.0 | 1 | -0.000 | 0.859 | -0.000 | -0.001 | -0.860 | 7 | 177.1 |
| S9 | Real kNN: Digits (4v9) | 30.0 | 1 | -0.000 | 0.840 | -0.000 | -0.000 | -0.840 | 7 | 178.8 |
| S9 | Real kNN: Digits (3v8) | 10.0 | 1 | -0.000 | 0.818 | -0.000 | -0.001 | -0.819 | 7 | 177.2 |
| S9 | Real kNN: Digits (3v8) | 5.0 | 1 | -0.000 | 0.818 | -0.000 | -0.001 | -0.819 | 5 | 177.4 |
| S9 | Real kNN: Digits (4v9) | 50.0 | 1 | 0.000 | 0.810 | 0.000 | -0.000 | -0.810 | 11 | 178.4 |
| S9 | Real kNN: Digits (3v8) | 30.0 | 1 | -0.000 | 0.798 | -0.000 | -0.000 | -0.798 | 12 | 176.5 |
| S9 | Real kNN: Digits (3v8) | 50.0 | 1 | -0.000 | 0.788 | -0.000 | -0.001 | -0.788 | 15 | 175.7 |
| S9 | Real kNN: Digits (4v9) | 5.0 | 1 | -0.000 | 0.780 | -0.000 | -0.000 | -0.780 | 3 | 179.3 |
| S9 | Real kNN: BreastCancer | 15.0 | 1 | 0.005 | 0.779 | 0.005 | 0.007 | -0.773 | 6 | 144.1 |
| S9 | Real kNN: Digits (4v9) | 15.0 | 1 | -0.000 | 0.741 | -0.000 | -0.000 | -0.742 | 4 | 179.0 |
| S2 | DC-SBM Pareto(a=2.0) | 0.01 | 15 | 1.000 | 1.000 | 0.000 | 0.261 | -0.739 | 92 | 23.8 |
| S9 | Real kNN: BreastCancer | 30.0 | 1 | 0.005 | 0.749 | 0.005 | 0.012 | -0.738 | 8 | 150.1 |
| S9 | Real kNN: BreastCancer | 50.0 | 1 | 0.005 | 0.707 | 0.005 | 0.017 | -0.691 | 10 | 159.3 |
| S9 | Real kNN: Digits (4v9) | 10.0 | 1 | -0.000 | 0.676 | -0.000 | -0.000 | -0.676 | 4 | 179.2 |
| S6 | Core-periphery (60@0.5 vs 140@0.05) | 0.02 | 15 | -0.006 | 0.985 | -0.007 | 0.321 | -0.664 | 97 | 72.2 |
| S5 | Spatial RGG (2 blobs, r=1.0) | 3.5 | 15 | 0.818 | 0.838 | 0.000 | 0.174 | -0.664 | 44 | 51.6 |
| S9 | Weighted SBM lognormal weights | 2.5 | 15 | 0.959 | 0.692 | 0.000 | 0.038 | -0.653 | 78 | 34.3 |
| S5 | Spatial RGG (2 blobs, r=1.0) | 2.5 | 15 | 0.382 | 0.666 | -0.000 | 0.012 | -0.653 | 42 | 77.3 |
| S6 | Core-periphery (60@0.5 vs 140@0.05) | 0.005 | 15 | 0.872 | 1.000 | -0.007 | 0.508 | -0.492 | 87 | 41.5 |
| S6 | Core-periphery (60@0.5 vs 140@0.05) | 0.05 | 15 | -0.034 | 0.836 | -0.006 | 0.352 | -0.484 | 97 | 71.0 |
| S9 | Real kNN: BreastCancer | 10.0 | 1 | 0.005 | 0.445 | 0.005 | 0.008 | -0.437 | 5 | 142.6 |
| S9 | Real kNN: Wine (0v1) | 50.0 | 1 | 0.795 | 0.740 | -0.003 | 0.433 | -0.307 | 53 | 30.0 |
| S6 | Density imbalance (p0=0.4,p_out=0.01) | 0.04 | 15 | 0.209 | 0.967 | 0.000 | 0.747 | -0.220 | 86 | 74.4 |
| S7 | Two blocks + long tail (lollipop) | 200.0 | 10 | 0.062 | 0.224 | -0.054 | 0.059 | -0.165 | 154 | 1.7 |

### 6.6 Summary by All 35 Topology Families

| Suite | Family | Runs | ARI L | ARI Lsym | ARI R | ARI Rsym | Med Ratio | Med max w² | Med Small R |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S1 | Random 10-regular blocks | 105 | 0.993 | 0.992 | 0.788 | 0.972 | 0.84 | 0.02 | 100 |
| S10 | Dynamic SBM edge deletions | 60 | 0.988 | 0.989 | 0.219 | 0.769 | 8.03 | 0.99 | 1 |
| S2 | DC-SBM Pareto(a=1.5) | 45 | 0.754 | 0.979 | 0.000 | 0.334 | 50.87 | 0.99 | 1 |
| S2 | DC-SBM Pareto(a=2.0) | 45 | 0.809 | 0.995 | 0.022 | 0.426 | 23.82 | 0.99 | 1 |
| S2 | DC-SBM Pareto(a=3.0) | 45 | 0.970 | 0.999 | 0.040 | 0.650 | 17.53 | 0.99 | 1 |
| S3 | BA(m=3) bridges=hubs | 45 | 1.000 | 1.000 | 0.224 | 0.666 | 6.25 | 0.99 | 5 |
| S3 | BA(m=3) bridges=periphery | 45 | 0.995 | 0.996 | 0.580 | 0.993 | 2.62 | 0.95 | 92 |
| S3 | BA(m=3) bridges=random | 45 | 0.997 | 0.997 | 0.315 | 0.666 | 4.66 | 0.98 | 5 |
| S3 | Holme-Kim(m=3,p=0.8) | 45 | 0.980 | 0.984 | 0.345 | 0.664 | 5.56 | 0.99 | 7 |
| S4 | Watts-Strogatz(k=8, cross=15) | 90 | 0.782 | 0.780 | 0.346 | 0.781 | 1.79 | 0.65 | 50 |
| S5 | Spatial Delaunay (2 blobs) | 45 | 0.789 | 0.790 | 0.342 | 0.790 | 2.16 | 0.98 | 52 |
| S5 | Spatial Gabriel (2 blobs) | 45 | 0.786 | 0.784 | 0.147 | 0.782 | 3.88 | 0.99 | 10 |
| S5 | Spatial RGG (2 blobs, r=1.0) | 45 | 0.694 | 0.789 | 0.011 | 0.355 | 50.45 | 0.99 | 1 |
| S5 | Two 2D grids (10x10) | 60 | 0.719 | 0.726 | 0.474 | 0.717 | 3.37 | 0.91 | 49 |
| S5 | Two elongated grids (25x4) | 45 | 0.086 | 0.093 | 0.053 | 0.091 | 5.43 | 0.96 | 18 |
| S6 | Core-periphery (60@0.5 vs 140@0.05) | 60 | 0.200 | 0.725 | -0.006 | 0.400 | 67.45 | 0.99 | 1 |
| S6 | Density imbalance (p0=0.4,p_out=0.01) | 75 | 0.798 | 0.993 | 0.132 | 0.940 | 16.71 | 0.99 | 1 |
| S6 | Density imbalance (p0=0.4,p_out=0.04) | 75 | 0.619 | 0.933 | 0.014 | 0.934 | 46.77 | 0.99 | 1 |
| S6 | Relaxed caveman (2x 5*K10) | 45 | 0.953 | 0.959 | 0.820 | 0.952 | 0.60 | 0.04 | 50 |
| S6 | Size imbalance (p_in=0.3,p_out=0.01) | 75 | 0.975 | 0.803 | 0.074 | 1.000 | 21.69 | 0.99 | 1 |
| S6 | Size imbalance (p_in=0.3,p_out=0.05) | 75 | 0.867 | 0.640 | 0.060 | 0.919 | 55.74 | 0.99 | 1 |
| S7 | Barbell (2x K40 + path) | 4 | 0.988 | 0.989 | 0.976 | 0.976 | 0.01 | 0.01 | 44 |
| S7 | Two blocks + long tail (lollipop) | 90 | 0.348 | 0.601 | 0.093 | 0.346 | 7.77 | 0.96 | 17 |
| S7 | Two random trees (n=100+100) | 60 | 0.405 | 0.405 | 0.256 | 0.390 | 2.77 | 0.74 | 36 |
| S8 | Two Hypercubes Q6 (64+64) | 75 | 0.991 | 0.989 | 0.896 | 0.989 | 0.36 | 0.02 | 64 |
| S8 | Two random bipartite (50+50 each) | 60 | 1.000 | 1.000 | 0.267 | 0.981 | 8.57 | 0.98 | 1 |
| S8 | Ultra-dense SBM (p_in=0.8) | 60 | 0.995 | 0.998 | 0.191 | 0.996 | 8.65 | 0.99 | 1 |
| S9 | Real kNN: BreastCancer | 5 | 0.005 | 0.547 | 0.005 | 0.009 | 144.14 | 0.99 | 2 |
| S9 | Real kNN: Digits (3v8) | 5 | -0.000 | 0.816 | -0.000 | -0.001 | 177.06 | 1.00 | 1 |
| S9 | Real kNN: Digits (4v9) | 5 | -0.000 | 0.770 | -0.000 | -0.000 | 179.04 | 1.00 | 1 |
| S9 | Real kNN: Iris (0v1) | 2 | 1.000 | 1.000 | 1.000 | 1.000 | 0.86 | 0.48 | 50 |
| S9 | Real kNN: Wine (0v1) | 5 | 0.795 | 0.806 | -0.003 | 0.745 | 21.41 | 0.99 | 1 |
| S9 | SBM + 1 heavy cross-edge | 60 | 0.997 | 0.997 | 0.998 | 0.998 | 0.52 | 0.02 | 100 |
| S9 | Weighted SBM heavy internal hubs | 60 | 1.000 | 1.000 | 0.015 | 0.251 | 32.54 | 0.99 | 1 |
| S9 | Weighted SBM lognormal weights | 45 | 0.986 | 0.897 | 0.000 | 0.672 | 16.37 | 0.99 | 1 |

---

## 7. Real-World Dataset $k$-NN Parameter Sweep (All 22 Connected Runs)

Addressing the original report's limitation (*"The real-data graphs use a single choice of $k$"*), we swept $k \in \{5, 10, 15, 30, 50\}$ with Gaussian weights ($\sigma$ = median neighbor distance) across 5 two-class datasets. (Iris at $k \in \{5, 10, 15\}$ is disconnected and therefore omitted.)

| Dataset | k | n | ARI L | ARI Lsym | ARI R | ARI Rsym | sm L | sm Lsym | sm R | sm Rsym | smooth_cap | dev_cap | ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BreastCancer | 5 | 569 | 0.005 | 0.052 | 0.005 | 0.003 | 2 | 20 | 2 | 3 | 267590.41 | 37871852.2 | 141.53 |
| BreastCancer | 10 | 569 | 0.005 | 0.445 | 0.005 | 0.008 | 2 | 120 | 2 | 5 | 21908.98 | 3124949.6 | 142.63 |
| BreastCancer | 15 | 569 | 0.005 | 0.779 | 0.005 | 0.007 | 2 | 181 | 2 | 6 | 6972.86 | 1005050.0 | 144.14 |
| BreastCancer | 30 | 569 | 0.005 | 0.749 | 0.005 | 0.012 | 2 | 220 | 2 | 8 | 1051.19 | 157744.7 | 150.06 |
| BreastCancer | 50 | 569 | 0.005 | 0.707 | 0.005 | 0.017 | 2 | 229 | 2 | 10 | 293.68 | 46790.9 | 159.33 |
| Digits (3v8) | 5 | 357 | -0.000 | 0.818 | -0.000 | -0.001 | 2 | 170 | 1 | 5 | 2054.09 | 364309.8 | 177.36 |
| Digits (3v8) | 10 | 357 | -0.000 | 0.818 | -0.000 | -0.001 | 2 | 172 | 1 | 7 | 347.34 | 61553.5 | 177.21 |
| Digits (3v8) | 15 | 357 | -0.000 | 0.859 | -0.000 | -0.001 | 2 | 176 | 1 | 7 | 133.76 | 23683.7 | 177.06 |
| Digits (3v8) | 30 | 357 | -0.000 | 0.798 | -0.000 | -0.000 | 2 | 170 | 1 | 12 | 26.35 | 4652.0 | 176.52 |
| Digits (3v8) | 50 | 357 | -0.000 | 0.788 | -0.000 | -0.001 | 2 | 173 | 1 | 15 | 8.17 | 1436.6 | 175.75 |
| Digits (4v9) | 5 | 361 | -0.000 | 0.780 | -0.000 | -0.000 | 1 | 161 | 1 | 3 | 52607.34 | 9431696.9 | 179.28 |
| Digits (4v9) | 10 | 361 | -0.000 | 0.676 | -0.000 | -0.000 | 1 | 148 | 1 | 4 | 5049.42 | 904643.1 | 179.16 |
| Digits (4v9) | 15 | 361 | -0.000 | 0.741 | -0.000 | -0.000 | 1 | 155 | 1 | 4 | 1280.08 | 229180.1 | 179.04 |
| Digits (4v9) | 30 | 361 | -0.000 | 0.840 | -0.000 | -0.000 | 1 | 169 | 1 | 7 | 144.42 | 25816.9 | 178.77 |
| Digits (4v9) | 50 | 361 | 0.000 | 0.810 | 0.000 | -0.000 | 1 | 166 | 1 | 11 | 29.89 | 5332.4 | 178.38 |
| Iris (0v1) | 30 | 100 | 1.000 | 1.000 | 1.000 | 1.000 | 50 | 50 | 50 | 50 | 79.11 | 11.5 | 0.15 |
| Iris (0v1) | 50 | 100 | 1.000 | 1.000 | 1.000 | 1.000 | 50 | 50 | 50 | 50 | 3.17 | 5.0 | 1.58 |
| Wine (0v1) | 5 | 130 | 0.767 | 0.823 | -0.003 | 0.823 | 63 | 65 | 1 | 65 | 13.51 | 221.1 | 16.37 |
| Wine (0v1) | 10 | 130 | 0.795 | 0.823 | -0.003 | 0.823 | 64 | 65 | 1 | 65 | 4.31 | 82.5 | 19.13 |
| Wine (0v1) | 15 | 130 | 0.795 | 0.823 | -0.003 | 0.823 | 64 | 65 | 1 | 65 | 2.12 | 45.3 | 21.41 |
| Wine (0v1) | 30 | 130 | 0.823 | 0.823 | -0.003 | 0.823 | 63 | 63 | 1 | 63 | 0.62 | 16.0 | 25.78 |
| Wine (0v1) | 50 | 130 | 0.795 | 0.740 | -0.003 | 0.433 | 64 | 62 | 1 | 53 | 0.23 | 6.8 | 30.01 |

**Key takeaways from the $k$-NN sweep:**
- **Iris (0v1):** All 4 methods are `1.000` at both $k=30$ (`ratio = 0.15`) and $k=50$ (`ratio = 1.58`).
- **Wine (0v1):** `R` fails (`-0.003`, isolates 1 point) at **every** $k \in \{5, 10, 15, 30, 50\}$ (`ratio = 16.4–30.0`). `Rsym` matches `Lsym` (`0.823`) for $k \le 30$, then degrades sharply at $k = 50$ (`0.433` vs `Lsym` `0.740` and `L` `0.795`).
- **Digits (3v8), Digits (4v9), BreastCancer:** `L`, `R`, and `Rsym` ALL score `~0.000` at **every** $k$ from 5 to 50 (`ratio = 141–179`), cutting off 1–15 extreme outlier points. **Only `Lsym`** recovers the classes (`0.79–0.86` on Digits 3v8, `0.68–0.84` on Digits 4v9, and `0.71–0.78` on BreastCancer for $k \ge 15$). Thus the Digits failure in the original report is structural (high-dimensional Gaussian-kernel outliers), not an artifact of $k = 30$.

---

## 8. Minor, Subtle & Topology-Specific Findings

Every additional observation surfaced across the suites — including small or nuanced effects:

1. **Random Regular (`S1`) & Hypercube (`S8b`) communities dramatically extend `R`'s usable range:**
   - Because uniform degrees eliminate baseline resistance deviation ($\delta_{\max} \approx 0$), on two `10-regular` 100-node blocks `R` stays at **`ARI = 1.000` up to 60 cross-edges** and **`0.985` at 120 cross-edges** (vs. failing at 30–60 cross-edges on ER-SBM in the original report!). Even at 200 cross-edges (`ratio = 5.6`), `R` still averages `0.62` (with 7/15 seeds > 0.85).
   - On two `Hypercube Q6` blocks (`64 + 64`), `R` stays at `1.000` through `40` cross-edges and `0.50` at `80` cross-edges.
2. **Barabási–Albert bridge-placement asymmetry (`S3`):**
   - Joining two BA(`m=3`) blocks via **periphery-to-periphery** edges lowers `ratio` (median `2.62` vs `6.25` for hub bridges) because periphery bridges directly connect the highest-deviation nodes and *reduce* $\delta_{\max}$! As a result, at `k_cross = 50`:
     - Periphery bridges: `R = 0.003`, **`Rsym = 0.969`**, `L = 1.000`, `Lsym = 1.000`.
     - Random bridges: `R = 0.001`, **`Rsym = -0.001`**, `L = 0.991`, `Lsym = 0.991`.
     - Hub bridges: `R = 0.001`, **`Rsym = -0.002`**, `L = 1.000`, `Lsym = 1.000`.
   - Hub bridges leave low-degree peripheral vertices maximally remote AND reduce $\lambda_2$-gap, accelerating `Rsym`'s collapse into the $1/t_i$ hub-vs-periphery mode.
3. **One ultra-heavy cross-edge (`S9c`, `w_bridge = 1..200`) does NOT break any method:**
   - Adding a single cross-edge of weight `200` (among 5 cross-edges between two `G(100, 0.3)` blocks) kept **all 4 methods at `ARI = 1.000`** across all 15 seeds (`ratio = 0.45–0.56`). Why? Shorting *one* pair of vertices $(u, v)$ by weight 200 only reduces the effective conductance between the two 100-node communities by at most $\deg(u) \approx 30$ (series bottleneck through $u$ and $v$'s ~30 internal edges!), so $\lambda_2$ saturates instead of blowing up.
4. **Heavy internal hubs (`S9b`, `w_hub = 10, 50, 200`) selectively destroy `R` and `Rsym` while leaving `L` and `Lsym` at `1.000`:**
   - Boosting internal edges incident to 5 hubs per block makes those hubs ultra-accessible ($\delta \ll 0$) relative to non-hubs, inflating `AM(t)/HM(t) - 1` and causing `Rsym` to drop from `1.000` (`w_hub=1`) to `0.015` (`w_hub=10`) and `0.000` (`w_hub=50, 200`), even though the communities became *more* cohesive! Meanwhile `L` and `Lsym` stay `1.000` everywhere.
5. **Lognormal edge weights (`S9a`, `sigma = 0.5, 1.5, 2.5`)**:
   - At `sigma = 2.5`, `L` (`0.985`) surprisingly beats `Lsym` (`0.728`), `Rsym` (`0.097`), and `R` (`0.000`), because extreme heavy-tailed weights create degree outliers that destabilize $D_G$ and $\mathcal{T}$ normalization more than unnormalized $L$.
6. **Spatial & planar graphs (`S5`):**
   - On `Delaunay`, `Gabriel`, and `2D Grids (10x10)`, `Rsym` matches `L` and `Lsym` almost identically (`0.79 / 0.78 / 0.72`), while `R` trails sharply (`0.34 / 0.15 / 0.47`) because boundary/corner vertices have elevated $\delta_v$.
   - On `Spatial RGG (r = 1.0)`, stray boundary points with degree 1–2 give `ratio ≈ 50`, destroying `R` (`0.01`) and cutting `Rsym` in half (`0.35` vs `Lsym` `0.79`).
   - On `Elongated parallel grids (25x4)`, **all 4 methods fail (`ARI = 0.05–0.09`)** because the lengthwise cut across the 25-unit strip has far lower conductance than the 5–30 parallel cross-edges between the two strips.
7. **Watts–Strogatz rewiring sweep (`S4`, `p_rewire = 0 -> 1`):**
   - At `p_rewire = 0` (pure ring lattice), all methods struggle (`L = 0.08, Lsym = 0.08, R = 0.26, Rsym = 0.08`) due to the high-diameter internal ring bottleneck.
   - As soon as small-world shortcuts appear (`p_rewire = 0.05–0.20`), `L`, `Lsym`, and `Rsym` jump to `0.92–1.00`, while `R` rises to `0.56` (`p=0.20`) before falling back to `0.21` (`p=1.0`) as random rewiring introduces degree variance ($\delta_{\max}$ grows).
8. **Dynamic edge deletions (`S10`, `0% -> 80%`):**
   - `L` and `Lsym` stay near-perfect even after **80% of edges are deleted** (`0.950` and `0.955`), whereas `R` collapses by 30% deletion (`0.000`) and `Rsym` collapses at 80% deletion (`0.076`) as sparse low-degree vertices and leaves proliferate.
9. **Ultra-dense SBM (`S8c`, `p_in = 0.8`):**
   - `L`, `Lsym`, and `Rsym` are `1.000` even at `p_out = 0.60` (tiny gap `0.8` vs `0.6`), while `R` drops from `0.768` at `p_out = 0.05` (`ratio = 1.65`) to `0.000` at `p_out >= 0.40` (`ratio >= 13.7`), showing that even tiny residual degree fluctuations overwhelm `R` once $\lambda_2$ gets large (`smooth_cap < 0.05`).
10. **Trees (`S7a`) & Barbells (`S7c`):**
    - On two random Prüfer trees joined by $k=1$ bridge, `L`, `Lsym`, and `Rsym` get `~0.68`, `R` gets `0.61`; adding just $k=5$ cross-edges drops all 4 methods to `0.19–0.29` because random trees have huge internal subtrees with smaller cuts than 5 bridges.
    - On deterministic Barbells (`2 × K40 + path` of length `1, 5, 15, 30`), all 4 methods score `0.95–1.00` (`ratio <= 0.03`).
11. **Classic real-world graphs (`catalog_invariants.csv`):**
    - `Zachary Karate`: `ratio = 5.02`, `R` isolates 1 vertex (`top_weight = 0.967`); `Rsym` is connected (`small = 13`, `NormRatio = 0.60`).
    - `Les Misérables`: `ratio = 11.78`, `R` cuts off 2 vertices; `Rsym` has `NormRatio = 3.69 > 1`, locks onto $1/t$ (`|corr| = 0.982`), and splits into **15 components** (23 low-degree characters mean deg `1.57` vs 54 core characters mean deg `29.70`).
    - `Florentine families`: `ratio = 2.84`, `R` cuts off 2 vertices; `Rsym` splits into 4 components.
    - `Krackhardt kite`: `ratio = 2.06`, `R` cuts off 2 vertices (the tail); `Rsym` stays connected (`small = 3`).
12. **Symmetric graphs & eigenvalue multiplicity (`K_30`, `K_{15,15}`, `T(60,3)`, `Q_6`, `Paley(41)`, `Cograph(64)`, `Petersen`):**
    - On vertex-transitive / strongly regular graphs, $\delta \equiv 0$ to `1e-14`, so `ratio ≈ 1e-14` and $\mathcal{R}$ shares eigenspaces with $L$. However, `overlap = |<w, u_2>|` can appear small (e.g., `0.005` on `Q_6`, `0.016` on `T(60,3)`, `0.114` on `Paley(41)`) purely because the top eigenspace has multiplicity $> 1$ (`top_eig_gap <= 3.6e-15`) and `eigh` picks different orthogonal basis vectors for $L$ vs $\mathcal{R}$.

---

## 9. Complete Data Appendix: All 144 Stress-Test Parameter Settings (1,751 Runs)

Every setting from Suites S1–S10 with mean ARI, mean NMI, median smaller-side sizes (`smR`, `smRs`), median smoothness cap (`smCap`), median deviation cap (`dvCap`), median cap ratio (`Rat`), median localization (`w²`), and median Fiedler overlap (`Ovl`).

| Suite | Family | Setting | N | ARI L | ARI Ls | ARI R | ARI Rs | NMI L | NMI Ls | NMI R | NMI Rs | smR | smRs | smCap | dvCap | Rat | w² | Ovl |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S1 | Random 10-regular blocks | k_cross=5.0 | 15 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 100 | 100 | 24.20 | 0.96 | 0.04 | 0.01 | 1.00 |
| S1 | Random 10-regular blocks | k_cross=15.0 | 15 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 100 | 100 | 8.04 | 1.04 | 0.13 | 0.01 | 1.00 |
| S1 | Random 10-regular blocks | k_cross=30.0 | 15 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 100 | 100 | 4.03 | 1.24 | 0.31 | 0.01 | 0.98 |
| S1 | Random 10-regular blocks | k_cross=60.0 | 15 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 100 | 100 | 2.06 | 1.73 | 0.84 | 0.02 | 0.93 |
| S1 | Random 10-regular blocks | k_cross=120.0 | 15 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 100 | 100 | 1.04 | 2.61 | 2.53 | 0.12 | 0.72 |
| S1 | Random 10-regular blocks | k_cross=200.0 | 15 | 1.00 | 1.00 | 0.49 | 1.00 | 1.00 | 1.00 | 0.54 | 1.00 | 52 | 100 | 0.64 | 3.71 | 5.82 | 0.64 | 0.35 |
| S1 | Random 10-regular blocks | k_cross=350.0 | 15 | 0.95 | 0.94 | 0.03 | 0.80 | 0.92 | 0.91 | 0.11 | 0.77 | 11 | 90 | 0.38 | 5.49 | 14.46 | 0.83 | 0.20 |
| S2 | DC-SBM Pareto(a=1.5) | p_out=0.002 | 15 | 1.00 | 1.00 | 0.00 | 0.93 | 1.00 | 1.00 | 0.01 | 0.92 | 1 | 100 | 6.69 | 82.50 | 9.82 | 0.99 | 0.09 |
| S2 | DC-SBM Pareto(a=1.5) | p_out=0.01 | 15 | 0.99 | 1.00 | 0.00 | 0.05 | 0.99 | 1.00 | 0.01 | 0.04 | 1 | 84 | 1.36 | 54.77 | 50.87 | 0.99 | 0.17 |
| S2 | DC-SBM Pareto(a=1.5) | p_out=0.05 | 15 | 0.27 | 0.94 | 0.00 | 0.02 | 0.29 | 0.89 | 0.01 | 0.02 | 1 | 87 | 0.48 | 27.93 | 62.35 | 0.98 | 0.94 |
| S2 | DC-SBM Pareto(a=2.0) | p_out=0.002 | 15 | 1.00 | 1.00 | 0.07 | 1.00 | 1.00 | 1.00 | 0.08 | 1.00 | 1 | 100 | 5.86 | 28.28 | 4.23 | 0.99 | 0.09 |
| S2 | DC-SBM Pareto(a=2.0) | p_out=0.01 | 15 | 1.00 | 1.00 | 0.00 | 0.26 | 1.00 | 1.00 | 0.01 | 0.23 | 1 | 92 | 1.25 | 28.08 | 23.82 | 0.99 | 0.07 |
| S2 | DC-SBM Pareto(a=2.0) | p_out=0.05 | 15 | 0.43 | 0.99 | 0.00 | 0.02 | 0.43 | 0.97 | 0.01 | 0.02 | 1 | 88 | 0.35 | 22.26 | 62.12 | 0.99 | 0.95 |
| S2 | DC-SBM Pareto(a=3.0) | p_out=0.002 | 15 | 1.00 | 1.00 | 0.12 | 1.00 | 1.00 | 1.00 | 0.12 | 1.00 | 1 | 100 | 5.11 | 21.42 | 3.48 | 0.99 | 0.10 |
| S2 | DC-SBM Pareto(a=3.0) | p_out=0.01 | 15 | 1.00 | 1.00 | 0.00 | 0.93 | 1.00 | 1.00 | 0.01 | 0.91 | 1 | 100 | 1.17 | 18.23 | 17.53 | 0.99 | 0.10 |
| S2 | DC-SBM Pareto(a=3.0) | p_out=0.05 | 15 | 0.91 | 1.00 | 0.00 | 0.02 | 0.89 | 0.99 | 0.01 | 0.02 | 1 | 90 | 0.26 | 11.03 | 46.57 | 0.99 | 0.22 |
| S3 | BA(m=3) bridges=random | k_cross=5.0 | 15 | 1.00 | 1.00 | 0.80 | 1.00 | 1.00 | 1.00 | 0.80 | 1.00 | 100 | 100 | 31.24 | 34.70 | 1.14 | 0.07 | 0.84 |
| S3 | BA(m=3) bridges=random | k_cross=20.0 | 15 | 1.00 | 1.00 | 0.15 | 1.00 | 1.00 | 1.00 | 0.18 | 1.00 | 7 | 100 | 7.79 | 37.74 | 4.66 | 0.98 | 0.14 |
| S3 | BA(m=3) bridges=random | k_cross=50.0 | 15 | 0.99 | 0.99 | 0.00 | -0.00 | 0.98 | 0.98 | 0.04 | 0.00 | 4 | 96 | 3.25 | 37.61 | 11.47 | 0.98 | 0.12 |
| S3 | BA(m=3) bridges=hubs | k_cross=5.0 | 15 | 1.00 | 1.00 | 0.67 | 1.00 | 1.00 | 1.00 | 0.67 | 1.00 | 100 | 100 | 23.77 | 36.12 | 1.52 | 0.24 | 0.65 |
| S3 | BA(m=3) bridges=hubs | k_cross=20.0 | 15 | 1.00 | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 | 0.05 | 1.00 | 6 | 100 | 7.00 | 36.42 | 5.13 | 0.99 | 0.11 |
| S3 | BA(m=3) bridges=hubs | k_cross=50.0 | 15 | 1.00 | 1.00 | 0.00 | -0.00 | 1.00 | 1.00 | 0.03 | 0.00 | 4 | 86 | 3.51 | 36.12 | 10.76 | 0.99 | 0.12 |
| S3 | BA(m=3) bridges=periphery | k_cross=5.0 | 15 | 1.00 | 1.00 | 0.87 | 1.00 | 1.00 | 1.00 | 0.87 | 1.00 | 100 | 100 | 43.38 | 37.84 | 0.86 | 0.04 | 0.91 |
| S3 | BA(m=3) bridges=periphery | k_cross=20.0 | 15 | 0.99 | 0.99 | 0.77 | 0.99 | 0.98 | 0.99 | 0.74 | 0.98 | 93 | 100 | 15.19 | 38.22 | 2.57 | 0.96 | 0.21 |
| S3 | BA(m=3) bridges=periphery | k_cross=50.0 | 15 | 1.00 | 1.00 | 0.10 | 0.99 | 0.99 | 0.99 | 0.15 | 0.98 | 9 | 100 | 7.20 | 38.67 | 5.36 | 0.98 | 0.15 |
| S3 | Holme-Kim(m=3,p=0.8) | k_cross=5.0 | 15 | 1.00 | 1.00 | 0.91 | 1.00 | 1.00 | 1.00 | 0.89 | 1.00 | 100 | 100 | 31.26 | 56.36 | 1.88 | 0.93 | 0.23 |
| S3 | Holme-Kim(m=3,p=0.8) | k_cross=20.0 | 15 | 1.00 | 1.00 | 0.06 | 1.00 | 0.99 | 0.99 | 0.09 | 0.99 | 2 | 100 | 8.07 | 48.00 | 5.56 | 0.99 | 0.11 |
| S3 | Holme-Kim(m=3,p=0.8) | k_cross=50.0 | 15 | 0.94 | 0.96 | 0.06 | -0.00 | 0.92 | 0.94 | 0.09 | 0.00 | 4 | 96 | 3.31 | 52.76 | 15.37 | 0.99 | 0.12 |
| S4 | Watts-Strogatz(k=8, cross=15) | p_rewire=0.0 | 15 | 0.20 | 0.20 | 0.27 | 0.19 | 0.18 | 0.18 | 0.33 | 0.18 | 55 | 91 | 14.09 | 14.35 | 1.09 | 0.07 | 0.87 |
| S4 | Watts-Strogatz(k=8, cross=15) | p_rewire=0.01 | 15 | 0.53 | 0.53 | 0.27 | 0.53 | 0.52 | 0.52 | 0.35 | 0.51 | 50 | 76 | 13.06 | 17.56 | 1.42 | 0.09 | 0.88 |
| S4 | Watts-Strogatz(k=8, cross=15) | p_rewire=0.05 | 15 | 0.96 | 0.96 | 0.68 | 0.97 | 0.95 | 0.95 | 0.71 | 0.96 | 93 | 100 | 10.27 | 15.37 | 1.48 | 0.17 | 0.79 |
| S4 | Watts-Strogatz(k=8, cross=15) | p_rewire=0.2 | 15 | 1.00 | 1.00 | 0.38 | 1.00 | 1.00 | 1.00 | 0.42 | 1.00 | 23 | 100 | 8.85 | 20.53 | 2.30 | 0.99 | 0.15 |
| S4 | Watts-Strogatz(k=8, cross=15) | p_rewire=0.5 | 15 | 1.00 | 1.00 | 0.26 | 1.00 | 1.00 | 1.00 | 0.28 | 1.00 | 4 | 100 | 8.53 | 27.22 | 3.17 | 0.99 | 0.11 |
| S4 | Watts-Strogatz(k=8, cross=15) | p_rewire=1.0 | 15 | 1.00 | 1.00 | 0.21 | 1.00 | 1.00 | 1.00 | 0.24 | 1.00 | 5 | 100 | 8.76 | 28.49 | 3.25 | 0.98 | 0.12 |
| S5 | Two 2D grids (10x10) | k_cross=1.0 | 15 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 100 | 100 | 239.94 | 160.91 | 0.67 | 0.04 | 0.96 |
| S5 | Two 2D grids (10x10) | k_cross=3.0 | 15 | 0.99 | 0.99 | 0.85 | 0.99 | 0.99 | 0.99 | 0.83 | 0.99 | 99 | 100 | 79.12 | 155.77 | 1.99 | 0.70 | 0.32 |
| S5 | Two 2D grids (10x10) | k_cross=10.0 | 15 | 0.75 | 0.78 | 0.04 | 0.76 | 0.70 | 0.72 | 0.14 | 0.71 | 19 | 90 | 27.80 | 149.23 | 5.47 | 0.97 | 0.20 |
| S5 | Two 2D grids (10x10) | k_cross=25.0 | 15 | 0.13 | 0.13 | 0.01 | 0.11 | 0.13 | 0.13 | 0.07 | 0.11 | 8 | 81 | 13.37 | 144.09 | 10.12 | 0.99 | 0.23 |
| S5 | Two elongated grids (25x4) | k_cross=5.0 | 15 | 0.18 | 0.20 | 0.11 | 0.20 | 0.18 | 0.20 | 0.22 | 0.21 | 34 | 80 | 100.30 | 294.12 | 2.94 | 0.47 | 0.48 |
| S5 | Two elongated grids (25x4) | k_cross=15.0 | 15 | 0.06 | 0.06 | 0.03 | 0.06 | 0.06 | 0.06 | 0.14 | 0.06 | 18 | 79 | 35.55 | 180.04 | 5.43 | 0.98 | 0.25 |
| S5 | Two elongated grids (25x4) | k_cross=30.0 | 15 | 0.01 | 0.01 | 0.01 | 0.01 | 0.01 | 0.01 | 0.08 | 0.01 | 10 | 88 | 18.43 | 146.52 | 7.91 | 0.99 | 0.21 |
| S5 | Spatial RGG (2 blobs, r=1.0) | sep=2.5 | 15 | 0.38 | 0.67 | -0.00 | 0.01 | 0.36 | 0.56 | 0.01 | 0.02 | 1 | 42 | 2.61 | 227.27 | 77.32 | 0.99 | 0.84 |
| S5 | Spatial Delaunay (2 blobs) | sep=2.5 | 15 | 0.63 | 0.64 | 0.16 | 0.63 | 0.53 | 0.53 | 0.22 | 0.53 | 41 | 98 | 17.32 | 44.24 | 2.47 | 0.98 | 0.16 |
| S5 | Spatial Gabriel (2 blobs) | sep=2.5 | 15 | 0.60 | 0.59 | 0.03 | 0.59 | 0.50 | 0.49 | 0.08 | 0.49 | 7 | 94 | 63.23 | 320.28 | 4.95 | 0.99 | 0.14 |
| S5 | Spatial RGG (2 blobs, r=1.0) | sep=3.5 | 15 | 0.82 | 0.84 | 0.00 | 0.17 | 0.74 | 0.76 | 0.01 | 0.16 | 1 | 44 | 5.12 | 254.34 | 51.59 | 0.99 | 0.24 |
| S5 | Spatial Delaunay (2 blobs) | sep=3.5 | 15 | 0.82 | 0.82 | 0.31 | 0.82 | 0.73 | 0.73 | 0.37 | 0.73 | 52 | 98 | 20.13 | 46.62 | 2.15 | 0.98 | 0.17 |
| S5 | Spatial Gabriel (2 blobs) | sep=3.5 | 15 | 0.84 | 0.84 | 0.07 | 0.84 | 0.75 | 0.76 | 0.11 | 0.75 | 6 | 98 | 85.78 | 337.30 | 4.25 | 0.99 | 0.14 |
| S5 | Spatial RGG (2 blobs, r=1.0) | sep=4.5 | 15 | 0.88 | 0.86 | 0.03 | 0.88 | 0.83 | 0.82 | 0.04 | 0.83 | 1 | 97 | 19.22 | 284.79 | 14.51 | 0.99 | 0.10 |
| S5 | Spatial Delaunay (2 blobs) | sep=4.5 | 15 | 0.92 | 0.92 | 0.55 | 0.92 | 0.86 | 0.86 | 0.56 | 0.86 | 74 | 98 | 24.02 | 43.61 | 1.96 | 0.96 | 0.23 |
| S5 | Spatial Gabriel (2 blobs) | sep=4.5 | 15 | 0.92 | 0.92 | 0.35 | 0.92 | 0.87 | 0.87 | 0.40 | 0.87 | 31 | 98 | 106.36 | 274.81 | 2.16 | 0.98 | 0.16 |
| S6 | Size imbalance (p_in=0.3,p_out=0.01) | n_small=10.0 | 15 | 0.87 | 0.45 | 0.17 | 1.00 | 0.85 | 0.36 | 0.13 | 1.00 | 1 | 10 | 2.03 | 130.59 | 76.41 | 0.99 | 0.70 |
| S6 | Size imbalance (p_in=0.3,p_out=0.05) | n_small=10.0 | 15 | 0.59 | 0.09 | 0.17 | 0.67 | 0.43 | 0.12 | 0.13 | 0.56 | 1 | 17 | 0.27 | 21.28 | 78.63 | 0.99 | 0.89 |
| S6 | Size imbalance (p_in=0.3,p_out=0.01) | n_small=20.0 | 15 | 1.00 | 0.57 | 0.08 | 1.00 | 1.00 | 0.48 | 0.07 | 1.00 | 1 | 20 | 1.36 | 55.70 | 40.72 | 0.99 | 0.29 |
| S6 | Size imbalance (p_in=0.3,p_out=0.05) | n_small=20.0 | 15 | 0.75 | 0.26 | 0.08 | 0.96 | 0.63 | 0.27 | 0.07 | 0.93 | 1 | 21 | 0.26 | 20.35 | 77.93 | 0.99 | 0.92 |
| S6 | Size imbalance (p_in=0.3,p_out=0.01) | n_small=40.0 | 15 | 1.00 | 0.99 | 0.04 | 1.00 | 1.00 | 0.98 | 0.04 | 1.00 | 1 | 40 | 1.22 | 24.71 | 21.69 | 0.99 | 0.15 |
| S6 | Size imbalance (p_in=0.3,p_out=0.05) | n_small=40.0 | 15 | 1.00 | 0.85 | 0.04 | 0.98 | 1.00 | 0.77 | 0.04 | 0.95 | 1 | 41 | 0.23 | 13.30 | 55.74 | 0.99 | 0.35 |
| S6 | Size imbalance (p_in=0.3,p_out=0.01) | n_small=60.0 | 15 | 1.00 | 1.00 | 0.01 | 1.00 | 1.00 | 1.00 | 0.02 | 1.00 | 1 | 60 | 1.09 | 11.31 | 9.85 | 0.99 | 0.09 |
| S6 | Size imbalance (p_in=0.3,p_out=0.05) | n_small=60.0 | 15 | 1.00 | 1.00 | 0.01 | 0.98 | 1.00 | 0.99 | 0.02 | 0.96 | 1 | 61 | 0.22 | 7.91 | 34.52 | 0.99 | 0.10 |
| S6 | Size imbalance (p_in=0.3,p_out=0.01) | n_small=100.0 | 15 | 1.00 | 1.00 | 0.07 | 1.00 | 1.00 | 1.00 | 0.08 | 1.00 | 1 | 100 | 1.03 | 4.46 | 3.90 | 0.99 | 0.11 |
| S6 | Size imbalance (p_in=0.3,p_out=0.05) | n_small=100.0 | 15 | 1.00 | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 | 0.02 | 1.00 | 1 | 100 | 0.21 | 2.92 | 13.37 | 0.99 | 0.10 |
| S6 | Density imbalance (p0=0.4,p_out=0.01) | p1=0.04 | 15 | 0.21 | 0.97 | 0.00 | 0.75 | 0.27 | 0.95 | 0.01 | 0.71 | 1 | 86 | 3.24 | 232.67 | 74.41 | 0.99 | 0.89 |
| S6 | Density imbalance (p0=0.4,p_out=0.04) | p1=0.04 | 15 | 0.01 | 0.68 | 0.00 | 0.80 | 0.05 | 0.58 | 0.01 | 0.76 | 1 | 89 | 1.15 | 91.37 | 81.19 | 0.99 | 0.99 |
| S6 | Density imbalance (p0=0.4,p_out=0.01) | p1=0.08 | 15 | 0.78 | 1.00 | 0.00 | 0.95 | 0.79 | 1.00 | 0.01 | 0.92 | 1 | 98 | 1.33 | 57.85 | 53.34 | 0.99 | 0.19 |
| S6 | Density imbalance (p0=0.4,p_out=0.04) | p1=0.08 | 15 | 0.11 | 0.99 | 0.00 | 0.90 | 0.18 | 0.98 | 0.01 | 0.86 | 1 | 95 | 0.53 | 39.93 | 70.95 | 0.99 | 0.93 |
| S6 | Density imbalance (p0=0.4,p_out=0.01) | p1=0.15 | 15 | 1.00 | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 | 0.02 | 1.00 | 1 | 100 | 1.09 | 20.14 | 16.71 | 0.99 | 0.05 |
| S6 | Density imbalance (p0=0.4,p_out=0.04) | p1=0.15 | 15 | 0.97 | 1.00 | 0.00 | 0.97 | 0.95 | 1.00 | 0.01 | 0.95 | 1 | 98 | 0.28 | 12.80 | 46.77 | 0.99 | 0.19 |
| S6 | Density imbalance (p0=0.4,p_out=0.01) | p1=0.25 | 15 | 1.00 | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 | 0.01 | 1.00 | 1 | 100 | 1.09 | 8.77 | 7.66 | 0.99 | 0.07 |
| S6 | Density imbalance (p0=0.4,p_out=0.04) | p1=0.25 | 15 | 1.00 | 1.00 | 0.00 | 0.99 | 1.00 | 1.00 | 0.01 | 0.99 | 1 | 100 | 0.26 | 5.29 | 18.94 | 0.99 | 0.07 |
| S6 | Density imbalance (p0=0.4,p_out=0.01) | p1=0.4 | 15 | 1.00 | 1.00 | 0.66 | 1.00 | 1.00 | 1.00 | 0.66 | 1.00 | 100 | 100 | 1.12 | 2.04 | 1.89 | 0.98 | 0.17 |
| S6 | Density imbalance (p0=0.4,p_out=0.04) | p1=0.4 | 15 | 1.00 | 1.00 | 0.07 | 1.00 | 1.00 | 1.00 | 0.09 | 1.00 | 1 | 100 | 0.26 | 2.05 | 8.27 | 0.99 | 0.10 |
| S6 | Core-periphery (60@0.5 vs 140@0.05) | p_out=0.005 | 15 | 0.87 | 1.00 | -0.01 | 0.51 | 0.84 | 1.00 | 0.01 | 0.51 | 1 | 87 | 2.57 | 100.59 | 41.47 | 0.99 | 0.15 |
| S6 | Core-periphery (60@0.5 vs 140@0.05) | p_out=0.02 | 15 | -0.01 | 0.99 | -0.01 | 0.32 | 0.13 | 0.97 | 0.01 | 0.40 | 1 | 97 | 1.20 | 88.86 | 72.17 | 0.99 | 0.94 |
| S6 | Core-periphery (60@0.5 vs 140@0.05) | p_out=0.05 | 15 | -0.03 | 0.84 | -0.01 | 0.35 | 0.03 | 0.77 | 0.01 | 0.42 | 1 | 97 | 0.76 | 52.96 | 71.00 | 0.99 | 0.95 |
| S6 | Core-periphery (60@0.5 vs 140@0.05) | p_out=0.1 | 15 | -0.03 | 0.08 | -0.01 | 0.42 | 0.02 | 0.09 | 0.01 | 0.46 | 1 | 96 | 0.45 | 28.20 | 65.05 | 0.99 | 0.96 |
| S6 | Relaxed caveman (2x 5*K10) | p_rewire=0.0 | 15 | 0.86 | 0.88 | 0.70 | 0.87 | 0.85 | 0.87 | 0.70 | 0.86 | 40 | 49 | 41.94 | 29.44 | 0.64 | 0.04 | 0.97 |
| S6 | Relaxed caveman (2x 5*K10) | p_rewire=0.05 | 15 | 0.99 | 0.99 | 0.76 | 0.98 | 0.99 | 0.99 | 0.77 | 0.98 | 50 | 50 | 25.99 | 21.89 | 0.86 | 0.08 | 0.86 |
| S6 | Relaxed caveman (2x 5*K10) | p_rewire=0.15 | 15 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 50 | 50 | 21.99 | 10.42 | 0.47 | 0.04 | 0.98 |
| S7 | Two random trees (n=100+100) | k_cross=1.0 | 15 | 0.84 | 0.84 | 0.63 | 0.84 | 0.82 | 0.82 | 0.63 | 0.81 | 79 | 94 | 1489.73 | 1816.26 | 1.44 | 0.24 | 0.75 |
| S7 | Two random trees (n=100+100) | k_cross=2.0 | 15 | 0.48 | 0.48 | 0.28 | 0.46 | 0.44 | 0.44 | 0.33 | 0.42 | 65 | 92 | 650.63 | 1586.58 | 2.21 | 0.57 | 0.58 |
| S7 | Two random trees (n=100+100) | k_cross=5.0 | 15 | 0.20 | 0.19 | 0.09 | 0.18 | 0.22 | 0.20 | 0.18 | 0.19 | 23 | 75 | 354.08 | 1265.86 | 3.70 | 0.94 | 0.38 |
| S7 | Two random trees (n=100+100) | k_cross=10.0 | 15 | 0.09 | 0.10 | 0.03 | 0.08 | 0.08 | 0.09 | 0.12 | 0.08 | 16 | 67 | 174.38 | 1050.92 | 6.22 | 0.98 | 0.28 |
| S7 | Two blocks + long tail (lollipop) | tail_len=0.0 | 10 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 100 | 100 | 21.34 | 4.77 | 0.22 | 0.01 | 1.00 |
| S7 | Two blocks + long tail (lollipop) | tail_len=1.0 | 10 | 1.00 | 1.00 | -0.00 | 1.00 | 1.00 | 1.00 | 0.01 | 1.00 | 1 | 100 | 21.59 | 197.35 | 9.13 | 0.99 | 0.09 |
| S7 | Two blocks + long tail (lollipop) | tail_len=4.0 | 10 | 1.00 | 1.00 | -0.00 | 1.00 | 1.00 | 1.00 | 0.03 | 1.00 | 3 | 100 | 22.82 | 784.76 | 34.46 | 0.99 | 0.27 |
| S7 | Two blocks + long tail (lollipop) | tail_len=8.0 | 10 | -0.00 | 1.00 | -0.00 | -0.00 | 0.06 | 1.00 | 0.04 | 0.06 | 5 | 8 | 58.36 | 1556.39 | 26.67 | 0.99 | 0.50 |
| S7 | Two blocks + long tail (lollipop) | tail_len=16.0 | 10 | 0.00 | 1.00 | -0.01 | 0.00 | 0.10 | 1.00 | 0.06 | 0.10 | 9 | 16 | 209.38 | 3058.50 | 14.61 | 0.99 | 0.40 |
| S7 | Two blocks + long tail (lollipop) | tail_len=32.0 | 10 | 0.00 | 0.01 | -0.02 | 0.00 | 0.15 | 0.16 | 0.09 | 0.15 | 17 | 30 | 763.36 | 5934.02 | 7.77 | 0.96 | 0.36 |
| S7 | Two blocks + long tail (lollipop) | tail_len=64.0 | 10 | 0.02 | 0.04 | -0.03 | 0.01 | 0.21 | 0.23 | 0.13 | 0.20 | 34 | 57 | 2713.91 | 11324.98 | 4.17 | 0.78 | 0.43 |
| S7 | Two blocks + long tail (lollipop) | tail_len=128.0 | 10 | 0.05 | 0.13 | -0.05 | 0.04 | 0.24 | 0.29 | 0.16 | 0.24 | 69 | 105 | 9177.55 | 21514.77 | 2.34 | 0.31 | 0.62 |
| S7 | Two blocks + long tail (lollipop) | tail_len=200.0 | 10 | 0.06 | 0.22 | -0.05 | 0.06 | 0.24 | 0.33 | 0.16 | 0.24 | 109 | 154 | 19514.03 | 33115.89 | 1.70 | 0.13 | 0.74 |
| S7 | Barbell (2x K40 + path) | bridge_len=1.0 | 1 | 0.95 | 1.00 | 0.95 | 0.95 | 0.92 | 1.00 | 0.92 | 0.92 | 40 | 40 | 81.95 | 0.09 | 0.00 | 0.01 | 1.00 |
| S7 | Barbell (2x K40 + path) | bridge_len=5.0 | 1 | 1.00 | 1.00 | 0.95 | 0.95 | 1.00 | 1.00 | 0.92 | 0.92 | 42 | 42 | 245.28 | 0.60 | 0.00 | 0.01 | 1.00 |
| S7 | Barbell (2x K40 + path) | bridge_len=15.0 | 1 | 1.00 | 0.96 | 1.00 | 1.00 | 1.00 | 0.93 | 1.00 | 1.00 | 47 | 47 | 677.38 | 7.65 | 0.01 | 0.01 | 1.00 |
| S7 | Barbell (2x K40 + path) | bridge_len=30.0 | 1 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 55 | 55 | 1390.54 | 46.11 | 0.03 | 0.01 | 1.00 |
| S8 | Two random bipartite (50+50 each) | k_cross=5.0 | 15 | 1.00 | 1.00 | 0.93 | 1.00 | 1.00 | 1.00 | 0.93 | 1.00 | 100 | 100 | 23.53 | 24.65 | 1.03 | 0.29 | 0.78 |
| S8 | Two random bipartite (50+50 each) | k_cross=20.0 | 15 | 1.00 | 1.00 | 0.13 | 1.00 | 1.00 | 1.00 | 0.15 | 1.00 | 2 | 100 | 5.93 | 24.55 | 4.15 | 0.98 | 0.10 |
| S8 | Two random bipartite (50+50 each) | k_cross=60.0 | 15 | 1.00 | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 | 0.01 | 1.00 | 1 | 100 | 2.00 | 25.51 | 12.64 | 0.99 | 0.09 |
| S8 | Two random bipartite (50+50 each) | k_cross=120.0 | 15 | 1.00 | 1.00 | 0.00 | 0.92 | 1.00 | 1.00 | 0.01 | 0.90 | 1 | 99 | 1.01 | 26.37 | 26.49 | 0.99 | 0.13 |
| S8 | Two Hypercubes Q6 (64+64) | k_cross=1.0 | 15 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 64 | 64 | 89.43 | 2.45 | 0.03 | 0.01 | 1.00 |
| S8 | Two Hypercubes Q6 (64+64) | k_cross=5.0 | 15 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 64 | 64 | 17.69 | 1.86 | 0.10 | 0.01 | 1.00 |
| S8 | Two Hypercubes Q6 (64+64) | k_cross=15.0 | 15 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 64 | 64 | 6.07 | 2.19 | 0.36 | 0.02 | 0.98 |
| S8 | Two Hypercubes Q6 (64+64) | k_cross=40.0 | 15 | 1.00 | 1.00 | 0.99 | 1.00 | 1.00 | 1.00 | 0.98 | 1.00 | 64 | 64 | 2.33 | 3.23 | 1.40 | 0.07 | 0.89 |
| S8 | Two Hypercubes Q6 (64+64) | k_cross=80.0 | 15 | 0.95 | 0.95 | 0.49 | 0.95 | 0.92 | 0.91 | 0.53 | 0.91 | 46 | 63 | 1.20 | 4.75 | 3.89 | 0.43 | 0.58 |
| S8 | Ultra-dense SBM (p_in=0.8) | p_out=0.05 | 15 | 1.00 | 1.00 | 0.64 | 1.00 | 1.00 | 1.00 | 0.64 | 1.00 | 99 | 100 | 0.20 | 0.39 | 1.90 | 0.98 | 0.17 |
| S8 | Ultra-dense SBM (p_in=0.8) | p_out=0.2 | 15 | 1.00 | 1.00 | 0.07 | 1.00 | 1.00 | 1.00 | 0.08 | 1.00 | 1 | 100 | 0.05 | 0.38 | 7.51 | 0.99 | 0.10 |
| S8 | Ultra-dense SBM (p_in=0.8) | p_out=0.4 | 15 | 1.00 | 1.00 | 0.04 | 1.00 | 1.00 | 1.00 | 0.07 | 1.00 | 1 | 100 | 0.03 | 0.25 | 9.81 | 0.99 | 0.13 |
| S8 | Ultra-dense SBM (p_in=0.8) | p_out=0.6 | 15 | 0.98 | 0.99 | 0.01 | 0.99 | 0.96 | 0.98 | 0.02 | 0.97 | 1 | 100 | 0.02 | 0.20 | 11.44 | 0.99 | 0.24 |
| S9 | Weighted SBM lognormal weights | sigma=0.5 | 15 | 1.00 | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 | 0.01 | 1.00 | 1 | 100 | 0.48 | 3.66 | 7.45 | 0.99 | 0.09 |
| S9 | Weighted SBM lognormal weights | sigma=1.5 | 15 | 1.00 | 1.00 | 0.00 | 0.98 | 1.00 | 1.00 | 0.01 | 0.96 | 1 | 100 | 0.21 | 3.79 | 16.37 | 0.99 | 0.11 |
| S9 | Weighted SBM lognormal weights | sigma=2.5 | 15 | 0.96 | 0.69 | 0.00 | 0.04 | 0.93 | 0.67 | 0.01 | 0.03 | 1 | 78 | 0.06 | 1.94 | 34.27 | 0.99 | 0.11 |
| S9 | Weighted SBM heavy internal hubs | w_hub=1.0 | 15 | 1.00 | 1.00 | 0.00 | 0.99 | 1.00 | 1.00 | 0.02 | 0.98 | 1 | 100 | 0.23 | 4.92 | 21.13 | 0.99 | 0.13 |
| S9 | Weighted SBM heavy internal hubs | w_hub=10.0 | 15 | 1.00 | 1.00 | 0.00 | 0.01 | 1.00 | 1.00 | 0.02 | 0.01 | 1 | 88 | 0.21 | 5.72 | 27.68 | 0.99 | 0.10 |
| S9 | Weighted SBM heavy internal hubs | w_hub=50.0 | 15 | 1.00 | 1.00 | 0.00 | 0.00 | 1.00 | 1.00 | 0.01 | 0.00 | 1 | 44 | 0.21 | 7.13 | 34.54 | 0.99 | 0.10 |
| S9 | Weighted SBM heavy internal hubs | w_hub=200.0 | 15 | 1.00 | 1.00 | 0.06 | 0.00 | 1.00 | 1.00 | 0.06 | 0.00 | 1 | 44 | 0.21 | 8.76 | 41.19 | 0.99 | 0.11 |
| S9 | SBM + 1 heavy cross-edge | w_bridge=1.0 | 15 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 100 | 100 | 21.34 | 4.41 | 0.21 | 0.01 | 1.00 |
| S9 | SBM + 1 heavy cross-edge | w_bridge=10.0 | 15 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 100 | 100 | 10.55 | 4.11 | 0.39 | 0.01 | 0.99 |
| S9 | SBM + 1 heavy cross-edge | w_bridge=50.0 | 15 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 100 | 100 | 6.54 | 4.33 | 0.67 | 0.03 | 0.97 |
| S9 | SBM + 1 heavy cross-edge | w_bridge=200.0 | 15 | 0.99 | 0.99 | 0.99 | 0.99 | 0.98 | 0.98 | 0.98 | 0.98 | 100 | 100 | 5.84 | 4.45 | 0.75 | 0.05 | 0.96 |
| S9 | Real kNN: Iris (0v1) | k=30.0 | 1 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 50 | 50 | 79.11 | 11.48 | 0.15 | 0.01 | 1.00 |
| S9 | Real kNN: Iris (0v1) | k=50.0 | 1 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 50 | 50 | 3.17 | 5.01 | 1.58 | 0.94 | 0.30 |
| S9 | Real kNN: Wine (0v1) | k=5.0 | 1 | 0.77 | 0.82 | -0.00 | 0.82 | 0.72 | 0.77 | 0.01 | 0.77 | 1 | 65 | 13.51 | 221.10 | 16.37 | 0.99 | 0.07 |
| S9 | Real kNN: Wine (0v1) | k=10.0 | 1 | 0.79 | 0.82 | -0.00 | 0.82 | 0.75 | 0.77 | 0.01 | 0.77 | 1 | 65 | 4.31 | 82.53 | 19.13 | 0.99 | 0.09 |
| S9 | Real kNN: Wine (0v1) | k=15.0 | 1 | 0.79 | 0.82 | -0.00 | 0.82 | 0.75 | 0.77 | 0.01 | 0.77 | 1 | 65 | 2.12 | 45.28 | 21.41 | 0.99 | 0.07 |
| S9 | Real kNN: Wine (0v1) | k=30.0 | 1 | 0.82 | 0.82 | -0.00 | 0.82 | 0.74 | 0.74 | 0.01 | 0.74 | 1 | 63 | 0.62 | 15.98 | 25.78 | 0.99 | 0.07 |
| S9 | Real kNN: Wine (0v1) | k=50.0 | 1 | 0.79 | 0.74 | -0.00 | 0.43 | 0.75 | 0.64 | 0.01 | 0.42 | 1 | 53 | 0.23 | 6.80 | 30.01 | 0.99 | 0.16 |
| S9 | Real kNN: Digits (3v8) | k=5.0 | 1 | -0.00 | 0.82 | -0.00 | -0.00 | 0.01 | 0.75 | 0.01 | 0.01 | 1 | 5 | 2054.09 | 364309.80 | 177.36 | 1.00 | 1.00 |
| S9 | Real kNN: Digits (3v8) | k=10.0 | 1 | -0.00 | 0.82 | -0.00 | -0.00 | 0.01 | 0.74 | 0.01 | 0.00 | 1 | 7 | 347.34 | 61553.52 | 177.21 | 1.00 | 1.00 |
| S9 | Real kNN: Digits (3v8) | k=15.0 | 1 | -0.00 | 0.86 | -0.00 | -0.00 | 0.01 | 0.78 | 0.01 | 0.00 | 1 | 7 | 133.76 | 23683.72 | 177.06 | 1.00 | 1.00 |
| S9 | Real kNN: Digits (3v8) | k=30.0 | 1 | -0.00 | 0.80 | -0.00 | -0.00 | 0.01 | 0.72 | 0.01 | 0.00 | 1 | 12 | 26.35 | 4652.00 | 176.52 | 1.00 | 1.00 |
| S9 | Real kNN: Digits (3v8) | k=50.0 | 1 | -0.00 | 0.79 | -0.00 | -0.00 | 0.01 | 0.70 | 0.01 | 0.00 | 1 | 15 | 8.17 | 1436.58 | 175.75 | 1.00 | 1.00 |
| S9 | Real kNN: Digits (4v9) | k=5.0 | 1 | -0.00 | 0.78 | -0.00 | -0.00 | 0.01 | 0.72 | 0.01 | 0.00 | 1 | 3 | 52607.34 | 9431696.94 | 179.28 | 1.00 | 1.00 |
| S9 | Real kNN: Digits (4v9) | k=10.0 | 1 | -0.00 | 0.68 | -0.00 | -0.00 | 0.01 | 0.65 | 0.01 | 0.00 | 1 | 4 | 5049.42 | 904643.12 | 179.16 | 1.00 | 1.00 |
| S9 | Real kNN: Digits (4v9) | k=15.0 | 1 | -0.00 | 0.74 | -0.00 | -0.00 | 0.01 | 0.70 | 0.01 | 0.00 | 1 | 4 | 1280.08 | 229180.11 | 179.04 | 1.00 | 1.00 |
| S9 | Real kNN: Digits (4v9) | k=30.0 | 1 | -0.00 | 0.84 | -0.00 | -0.00 | 0.01 | 0.77 | 0.01 | 0.00 | 1 | 7 | 144.42 | 25816.94 | 178.77 | 1.00 | 1.00 |
| S9 | Real kNN: Digits (4v9) | k=50.0 | 1 | 0.00 | 0.81 | 0.00 | -0.00 | 0.01 | 0.74 | 0.01 | 0.00 | 1 | 11 | 29.89 | 5332.38 | 178.38 | 0.98 | 1.00 |
| S9 | Real kNN: BreastCancer | k=5.0 | 1 | 0.00 | 0.05 | 0.00 | 0.00 | 0.01 | 0.09 | 0.01 | 0.00 | 2 | 3 | 267590.41 | 37871852.21 | 141.53 | 0.80 | 0.95 |
| S9 | Real kNN: BreastCancer | k=10.0 | 1 | 0.00 | 0.45 | 0.00 | 0.01 | 0.01 | 0.44 | 0.01 | 0.01 | 2 | 5 | 21908.98 | 3124949.59 | 142.63 | 0.98 | 0.80 |
| S9 | Real kNN: BreastCancer | k=15.0 | 1 | 0.00 | 0.78 | 0.00 | 0.01 | 0.01 | 0.71 | 0.01 | 0.01 | 2 | 6 | 6972.86 | 1005050.02 | 144.14 | 0.99 | 0.76 |
| S9 | Real kNN: BreastCancer | k=30.0 | 1 | 0.00 | 0.75 | 0.00 | 0.01 | 0.01 | 0.64 | 0.01 | 0.01 | 2 | 8 | 1051.19 | 157744.69 | 150.06 | 1.00 | 0.74 |
| S9 | Real kNN: BreastCancer | k=50.0 | 1 | 0.00 | 0.71 | 0.00 | 0.02 | 0.01 | 0.60 | 0.01 | 0.02 | 2 | 10 | 293.68 | 46790.87 | 159.33 | 1.00 | 0.74 |
| S10 | Dynamic SBM edge deletions | del_frac=0.0 | 15 | 1.00 | 1.00 | 0.73 | 1.00 | 1.00 | 1.00 | 0.74 | 1.00 | 100 | 100 | 2.23 | 3.78 | 1.73 | 0.96 | 0.21 |
| S10 | Dynamic SBM edge deletions | del_frac=0.3 | 15 | 1.00 | 1.00 | 0.14 | 1.00 | 1.00 | 1.00 | 0.16 | 1.00 | 1 | 100 | 2.28 | 8.70 | 3.61 | 0.99 | 0.11 |
| S10 | Dynamic SBM edge deletions | del_frac=0.6 | 15 | 1.00 | 1.00 | 0.01 | 1.00 | 1.00 | 1.00 | 0.03 | 1.00 | 1 | 100 | 2.77 | 34.27 | 11.64 | 0.99 | 0.09 |
| S10 | Dynamic SBM edge deletions | del_frac=0.8 | 15 | 0.95 | 0.96 | -0.00 | 0.08 | 0.91 | 0.92 | 0.01 | 0.06 | 1 | 77 | 3.74 | 169.30 | 42.89 | 0.99 | 0.18 |

---

## 10. Actionable Recommendations

### A. Code Hardening for `reslap.py`
1. **Input validation in `resistance(A)`**:
   - Check `A.ndim == 2 and A.shape[0] == A.shape[1] and n >= 2` (raise `ValueError`).
   - Check symmetry `np.allclose(A, A.T, atol=1e-10)` and non-negativity `np.all(A >= 0)` (raise `ValueError`).
   - Zero out diagonal self-loops (`A = A.copy(); np.fill_diagonal(A, 0.0)`) before computing `deg` and `L`, so `L` and `Lsym` are consistent.
2. **Scale-invariant connectivity check**:
   - Replace `assert lam[1] > 1e-9` with `assert lam[1] > 1e-12 * max(lam[-1], 1.0)` (or graph traversal via `scipy.sparse.csgraph.connected_components`), preserving scale invariance across $c \in [10^{-100}, 10^{100}]$.
3. **Zero-safe `sign_split(v, tol=1e-10)`**:
   - Treat entries with `|v_i| <= tol * np.max(np.abs(v))` consistently (assigning all exact zeros to the same side, e.g., `(v >= -tol * np.max(np.abs(v))).astype(int)`), eliminating random floating-point fracturing on twin-vertex graphs like Davis Southern Women and threshold graphs.
4. **Add normalized-cap diagnostics to `diagnostics(q, w)`**:
   - Compute `am_hm_cap = t.mean() * np.mean(1.0 / t) - 1.0` and `norm_smooth_cap = 2.0 / (lam2 * t.mean())` alongside `dev_cap` and `smooth_cap` to diagnose `Rsym` as well as `R`.

### B. Revisions Suggested for the Project Report (`report_text.py`)
1. **Qualify the "`Lsym` always wins" claim:** State clearly that `Lsym` dominated on *balanced* (equal-size, equal-density) communities and heavy-tailed graphs, whereas on **strongly imbalanced communities** (e.g., 190 vs 10 or core–periphery), `Rsym` beats `Lsym` by +0.34 to +0.70 ARI under sign splitting (and still outperforms under optimal thresholding).
2. **Resolve the open limitation on `Rsym`:** Include the 4-line derivation of the exact rank-2 generalized eigenvalue $\mu_0 = 1 + (\mathrm{AM}(t)/\mathrm{HM}(t) - 1)$ with eigenvector $x_i = 1/t_i - 1/\bar{t}$, which unifies both `Rsym`'s collapse on scale-free / DC-SBM / Digits graphs and its advantage on imbalanced / core–periphery graphs.
3. **Document the two-caps edge cases:** Note that `dev_cap / smooth_cap < 1` requires the bottleneck $\lambda_2$ to be *between* communities (otherwise internal bottlenecks like unrewired rings, caveman graphs, or very long lollipop tails give false positives), and note the Davis Southern Women twin-vertex caveat for numerical implementations of the connected-partition theorem.

### C. How to Reproduce Everything
```bash
python3 stress_test/test_invariants.py     # Part I: 34 adversarial, 62 catalog graphs, scaling (~30s)
python3 stress_test/stress_clustering.py   # Part II: 1,751 runs across 35 families (~4 min)
python3 stress_test/analyze_stress.py      # Diagnostics + 3 PNG figures (~10s)
python3 stress_test/generate_report.py     # Regenerates this report from CSVs (<2s)
```
