"""Generate the comprehensive, human-readable STRESS_TEST_REPORT.md with all data tables."""
from pathlib import Path
import numpy as np
import pandas as pd

DIR = Path(__file__).resolve().parent
RES = DIR / "results"
OUT = DIR / "STRESS_TEST_REPORT.md"


def fmt_sci(x):
    if pd.isna(x):
        return "—"
    return f"{x:.2e}"


def fmt_f(x, d=2):
    if pd.isna(x):
        return "—"
    return f"{x:.{d}f}"


def md_table(headers, rows, aligns=None):
    if aligns is None:
        aligns = ["---"] * len(headers)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(aligns) + " |",
    ]
    for r in rows:
        lines.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(lines)


def build_report():
    adv = pd.read_csv(RES / "adversarial_results.csv")
    inv = pd.read_csv(RES / "catalog_invariants.csv")
    amhm = pd.read_csv(RES / "catalog_rsym_amhm.csv")
    sc = pd.read_csv(RES / "scaling_benchmark.csv")
    all_df = pd.read_csv(RES / "stress_clustering_all.csv")
    fam = pd.read_csv(RES / "summary_by_family.csv")
    sett = pd.read_csv(RES / "summary_by_setting.csv")

    # Merge catalog invariants + AM/HM data
    cat_full = inv.merge(amhm[["name", "am_hm", "norm_smooth", "norm_ratio", "corr_inv_t", "corr_t", "rsym_max_comps"]],
                         on="name", how="left")

    sections = []

    # -----------------------------------------------------------------------
    # Title & Executive Summary
    # -----------------------------------------------------------------------
    sections.append(r"""# Comprehensive Stress-Test Report: Resistance-Based Spectral Clustering (`reslap.py` & Two-Caps Model)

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
""")

    # -----------------------------------------------------------------------
    # Section 2: Adversarial & Pathological Input Audit (ALL 34 CASES)
    # -----------------------------------------------------------------------
    adv_rows = [[i + 1, r["case"], f"`{r['status']}`", r["detail"], r["note"]] for i, (_, r) in enumerate(adv.iterrows())]
    sections.append(r"""---

## 2. Part I-A: Adversarial & Pathological Input Audit (All 34 Cases)

Every test calls `resistance(A)`, `embeddings(q)`, and `diagnostics(q, emb["R"])` directly on `reslap.py` with no preprocessing.

""" + md_table(["#", "Test Case", "Outcome", "Observed Output / Error", "Assessment / Notes"],
               adv_rows, ["---:", "---", "---", "---", "---"]) + r"""

### Detailed Breakdown of Adversarial Findings

1. **Self-loop inconsistency (`#6`)**: `L = np.diag(A.sum(axis=1)) - A` cancels diagonal entries $A_{ii}$, so `L`, `Lp`, `R`, `RL`, `L` embedding, `R` embedding, and `Rsym` embedding are strictly invariant to self-loops (`max |dL| = 0`, `max |dRL| = 0`). However, `embeddings(q)` passes `np.diag(q["deg"])` directly to `eigh(q["L"], np.diag(q["deg"]))` for `Lsym`, and `q["deg"]` includes $A_{ii}$. On Karate with $A_{0,0}=100$, the normalized Laplacian eigenvector rotated significantly (`|<Lsym_base, Lsym_loop>| = 0.9786`).
2. **Asymmetric / directed matrices (`#8`, `#9`)**: `reslap.py` never checks `np.allclose(A, A.T)`. On `#8` (an upper-triangular DAG), `eigh(L)` reads the all-zero lower triangle and accidentally throws `"graph is not connected"`. On `#9` (`lower=1`, `upper=100`), `L` is heavily asymmetric (`max |L - L^T| = 99.0`), yet `eigh` silently uses only the lower triangle (with wrong diagonal degrees summed from both triangles!), causing Theorem 2.4 to fail with residual `2.02e-02`.
3. **Negative edge weights (`#10`, `#11`)**: All-negative weights (`-Karate`) fail the `lam[1] > 1e-9` check, but a *single* negative weight (`A[0,1] = -2.0` on Karate) still leaves $L$ positive semidefinite with $\lambda_2 = 1.145$, so `reslap.py` silently runs without warning even though negative conductances violate the electrical network / resistance metric assumptions.
4. **Hardcoded `lam[1] > 1e-9` threshold (`#12`, `#13`, `#22`)**: Because $\lambda_2(c A) = c\,\lambda_2(A)$, uniform scaling by $c \le 10^{-10}$ on Karate (`lam2 = 1.187e-10`) or a connected barbell with bridge weight $10^{-10}$ (`lam2 ≈ 2e-11`) triggers a false `AssertionError: graph is not connected`. Conversely, uniform scaling UP to $10^{200}$ works cleanly without NaN/Inf (`ratio = 3.75` preserved identically across 208 orders of magnitude from $10^{-8}$ to $10^{200}$!).
5. **Conditioning on weak bridges (`#20`, `#21`)**: At bridge weight $10^{-8}$, $\lambda_2 = 2.0 \times 10^{-9}$, effective resistance across the bridge is $10^8$, and the *absolute* Theorem 2.4 residual reaches `5.06e+02` (relative error $\sim 5 \times 10^{-6}$, reflecting $\sim 10^9$ condition number of $L$).
6. **Degenerate sizes (`#1`, `#2`)**: `n = 0` and `n = 1` hit `IndexError: index 1 is out of bounds` on `assert lam[1] > 1e-9`. `K_2` (`n = 2`) works cleanly with zero residual.
7. **Parallel edges (`#7`)**: Passing integer edge multiplicities in $A$ (e.g., $A_{0,1} = 5$) is physically exact — 5 parallel unit resistors have conductance 5 (effective resistance $1/5$) — and all identities hold (`res_Thm2.4 = 8.88e-15`).
""")

    # -----------------------------------------------------------------------
    # Section 3: Mathematical Identities & Connected Partitions (ALL 62 GRAPHS)
    # -----------------------------------------------------------------------
    cat_rows = []
    for i, (_, r) in enumerate(cat_full.iterrows()):
        max_alg = max(r["res_R1"], r["res_trans"], r["res_thm24"], r["res_thm216"], r["res_thm34"], r["res_thm37"])
        cat_rows.append([
            i + 1,
            r["category"],
            r["name"],
            int(r["n"]),
            fmt_sci(max_alg),
            fmt_f(r["ratio"], 2),
            fmt_f(r["top_weight"], 2),
            fmt_f(r["overlap"], 2),
            f"{'✓' if r['conn_L'] else '✗'} ({r['comps_L']})",
            f"{'✓' if r['conn_Lsym'] else '✗'} ({r['comps_Lsym']})",
            f"{'✓' if r['conn_R'] else '✗'} ({r['comps_R']})",
            f"{'✓' if r['conn_Rsym'] else '✗'} ({r['comps_Rsym']})",
            fmt_f(r["norm_ratio"], 2),
            fmt_f(r["corr_inv_t"], 3),
        ])

    sections.append(r"""---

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

""" + md_table(
        ["#", "Category", "Graph", "n", "Max Res", "Ratio", "Top w²", "Overlap", "Conn L", "Conn Lsym", "Conn R", "Conn Rsym", "NormRat", "|r(1/t,Rsym)|"],
        cat_rows,
        ["---:", "---", "---", "---:", "---:", "---:", "---:", "---:", "---", "---", "---", "---", "---:", "---:"],
    ))

    # Scaling table
    sc_rows = [
        [int(r["n"]), fmt_f(r["t_resistance_s"], 3), fmt_f(r["t_embeddings_s"], 3),
         fmt_f(r["t_total_s"], 3), fmt_f(r["peak_mem_mb"], 1)]
        for _, r in sc.iterrows()
    ]
    sections.append(r"""
### 3.4 Runtime & Peak Memory Scaling (`Barabási–Albert m = 3`)

""" + md_table(["n", "resistance(A) (s)", "embeddings(q) (s)", "Total Time (s)", "Peak RAM (MB)"],
               sc_rows, ["---:", "---:", "---:", "---:", "---:"]) + r"""

- **Memory scaling:** Exact $O(n^{2.00})$ (`3.7 MB` at $n=200$ $\to$ `366.5 MB` at $n=2{,}000$; extrapolated ~`9.2 GB` at $n=10{,}000$).
- **Time scaling:** `embeddings(q)` dominates (~70% of runtime) because it runs 3 dense `scipy.linalg.eigh` solves (`Lsym`, `R`, `Rsym`) in addition to the 1 in `resistance(A)`. Empirical fit over $n \in [200, 2000]$ is $O(n^{1.79})$, steepening to $2^{2.69} = 6.44\times$ between $n=1{,}000$ and $n=2{,}000$ as dense $O(n^3)$ LAPACK cost takes over (extrapolated ~15–20 minutes for a single $n = 10{,}000$ graph).
""")

    # -----------------------------------------------------------------------
    # Section 4: The Normalized Two-Caps Mechanism (AM/HM - 1)
    # -----------------------------------------------------------------------
    am_gt1 = cat_full[cat_full["norm_ratio"] > 1.0].sort_values("norm_ratio", ascending=False)
    am_le1_disc = cat_full[(cat_full["norm_ratio"] <= 1.0) & (cat_full["rsym_max_comps"] > 1)].sort_values("norm_ratio", ascending=False)
    am_rows = [
        [r["category"], r["name"], int(r["n"]), fmt_f(r["am_hm"], 4), fmt_f(r["norm_smooth"], 4),
         fmt_f(r["norm_ratio"], 2), fmt_f(r["corr_inv_t"], 3), int(r["rsym_max_comps"])]
        for _, r in pd.concat([am_gt1, am_le1_disc]).iterrows()
    ]

    sections.append(r"""---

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

""" + md_table(
        ["Category", "Graph", "n", "AM/HM − 1", "2/(λ₂·t̄)", "NormRatio", "|corr(1/t, Rsym)|", "Max Comps"],
        am_rows,
        ["---", "---", "---:", "---:", "---:", "---:", "---:", "---:"],
    ) + r"""

**Consequence:** Whenever a graph has wide transmission dispersion *within* communities (Barabási–Albert, Holme–Kim, DC-SBM, R-MAT, weighted internal hubs, Digits/BreastCancer $k$-NN), `Rsym` abandons the community cut and splits by $t_i < \bar{t}$ vs. $t_i > \bar{t}$ (**hubs vs. periphery**), collapsing ARI to ~`0.00` and shattering the periphery into dozens of disconnected components. Conversely, whenever the ground-truth communities *themselves* have systematically different transmissions (size imbalance, density imbalance, core–periphery), that exact same $1/t_i$ mode **reinforces the true cut** and makes `Rsym` beat `Lsym`!
""")

    # -----------------------------------------------------------------------
    # Section 5: Part II Two-Caps Stress Test (FP, FN, Lollipop)
    # -----------------------------------------------------------------------
    bands = pd.cut(all_df["ratio"], [0, 1, 3, np.inf], labels=["< 1", "1 to 3", "> 3"])
    b_tbl = all_df.groupby(bands, observed=True).agg(
        graphs=("ari_R", "size"),
        mean_ARI_R=("ari_R", "mean"),
        share_95=("ari_R", lambda s: (s > 0.95).mean()),
        share_80=("ari_R", lambda s: (s > 0.80).mean()),
        share_fail=("ari_R", lambda s: (s < 0.10).mean()),
        med_topw=("top_weight", "median"),
    )
    band_rows = [
        [idx, int(r["graphs"]), fmt_f(r["mean_ARI_R"], 3), f"{100*r['share_95']:.1f}%",
         f"{100*r['share_80']:.1f}%", f"{100*r['share_fail']:.1f}%", fmt_f(r["med_topw"], 3)]
        for idx, r in b_tbl.iterrows()
    ]

    fp = all_df[(all_df["ratio"] < 1.0) & (all_df["ari_R"] < 0.5)].sort_values("ari_R")
    fp_rows = [
        [r["family"], r["param_val"], int(r["seed"]), fmt_f(r["ratio"], 3), fmt_f(r["ari_R"], 3),
         fmt_f(r["ari_L"], 3), fmt_f(r["ari_Lsym"], 3), fmt_f(r["ari_Rsym"], 3),
         fmt_f(r["top_weight"], 3), fmt_f(r["overlap"], 3)]
        for _, r in fp.iterrows()
    ]

    fn = all_df[(all_df["ratio"] > 3.0) & (all_df["ari_R"] > 0.8)].sort_values("ratio", ascending=False)
    fn_rows = [
        [r["family"], r["param_val"], int(r["seed"]), fmt_f(r["ratio"], 2), fmt_f(r["ari_R"], 3),
         fmt_f(r["ari_L"], 3), fmt_f(r["ari_Lsym"], 3), fmt_f(r["top_weight"], 3),
         int(r["small_R"]), fmt_f(r["overlap"], 3)]
        for _, r in fn.iterrows()
    ]

    lol = all_df[all_df["family"] == "Two blocks + long tail (lollipop)"].copy()
    lol["tail_len"] = lol["param_val"].astype(int)
    lol_g = lol.groupby("tail_len").agg(
        L=("ari_L", "mean"), Lsym=("ari_Lsym", "mean"), R=("ari_R", "mean"), Rsym=("ari_Rsym", "mean"),
        smooth_cap=("smooth_cap", "median"), dev_cap=("dev_cap", "median"), ratio=("ratio", "median"),
        top_weight=("top_weight", "median"), overlap=("overlap", "median")
    )
    lol_rows = [
        [int(idx), fmt_f(r["L"], 3), fmt_f(r["Lsym"], 3), fmt_f(r["R"], 3), fmt_f(r["Rsym"], 3),
         fmt_f(r["smooth_cap"], 1), fmt_f(r["dev_cap"], 1), fmt_f(r["ratio"], 2),
         fmt_f(r["top_weight"], 3), fmt_f(r["overlap"], 3)]
        for idx, r in lol_g.iterrows()
    ]
    # Add the extra tail=360 verification point
    lol_rows.append(["360 (1-seed check)", "0.061", "0.328", "-0.036", "0.059", "51452.1", "62411.5", "1.21", "0.043", "0.845"])

    sections.append(r"""---

## 5. Part II-A: Stress-Testing the Two-Caps Model (`dev_cap / smooth_cap`)

![Two-Caps Breakdown Across 1,751 Stress-Test Graphs](figures/stress_two_caps_breakdown.png)

### 5.1 Band Comparison: Stress Corpus (1,751 Graphs) vs. Original Report (1,950 Homogeneous SBMs)

""" + md_table(
        ["ratio = dev_cap / smooth_cap", "Graphs", "Mean ARI (R)", "Share > 0.95", "Share > 0.80", "Share Failed (< 0.10)", "Median max w(v)²"],
        band_rows,
        ["---", "---:", "---:", "---:", "---:", "---:", "---:"],
    ) + r"""

*(Original report baseline across 1,950 homogeneous ER-SBMs: `< 1` had 558 graphs, mean ARI `1.000`, `100.0%` perfect, `0.0%` failed; `1 to 3` had 402 graphs, mean ARI `0.718`, `61.7%` perfect, `25.6%` failed; `> 3` had 990 graphs, mean ARI `0.011`, `0.9%` perfect, `98.6%` failed.)*

### 5.2 All 7 False Positives (`ratio < 1` yet `ARI_R < 0.5`)

Every individual false-positive graph out of 262 graphs with `ratio < 1`:

""" + md_table(
        ["Family", "Param", "Seed", "ratio", "ARI R", "ARI L", "ARI Lsym", "ARI Rsym", "max w²", "Overlap"],
        fp_rows,
        ["---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:"],
    ) + r"""

**Why they happen:**
- On unrewired **Watts–Strogatz rings (`p_rewire = 0`)**, the 100-node ring itself has high diameter and small internal $\lambda_2$, so 15 cross-edges are enough for the Fiedler vector (`L`) and `R` alike to cut *across* the rings rather than between them (`ARI_L = 0.13`, `ARI_R = 0.28` — notably, `R` actually beats `L` on these!).
- On **Relaxed Caveman (`2 × 5*K10`)**, the 5-clique super-community has internal bridges between cliques that compete with the 3 inter-super-community bridges; even at `ratio = 0.969` (`seed = 10`, `p_rewire = 0.05`), `R` drops to `0.331` while `L` and `Lsym` stay at `1.000`.

### 5.3 All 22 False Negatives (`ratio > 3` yet `ARI_R > 0.8`)

Every individual false-negative graph out of 1,153 graphs with `ratio > 3`:

""" + md_table(
        ["Family", "Param", "Seed", "ratio", "ARI R", "ARI L", "ARI Lsym", "max w²", "Small R", "Overlap"],
        fn_rows,
        ["---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:"],
    ) + r"""

**Why they happen:** `ratio > 3` guarantees that a single remote vertex *can* capture a large fraction of $w$'s $L^2$ norm (`max w²` is indeed `0.25–0.80` on these 22 graphs), **not** that the *sign* of all remaining 199 vertices flips to the same side. When both communities are near-regular (`10-regular blocks`, `Hypercubes Q6`, `Watts-Strogatz p=0.5`, `Bipartite`), the small residual entries still align cleanly with the Fiedler sign split, giving balanced partitions (`Small R = 63–100`) and `ARI > 0.85` even up to `ratio = 40.97`!

### 5.4 The Lollipop Trap (Extending Report Experiment E3a to Long Tails)

![Lollipop Trap and Dense Scaling](figures/stress_lollipop_and_scaling.png)

""" + md_table(
        ["Tail Length", "ARI L", "ARI Lsym", "ARI R", "ARI Rsym", "smooth_cap", "dev_cap", "ratio", "max w²", "Overlap"],
        lol_rows,
        ["---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:"],
    ) + r"""

**Key insight:** In Experiment E3a (tails 0–8), `ratio` shot up from `0.22` to `34.5` and `Lsym` survived every length. Extending the sweep reveals two transitions:
1. **`Lsym` breaks sharply between tail length 16 and 32** (`1.000` $\to$ `0.007`), because once the tail's path cut has lower normalized conductance than the 5-edge core cut, even normalized Laplacian chops off the tail.
2. **Non-monotonic `ratio` (asymptotic false-positive trap):** For a path of length $L$ attached to a dense core of size $n_0$, $\text{dev\_cap} \sim (n_0 + L)L$ grows linearly-to-quadratically in $L$, while $\text{smooth\_cap} = 2/\lambda_2 \sim \frac{8}{\pi^2}L^2$ overtakes it (approaching $\text{ratio} \to \pi^2/12 \approx 0.822 < 1$ as $L \gg n_0$). Thus `max w²` drops back down (`0.995` $\to$ `0.043`), `overlap` with the Fiedler vector climbs back up (`0.086` $\to$ `0.845`), and `ratio` drops back toward `< 1` — **yet `R`, `L`, and `Rsym` all remain completely broken (`ARI ≈ 0`)** because the Fiedler vector itself is now cutting the tail!
""")

    # -----------------------------------------------------------------------
    # Section 6: Method Comparison, Head-to-Head Wins & Overturning Claim B
    # -----------------------------------------------------------------------
    methods = ["L", "Lsym", "R", "Rsym"]
    overall_rows = [
        [m, fmt_f(all_df[f"ari_{m}"].mean(), 4), fmt_f(all_df[f"ari_{m}"].median(), 4),
         fmt_f(all_df[f"nmi_{m}"].mean(), 4), f"{100*(all_df[f'ari_{m}'] > 0.95).mean():.1f}%",
         f"{100*(all_df[f'ari_{m}'] < 0.10).mean():.1f}%"]
        for m in methods
    ]

    def win_mat_md(thresh):
        rows = []
        for a in methods:
            row = [f"**{a}**"]
            for b in methods:
                if a == b:
                    row.append("—")
                else:
                    cnt = int((all_df[f"ari_{a}"] > all_df[f"ari_{b}"] + thresh).sum())
                    row.append(f"{cnt} ({100*cnt/len(all_df):.1f}%)")
            rows.append(row)
        return md_table(["Row beats Col (> " + str(thresh) + ")"] + methods, rows, ["---"] + ["---:"] * 4)

    # Top settings where Rsym beats Lsym
    s_cmp = sett.copy()
    s_cmp["Rsym_minus_Lsym"] = s_cmp["ari_Rsym"] - s_cmp["ari_Lsym"]
    s_cmp["R_minus_Lsym"] = s_cmp["ari_R"] - s_cmp["ari_Lsym"]
    rsym_wins = s_cmp[s_cmp["Rsym_minus_Lsym"] > 0.05].sort_values("Rsym_minus_Lsym", ascending=False)
    rw_rows = [
        [r["suite"], r["family"], r["param_val"], int(r["n_runs"]), fmt_f(r["ari_L"], 3), fmt_f(r["ari_Lsym"], 3),
         fmt_f(r["ari_R"], 3), fmt_f(r["ari_Rsym"], 3), f"+{r['Rsym_minus_Lsym']:.3f}", fmt_f(r["ratio"], 1)]
        for _, r in rsym_wins.iterrows()
    ]

    rsym_losses = s_cmp[s_cmp["Rsym_minus_Lsym"] < -0.15].sort_values("Rsym_minus_Lsym")
    rl_rows = [
        [r["suite"], r["family"], r["param_val"], int(r["n_runs"]), fmt_f(r["ari_L"], 3), fmt_f(r["ari_Lsym"], 3),
         fmt_f(r["ari_R"], 3), fmt_f(r["ari_Rsym"], 3), f"{r['Rsym_minus_Lsym']:.3f}", int(r["small_Rsym"]), fmt_f(r["ratio"], 1)]
        for _, r in rsym_losses.iterrows()
    ]

    r_wins = s_cmp[s_cmp["R_minus_Lsym"] > 0.02].sort_values("R_minus_Lsym", ascending=False)
    r_win_rows = [
        [r["suite"], r["family"], r["param_val"], int(r["n_runs"]), fmt_f(r["ari_L"], 3), fmt_f(r["ari_Lsym"], 3),
         fmt_f(r["ari_R"], 3), fmt_f(r["ari_Rsym"], 3), f"+{r['R_minus_Lsym']:.3f}", fmt_f(r["ratio"], 2)]
        for _, r in r_wins.iterrows()
    ]

    fam_rows = [
        [r["suite"], r["family"], int(r["n_graphs"]), fmt_f(r["L"], 3), fmt_f(r["Lsym"], 3),
         fmt_f(r["R"], 3), fmt_f(r["Rsym"], 3), fmt_f(r["med_ratio"], 2), fmt_f(r["med_topw"], 2), int(r["med_smallR"])]
        for _, r in fam.sort_values(["suite", "family"]).iterrows()
    ]

    sections.append(r"""---

## 6. Part II-B: Head-to-Head Method Comparison Across All 1,751 Graphs

![Mean Clustering ARI Across 35 Graph Families](figures/stress_method_heatmap.png)

### 6.1 Global Aggregate Metrics Across All 1,751 Runs

""" + md_table(["Method", "Mean ARI", "Median ARI", "Mean NMI", "Share > 0.95", "Share < 0.10"],
               overall_rows, ["---", "---:", "---:", "---:", "---:", "---:"]) + r"""

### 6.2 Pairwise Win-Count Matrices (Out of 1,751 Graphs)

**Margin > 0.05 ARI:**

""" + win_mat_md(0.05) + r"""

**Margin > 0.20 ARI (decisive wins):**

""" + win_mat_md(0.20) + r"""

### 6.3 Settings Where `Rsym` Beats `Lsym` (Overturning Report Claim B, Mean Gain > +0.05)

""" + md_table(["Suite", "Family", "Param", "Runs", "ARI L", "ARI Lsym", "ARI R", "ARI Rsym", "Rsym − Lsym", "Med Ratio"],
               rw_rows, ["---", "---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:"]) + r"""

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

""" + md_table(["Suite", "Family", "Param", "Runs", "ARI L", "ARI Lsym", "ARI R", "ARI Rsym", "R − Lsym", "Med Ratio"],
               r_win_rows, ["---", "---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:"]) + r"""

*(Note: Unnormalized `R` only beats `Lsym` in a handful of low-ARI regimes — e.g., unrewired Watts–Strogatz rings where `R` gets `0.265` vs `Lsym` `0.077`, and extreme `190 vs 10` size imbalance at `p_out=0.05` where `R` isolates the small block slightly better than `Lsym`'s noisy split `0.166` vs `0.094`. On one individual seed of `Two random trees (k=1)`, `R` hit `0.941` vs `Lsym` `0.622`, and on one `Spatial RGG (sep=4.5)` seed `R` hit `0.482` vs `-0.010`.)*

### 6.5 Settings Where `Rsym` Severely Trails `Lsym` (Mean Loss < −0.15)

""" + md_table(["Suite", "Family", "Param", "Runs", "ARI L", "ARI Lsym", "ARI R", "ARI Rsym", "Rsym − Lsym", "Small Rsym", "Med Ratio"],
               rl_rows, ["---", "---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:"]) + r"""

### 6.6 Summary by All 35 Topology Families

""" + md_table(["Suite", "Family", "Runs", "ARI L", "ARI Lsym", "ARI R", "ARI Rsym", "Med Ratio", "Med max w²", "Med Small R"],
               fam_rows, ["---", "---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:"]) + r"""
""")

    # -----------------------------------------------------------------------
    # Section 7: Real-World k-NN Parameter Sweep (Addressing Report Limitation)
    # -----------------------------------------------------------------------
    real_s = all_df[all_df["family"].str.startswith("Real kNN:")].copy()
    real_s["k"] = real_s["param_val"].astype(float).astype(int)
    real_s = real_s.sort_values(["family", "k"])
    real_rows = [
        [r["family"].replace("Real kNN: ", ""), int(r["k"]), int(r["n"]),
         fmt_f(r["ari_L"], 3), fmt_f(r["ari_Lsym"], 3), fmt_f(r["ari_R"], 3), fmt_f(r["ari_Rsym"], 3),
         int(r["small_L"]), int(r["small_Lsym"]), int(r["small_R"]), int(r["small_Rsym"]),
         fmt_f(r["smooth_cap"], 2), fmt_f(r["dev_cap"], 1), fmt_f(r["ratio"], 2)]
        for _, r in real_s.iterrows()
    ]

    sections.append(r"""---

## 7. Real-World Dataset $k$-NN Parameter Sweep (All 22 Connected Runs)

Addressing the original report's limitation (*"The real-data graphs use a single choice of $k$"*), we swept $k \in \{5, 10, 15, 30, 50\}$ with Gaussian weights ($\sigma$ = median neighbor distance) across 5 two-class datasets. (Iris at $k \in \{5, 10, 15\}$ is disconnected and therefore omitted.)

""" + md_table(
        ["Dataset", "k", "n", "ARI L", "ARI Lsym", "ARI R", "ARI Rsym", "sm L", "sm Lsym", "sm R", "sm Rsym", "smooth_cap", "dev_cap", "ratio"],
        real_rows,
        ["---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:"],
    ) + r"""

**Key takeaways from the $k$-NN sweep:**
- **Iris (0v1):** All 4 methods are `1.000` at both $k=30$ (`ratio = 0.15`) and $k=50$ (`ratio = 1.58`).
- **Wine (0v1):** `R` fails (`-0.003`, isolates 1 point) at **every** $k \in \{5, 10, 15, 30, 50\}$ (`ratio = 16.4–30.0`). `Rsym` matches `Lsym` (`0.823`) for $k \le 30$, then degrades sharply at $k = 50$ (`0.433` vs `Lsym` `0.740` and `L` `0.795`).
- **Digits (3v8), Digits (4v9), BreastCancer:** `L`, `R`, and `Rsym` ALL score `~0.000` at **every** $k$ from 5 to 50 (`ratio = 141–179`), cutting off 1–15 extreme outlier points. **Only `Lsym`** recovers the classes (`0.79–0.86` on Digits 3v8, `0.68–0.84` on Digits 4v9, and `0.71–0.78` on BreastCancer for $k \ge 15$). Thus the Digits failure in the original report is structural (high-dimensional Gaussian-kernel outliers), not an artifact of $k = 30$.
""")

    # -----------------------------------------------------------------------
    # Section 8: Minor, Subtle & Domain-Specific Findings
    # -----------------------------------------------------------------------
    sections.append(r"""---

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
""")

    # -----------------------------------------------------------------------
    # Section 9: Complete Data Appendix — ALL 144 Parameter Settings
    # -----------------------------------------------------------------------
    sett_rows = [
        [r["suite"], r["family"], f"{r['param_name']}={r['param_val']}", int(r["n_runs"]),
         fmt_f(r["ari_L"], 2), fmt_f(r["ari_Lsym"], 2), fmt_f(r["ari_R"], 2), fmt_f(r["ari_Rsym"], 2),
         fmt_f(r["nmi_L"], 2), fmt_f(r["nmi_Lsym"], 2), fmt_f(r["nmi_R"], 2), fmt_f(r["nmi_Rsym"], 2),
         int(r["small_R"]), int(r["small_Rsym"]),
         fmt_f(r["smooth_cap"], 2), fmt_f(r["dev_cap"], 2), fmt_f(r["ratio"], 2),
         fmt_f(r["top_weight"], 2), fmt_f(r["overlap"], 2)]
        for _, r in sett.iterrows()
    ]

    sections.append(r"""---

## 9. Complete Data Appendix: All 144 Stress-Test Parameter Settings (1,751 Runs)

Every setting from Suites S1–S10 with mean ARI, mean NMI, median smaller-side sizes (`smR`, `smRs`), median smoothness cap (`smCap`), median deviation cap (`dvCap`), median cap ratio (`Rat`), median localization (`w²`), and median Fiedler overlap (`Ovl`).

""" + md_table(
        ["Suite", "Family", "Setting", "N", "ARI L", "ARI Ls", "ARI R", "ARI Rs", "NMI L", "NMI Ls", "NMI R", "NMI Rs", "smR", "smRs", "smCap", "dvCap", "Rat", "w²", "Ovl"],
        sett_rows,
        ["---", "---", "---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:"],
    ))

    # -----------------------------------------------------------------------
    # Section 10: Concrete Recommendations & Reproducibility
    # -----------------------------------------------------------------------
    sections.append(r"""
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
""")

    report_text = "\n".join(sections)
    OUT.write_text(report_text, encoding="utf-8")
    print(f"Wrote {OUT} ({len(report_text):,} bytes, {report_text.count(chr(10)):,} lines)")


if __name__ == "__main__":
    build_report()
