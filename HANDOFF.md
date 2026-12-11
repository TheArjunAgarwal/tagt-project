> **Superseded.** Notes handed between work sessions. Everything listed here as pending has been done; see `README.md` and `Report.pdf`. The statement of eq. 2.7's constants below is wrong (the code is right).

---
artifact_contract: "ce-handoff/v1"
created_at: "2026-12-11T05:42:00Z"
title: "TAGT Project 2: Resistance-Based Graph Clustering — Audit, Unification & Report Handoff"
summary: "Complete mathematical, experimental, and engineering handoff after fixing reslap.py and rerunning the 36-family stress test, ready to finish E4-E5, generate diagrams, and build Report.pdf."
keywords: ["resistance-laplacian", "spectral-clustering", "tagt-project", "deshpande-lather", "handoff"]
cwd: "c:/Users/ADMIN/Documents/Study/CMI/Sem 3/TAGT/tagt-project"
resume_focus: "Finish E4-E5 in run_experiments.py, build plots.py visual graph/embedding diagrams, update report_text.py/build_report.py/make_pdf.py, and export verified Report.pdf."
repository: "github.com/arewecoding/tagt-project"
repo_root_sha: "ef45fdbe49d1dc4ecb09238b4ea0e167864b0519"
branch: "main"
head: "2b72142977be5a0057fcdfa68a3603571b64b4fd"
worktree_path: "c:/Users/ADMIN/Documents/Study/CMI/Sem 3/TAGT/tagt-project"
---

# Session Handoff — TAGT Project 2 (`tagt-project`)

> **State at handoff:** Work was stopped mid-Step 3 by explicit user instruction. **Do not assume anything is committed:** `tagt-project/` has uncommitted modifications from Steps 1–3, which were intentionally left untouched (not committed or stashed).

---

## 1. Objective & What the User Asked For

### Course & Problem
- **Course:** Topics in Applied Graph Theory (CMI, Sem 3) — **Project 2: Resistance-Based Graph Clustering: A Small Empirical Study**.
- **Brief (machine-local):** `c:/Users/ADMIN/Documents/Study/CMI/Sem 3/TAGT/project (1).pdf`.
- **Reference paper:** P. Deshpande & G. Lather, *Spectral properties of the resistance Laplacian with applications to data clustering and anomaly detection* (`arXiv:2609.04768v1`), local copy at `2609.04768v1.pdf`.
- **Companion study notes (machine-local):**
  - `c:/Users/ADMIN/Documents/Study/CMI/Sem 3/TAGT/notes/Resistance_Clustering_Complete_Notes.md` (standalone revision notes written earlier in this session).
  - `C:/Users/ADMIN/.gemini/antigravity/brain/0ed6c422-058f-4e42-bf65-3c2917c2ebe9/project2_revision_guide.md` (session revision guide).

### Team & Git Remotes
- **Teammate 1:** Rushikesh Vishwasrao (`MDS202527`) — authored the initial baseline implementation and small-scale report (`ef45fdbe49d1dc4ecb09238b4ea0e167864b0519`, *"rushi bhaiya's work"*).
- **Teammate 2:** Arjun Maneesh Agarwal (GitHub `TheArjunAgarwal`) — added the 35-family stress-test suite (`2b72142977be5a0057fcdfa68a3603571b64b4fd`, *"stress test"*).
  - *Note:* Arjun's roll number did not appear in any workspace or git metadata; confirm it with the user before finalizing the title block / pushing.
- **Git remotes in `tagt-project/`:**
  - `origin`: `https://github.com/arewecoding/tagt-project.git` (user's fork — target for eventual push after review)
  - `upstream`: `https://github.com/TheArjunAgarwal/tagt-project.git` (partner's repo)
- **Machine-local sibling directory to ignore:** `c:/Users/ADMIN/Documents/Study/CMI/Sem 3/TAGT/research prject` is an older untracked CRLF copy of `ef45fdbe`. Leave it untouched; all active work lives in `tagt-project/`.

### Explicit User Instructions
1. **Audit all code and experiments from both teammates** to find **any and all bugs** in the implementation and experimentation process, ensuring every empirical conclusion is genuine rather than an implementation artifact.
2. **Organize both teammates' work cleanly in one place** inside `tagt-project/`.
3. **Follow the research funnel:** start from Arjun's large-scale sweep across many graph types, **narrow down to a small number of interesting graph types**, **build clear visual diagrams of those graphs and their embeddings** (which the large-scale stress test lacked), and **study/explain mathematically and experimentally why unusual phenomena happen** (especially cases where resistance clustering beats or loses to ordinary Laplacian clustering).
4. **Keep the final report simple, clear, readable, and completely rigorous** — no hand-waving, no bloated jargon, and no overly deep rabbit holes. Produce the unified final report (`Report.ipynb`, `Report.html`, `Report.pdf`).
5. **Do not commit/push to GitHub automatically** until work is reviewed/approved (and ask/confirm before mutating remote).

*Attribution note:* The specific 6-step execution plan, the pure-NumPy 1D 2-means comparison (`kmeans2_1d`), and the 6-figure visual design below were the previous agent's concrete plan implementing the user's high-level directives above.

---

## 2. Audit Findings: All Bugs Identified & Fix Status

Nine implementation or experimental-methodology bugs were found across `reslap.py`, `stress_test/`, `graphs.py`, and `make_pdf.py`. **Eight are already fixed and verified on disk; one (`make_pdf.py`) remains pending for Step 5.**

| # | Bug / Issue | Location | Fix Applied / Status |
|---|---|---|---|
| 1 | **Self-loops silently corrupt `Lsym`:** `deg = A.sum(axis=1)` included `A[i,i]` while `L = diag(deg) - A` cancelled it, shifting `Lsym` while leaving `L`, `R`, `Rsym` unchanged. | `reslap.py` (`resistance`, L17–L45) | **FIXED.** Explicitly zeroes diagonal `np.fill_diagonal(A, 0.0)` before computing `deg` (`L29–L36`). Verified `\|<Lsym_base, Lsym_loop>\| = 1.0000` on Karate with `A[0,0]=100`. |
| 2 | **No symmetry, non-negativity, finiteness, or `n >= 2` validation:** `scipy.linalg.eigh` silently read only the lower triangle of asymmetric `A` (violating Thm 2.4), accepted single negative weights, and crashed with `IndexError` on `n < 2`. | `reslap.py` (`resistance`, L17–L32) | **FIXED.** Raises `ValueError` for non-square, `n < 2`, non-finite, asymmetric (`atol=1e-10, rtol=1e-10`), or negative weights (`< -1e-12`). |
| 3 | **Scale-dependent connectivity check (`assert lam[1] > 1e-9`):** Violated $\lambda_2(cA)=c\lambda_2(A)$ and falsely threw `"graph is not connected"` on tiny edge weights (`scale=1e-10`) and raw Wine Gaussian $k$-NN with small $\sigma$. | `reslap.py` (`resistance`, L34–L42) | **FIXED.** Uses structural `scipy.sparse.csgraph.connected_components(A > 0)` plus relative conditioning guard `lam[1] > 1e-13 * max(lam[-1], 1e-300)`. Verified across `1e-12 .. 1e+200` (`rel_Thm2.4 ~ 4e-16`). |
| 4 | **Floating-point zero fracturing & sign-flip ambiguity in `sign_split(v)`:** Raw `(v >= 0)` fractured mathematical zero entries (`±1.45e-15` float noise) into disconnected components (notably **Davis Southern Women**, `n=32`, simple eigenvalue, 30 exact-zero entries shattered into `1/4` components) and varied between `v` and `-v`. | `reslap.py` (`canonicalize_vec`, `sign_split`, L62–L85) | **FIXED.** Zero-tolerance snapping (`\|v_i\| <= 1e-10 * max\|v\|`) + canonical orientation. Davis Southern Women is now `1/1` connected. Also added exact pure-NumPy `kmeans2_1d(v)`, `best_sweep_ari(y, v)`, and overflow-safe normalized `diagnostics()` (`L88–L185`). |
| 5 | **Non-deterministic `hash()` seeding in stress test:** Python 3 randomizes `hash((suite, family, ...))` per process via `PYTHONHASHSEED`, causing `stress_clustering.py` to draw different graphs every run. | `stress_test/stress_clustering.py` (`stable_seed`, L25–L29, L233) | **FIXED.** Replaced with `stable_seed(*parts)` via `hashlib.sha256`. Verified bit-for-bit identical SHA-256 across `PYTHONHASHSEED=1` and `PYTHONHASHSEED=4242`. |
| 6 | **Cross-community edge leakage in `join_two_graphs` & `make_caveman_two_super`:** Rewiring inside `super_block()` could disconnect a community internally, and `join_two_graphs` connected every component directly to `comps[0]` (community 0), silently adding extra cross-community edges. | `stress_test/stress_clustering.py` (`ensure_internal_connected`, `join_two_graphs`, `make_caveman_two_super`, L31–L89, L188–L206) | **FIXED.** Rewiring rejects moves that disconnect a super-community, and `join_two_graphs` repairs internal components inside `G0`/`G1` separately before adding `k_cross` cross-edges. |
| 7 | **Missing CSV generators + `rel_Thm2.4` floor bug:** `stress_test/generate_report.py` (`L38, L42`) read `catalog_rsym_amhm.csv` and `summary_by_setting.csv`, which no script in the repo generated; `test_invariants.py` also needed scale-relative Theorem 2.4 residual without denominator clamping at `1e-30`. | `stress_test/test_invariants.py` (`L261–L268, L566–L595`), `stress_test/analyze_stress.py` (`L63–L86`) | **FIXED & RERUN.** Both CSVs are now emitted automatically, and relative Theorem 2.4 residual uses denominator `max(..., 1e-300)`. Also normalized `t / t_mean` in `reslap.py:L159` to prevent float64 square overflow at `scale=1e200`. |
| 8 | **Wine dataset mismatch vs. Paper Fig. 6 & `loky` subprocess stderr noise:** Paper Fig. 6 (`wine [1-2]`, $n=119$) uses 0-indexed classes `[1, 2]` (`71 + 48 = 119`), while baseline only ran `[0, 1]` (`n=130`). `sklearn.neighbors.kneighbors_graph` also spawned `wmic` via `joblib/loky`, throwing harmless tracebacks in Windows sandboxes. | `graphs.py` (`knn_graph`, L168–L186), `stress_test/stress_clustering.py` (`L401–L408`) | **FIXED.** Added `Wine (1v2)` alongside `Wine (0v1)` in `stress_clustering.py`, and rewrote `graphs.knn_graph(X, k, sigma_scale=1.0)` in pure SciPy (`cdist` + `np.argpartition`). |
| 9 | **Hardcoded `Python314` `nbconvert` path in `make_pdf.py`:** Fails because active environment is `Python312`. | `make_pdf.py` (`L13`) | **PENDING (Step 5).** Replace `NBCONVERT` with `[sys.executable, "-m", "nbconvert", ...]`. |

*Note on rounding rules (conclusions check):* During audit we tested `sign_split(v >= 0)` vs. exact `kmeans2_1d(v)` vs. `best_sweep_ari(y, v)` on asymmetric SBMs. That check confirmed that on **size-imbalanced SBMs (`190v10`, `180v20`)**, `Lsym` and `Rsym` eigenvectors both separate well under `kmeans2_1d`, whereas `sign_split` crushes `Lsym` because $D_G$-orthogonality pushes the large cluster's mean onto `0`; whereas on **Core–Periphery (`60@0.5 vs 140@0.05, p_out=0.10`)**, `Rsym` genuinely beats `Lsym` under **all** rounding rules (`1D 2-means = 0.98`, `oracle = 1.00` vs `Lsym <= 0.07`). Every finding in our planned report distinguishes these two mechanisms explicitly.

---

## 3. Verified Mathematical & Empirical Summary (For the Report Prose)

Every pattern observed in the 1,756-run stress test and focused experiments reduces to two clean spectral trade-offs (grounded in Deshpande & Lather, `arXiv:2609.04768v1`):

1. **Unnormalized Resistance (`R`) — Theorem 2.16 "Two-Caps" Competition:**
   On $w \perp \mathbf{1}$ ($\|w\|_2 = 1$), $\mathcal{R} = 2L^\dagger + 2n\bar{d}P + nP\Delta P$ (Thm 2.4) where $\delta_i = d_i - \bar{d} = (t_i - \bar{t})/n$, so maximizing $w^\top \mathcal{R} w$ trades:
   - **Smoothness cap** $= 2/\lambda_2$ (attained by Fiedler vector $u_2$), vs.
   - **Deviation cap** $= n\delta_{\max}$ (attained at the most remote vertex).
   - Ratio $\rho = n\delta_{\max} / (2/\lambda_2)$ predicts localization cleanly across 1,756 runs: $\rho < 1 \implies 94.4\%$ perfect (`ARI > 0.95`, `mean = 0.968`), whereas $\rho > 3 \implies 92.1\%$ failure (`ARI < 0.10`, `median max w_i^2 = 0.993`).
   - **Why degree regularity rescues `R`:** `10-regular` blocks (`S1`, `E1b`) and `Hypercubes Q6` (`S8`) have nearly uniform degrees so $\delta_{\max} \approx 0$, allowing `R` to stay at `ARI = 1.00` up to ~120 cross-edges (`mean ARI = 0.78` overall vs. SBM collapsing at ~20–40 cross-edges).
   - **Internal-bottleneck / Lollipop caveat:** If $\lambda_2$ measures an *internal* bottleneck rather than the inter-community cut (unrewired rings, Caveman cliques, or attached tail length $L \ge 8$), `L` and `Rsym` break at $L=8$ and `Lsym` breaks at $L=32$. For very long tails ($L \gg n_0$), $\mathrm{smooth\_cap} \sim L^2$ overtakes $\mathrm{dev\_cap} \sim nL$ so $\rho \to \pi^2/12 < 1$ even though *all* methods cut the tail instead of the communities.

2. **Normalized Resistance (`Rsym`) — Proposition 1: Exact Rank-2 $(\mathcal{R}_0, \mathcal{T})$ Identity (4-line proof from eq. 2.7):**
   From eq. (2.7), $R = \frac{1}{2}(t\mathbf{1}^\top + \mathbf{1}t^\top) - 2L^\dagger - \frac{2K(G)}{n}\mathbf{1}\mathbf{1}^\top$ where $K(G) = \frac{1}{2}\sum_i t_i = \frac{n\bar{t}}{2}$. Therefore $\mathcal{R} = \mathcal{T} - R = \mathcal{R}_0 + 2L^\dagger$ with rank-2 perturbation $\mathcal{R}_0 = \mathcal{T} - c\mathbf{1}^\top - \mathbf{1}c^\top$, $c_i = \frac{1}{2}t_i - \frac{K(G)}{n}$ ($\mathbf{1}^\top c = 0$). On $\{x : \mathbf{1}^\top \mathcal{T} x = 0\}$:
   - Any $x \in \mathbf{1}^\perp \cap (\mathcal{T}\mathbf{1})^\perp$ (dim $n-2$) satisfies $\mathbf{1}^\top x = c^\top x = 0$, hence $\mathcal{R}_0 x = \mathcal{T} x$ ($\mu = 1$ with multiplicity $n-2$).
   - The remaining 1D direction $x_i^* = \frac{1}{t_i} - \frac{1}{\bar{t}}$ ($\mathbf{1}^\top \mathcal{T} x^* = 0$) solves $\mathcal{R}_0 x^* = \mu_0 \mathcal{T} x^*$ **exactly** with
     $$\mu_0 = \frac{\mathrm{AM}(t)}{\mathrm{HM}(t)} = 1 + \left(\frac{\mathrm{AM}(t)}{\mathrm{HM}(t)} - 1\right) \ge 1.$$
   Adding $2L^\dagger$ yields a competition between **transmission heterogeneity** $\mathrm{AM}(t)/\mathrm{HM}(t) - 1$ (`am_hm_excess`) and **normalized smoothness** $2/(\lambda_2 \bar{t})$ (`norm_smooth_cap`), measured by `norm_ratio`:
   - **When heterogeneity is *within* communities** (`BA` scale-free, heavy-tailed `DC-SBM`, `Les Misérables`, 64D Gaussian `Digits` $k$-NN): `norm_ratio > 1` locks `Rsym` onto $x_i^* = 1/t_i - 1/\bar{t}$ (`\|corr\| > 0.98`), grouping hubs across both communities against peripheral leaves and shattering scale-free graphs into up to 52 components (`Les Misérables`: hubs vs. 15 peripheral components; `Digits 3v8`: `Rsym ≈ 0` at every $k \in \{5..50\}$). In `BA(100, m=3)` (`S3`/`E4`), **periphery-to-periphery bridges** keep leaf $t_i$ and $\lambda_2$ smaller, rescuing `Rsym` (`ARI = 1.00` vs. `0.00` for hub bridges at $k_{\text{cross}}=50$).
   - **When `Rsym` beats `Lsym`:**
     1. *Size imbalance (`190v10`, `180v20`):* `Lsym`'s $D_G$-orthogonality shifts `0` into the giant block (`sign_split ARI = 0.08–0.53` vs. `Rsym = 0.70–1.00`, even though `1D 2-means` puts `Lsym` at `0.86–0.98`).
     2. *Core–Periphery (`60@0.5 vs 140@0.05`, `p_out=0.10`) & Density Imbalance (`100@0.4 vs 100@0.04`):* No low-conductance cut separates core from periphery (`Lsym <= 0.07` under *all* thresholds including oracle!), whereas `1/t_i - 1/t_bar` directly aligns with dense core vs. sparse periphery (`Rsym`: `sign_split = 0.41`, `1D 2-means = 0.98`, `oracle = 1.00` on Core–Periphery; `sign_split = 0.84–0.94`, `1D 2-means = 1.00` on Density Imbalance).

---

## 4. Current Workspace Inventory (What Is Done, Partial, or Not Started)

Git status at handoff shows **23 modified tracked files** plus `results/E1b_regular.csv` (new) and `__pycache__/*.pyc` (untracked):

### Step 1 — DONE & VERIFIED
- `reslap.py` (`L1–L202`): Input validation, diagonal zeroing, `csgraph.connected_components`, zero-snapped `sign_split`, `canonicalize_vec`, pure-NumPy `kmeans2_1d`, `best_sweep_ari`, overflow-safe `diagnostics()` with normalized `am_hm_excess` / `norm_smooth_cap` / `norm_ratio` / `corr_inv_t`.
- `test_reslap.py` (`L1–L192`): All 24 assertions (original 16 + rank-2 identity, validation, self-loop/scale invariance, zero-snapping on `P9`/`Spider`/`Davis Southern Women`, `kmeans2_1d`) **passed (`python test_reslap.py`, exit 0)**.

### Step 2 — DONE & VERIFIED
- `stress_test/test_invariants.py`: Updated for post-fix `ValueError` checks, relative Thm 2.4 residual, and writes both `stress_test/results/catalog_invariants.csv` and `catalog_rsym_amhm.csv` + `adversarial_results.csv` + `scaling_benchmark.csv`. Exited 0 cleanly (`Davis Southern Women` now `1/1`; only degenerate-eigenspace `Star S_50`, `K_{5,45}`, `Spider(5,10)` disconnected for `R`).
- `stress_test/stress_clustering.py`: Deterministic `stable_seed`, fixed `join_two_graphs` & `make_caveman_two_super`, tracks `n_dropped`, includes `Wine (1v2)`. Re-run completed (`1,756` rows across `36` families, `149` settings in `stress_test/results/stress_clustering_all.csv`).
- `stress_test/analyze_stress.py`: Emits both `summary_by_family.csv` and `summary_by_setting.csv` + 3 regenerated PNGs in `stress_test/figures/`.
- `stress_test/generate_report.py` $\to$ `stress_test/STRESS_TEST_REPORT.md` (765 lines): Regenerated cleanly from CSVs. *(Minor cosmetic detail if desired later: one `fr"""` block in `generate_report.py:L72–L106` emitted literal `\\mathcal` instead of `\mathcal` in lines 7, 25–27 of `STRESS_TEST_REPORT.md`.)*

### Step 3 — CODE COMPLETE; CSV GENERATION PARTIAL (~65% DONE)
- `graphs.py` (`L1–L190`) and `run_experiments.py` (`L1–L125`) are completely updated.
- **Already generated in `results/`:**
  - `results/E1_separation.csv` (40 seeds $\times$ 12 `p_out`)
  - `results/E1b_regular.csv` (30 seeds $\times$ 8 `k_cross` $\times$ 2 topologies: `10-regular` vs `SBM (avg deg 10)`)
  - `results/E2_density.csv` (40 seeds $\times$ 9 `avg_degree`)
  - `results/E3a_tail.csv` (30 seeds $\times$ 9 `tail_length` $\in [0, 64]$)
  - `results/E3b_shortcuts.csv` (30 seeds $\times$ 10 `extra_edges` $\in [0, 100]$)
- **NOT generated yet (task was cancelled during `E4_ba_bridges`):**
  - `results/E4_ba_bridges.csv` (`ba_two_blocks`, `bridge_mode in ["hubs", "random", "periphery"]`, `k_cross in [5, 10, 20, 35, 50]`, 30 seeds)
  - `results/E5_imbalance.csv` (`size_imbalance`, `size_imbalance_p001`, `core_periphery`, `density_imbalance`, 30 seeds each)

### Step 4 — NOT STARTED (`plots.py` & Focused Visual Diagrams)
Planned module `plots.py` creating **6 publication-grade figures** saved to `figures/` and displayed cleanly from short cells in `Report.ipynb`:
1. `figures/fig1_toy_mechanisms.png` — Side-by-side node-link diagrams: Bowtie ($n=6$), Two $K_4$ + 2-edge tail ($n=10$), and a small 2-block Barabási–Albert hub-bridged graph ($n\approx 28$) comparing `Lsym` (block split) vs `Rsym` (hubs vs periphery split).
2. `figures/fig2_screening_and_caps.png` — Horizontal summary of representative families from `stress_test/results/summary_by_family.csv` across the 4 structural regimes + Unnormalized Two-Caps phase curve (`ARI(R)` vs `dev_cap/smooth_cap`) + Normalized Rank-2 phase curve (`corr_inv_t` vs `norm_ratio`).
3. `figures/fig3_balanced_and_regular.png` — `E1` separation + `E2` density (+ $\delta_v$ vs degree) + `E1b` `10-regular` vs matched SBM (`k_cross`) with visual regular-vs-SBM graph inset.
4. `figures/fig4_tails_and_ba_hubs.png` — Top row: node-link diagrams of short-tail ($L=2$) vs long-tail ($L=16$) cuts and `BA` hub-bridged vs periphery-bridged splits; Bottom row: `E3a` ($L=0..64$), `E3b`, and `E4` (`hubs` vs `random` vs `periphery`).
5. `figures/fig5_imbalance_and_core_periphery.png` — Top: node-link diagrams + **1D sorted eigenvector plots** for `180v20` (`Lsym`'s squashed cluster crossing `y=0`) and `Core–Periphery` (`60@0.5 vs 140@0.05, p_out=0.10`, showing `Rsym` cleanly sorting core vs periphery while `Lsym` scrambles them); Bottom: `E5` sweeps comparing solid **`sign_split`** vs dashed **`1D 2-means` (`kmeans2_1d`)**.
6. `figures/fig6_real_datasets.png` — Node-link diagrams of Zachary's Karate Club (`R` isolating vertex 11) and Les Misérables (`Lsym` vs `Rsym` 15 peripheral components), plus Wine `[1,2]` ($n=119$, matching Paper Fig. 6) 2D PCA / 1-outlier highlight and $k$-NN sweep curves (`Iris`, `Wine 1v2`, `Wine 0v1`, `Digits 3v8`).

### Step 5 — NOT STARTED (`report_text.py`, `build_report.py`, `make_pdf.py`, `Report.*`)
- `report_text.py`, `build_report.py`, `make_pdf.py`, and `Report.ipynb` / `Report.html` / `Report.pdf` are currently **still at baseline commit `2b72142`**.
- Fix `make_pdf.py:L13` (`Python314` $\to$ `[sys.executable, "-m", "nbconvert", ...]`).
- Rewrite `report_text.py` & `build_report.py` with clean plain-English prose citing exact post-run CSV numbers (never extrapolate before `E4` & `E5` finish!), rebuild `Report.ipynb` $\to$ `Report.html` $\to$ `Report.pdf`, and visually inspect all PNGs and `Report.pdf` pages.

### Step 6 — NOT STARTED (Repo Cleanup & Final Verification)
- Add `.gitignore` (`__pycache__/`, `*.pyc`, `.ipynb_checkpoints/`), remove stale legacy `figures/` PNGs if superseded by `fig1`–`fig6`, delete `__pycache__/`, write `README.md` & update `PLAN.md`, run final `python test_reslap.py` + `git status`, and ask user for Arjun's roll number and permission before `git commit` / `git push origin main`.

---

## 5. Critical Environment Pitfalls (Windows / Python 3.12)

1. **Active interpreter:** `C:\Users\ADMIN\AppData\Local\Programs\Python\Python312\python.exe` (both `nbconvert` and `nbclient` are installed here; the `Python314` path in `make_pdf.py:L13` is wrong).
2. **Do NOT use `sklearn.cluster.KMeans` or `sklearn.neighbors.kneighbors_graph` in Windows sandboxes:** `joblib/loky` runs `wmic` in `_count_physical_cores_win32()`, causing hangs or ugly tracebacks. Use `reslap.kmeans2_1d` and `graphs.knn_graph` instead.
3. **MathJax in `Report.pdf`:** `jupyter-nbconvert --to html` loads MathJax 2.7.7 from `https://cdnjs.cloudflare.com/...`. Headless Chrome inside a network-blocked sandbox will fail to load MathJax and leave raw `$...$` syntax in `Report.pdf`. Always run headless Chrome with network access enabled when printing `Report.html` $\to$ `Report.pdf`, and inspect the rendered PDF pages to verify typeset equations.
4. **PowerShell 5.1:** On Windows PowerShell 5.1, use `;` (not `&&`/`||`) and pipe multiline inline scripts via `@' ... '@ | python -`.

---

## 6. Recommended Next Steps (Single Sequential Path)

1. **Finish Step 3:** Generate the two remaining CSVs (`results/E4_ba_bridges.csv` and `results/E5_imbalance.csv`) by running `E4` and `E5` (or `python run_experiments.py`), and inspect all 7 CSVs in `results/` to verify zero NaNs and grab exact summary numbers.
2. **Execute Step 4:** Implement `plots.py` producing `figures/fig1_...` through `figures/fig6_...`; run it standalone and visually inspect every PNG for label overlaps or clipping.
3. **Execute Step 5:** Update `report_text.py`, `build_report.py`, and `make_pdf.py` (fixing `Python314` $\to$ `sys.executable`), build `Report.ipynb` $\to$ `Report.html` $\to$ `Report.pdf`, and visually inspect pages of `Report.pdf` to verify MathJax rendering and layout.
4. **Execute Step 6 & hand back to user for commit/push:** Clean up `__pycache__` and superseded baseline figures, write `.gitignore` + `README.md` + updated `PLAN.md`, run `python test_reslap.py`, and check with the user regarding Arjun's roll number and `git push origin main`.
