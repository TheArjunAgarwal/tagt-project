"""The written parts of the report. build_report.py places them between the code cells.

Every number quoted here was read off the CSV files in results/ and stress_test/results/
after the final run (see the reproduction commands at the end of the report).
"""
TEXT = {}

TEXT["title"] = r"""
# Resistance-based graph clustering: a small empirical study
### Topics in Applied Graph Theory — Project 2

**Team:** Rushikesh Vishwasrao (MDS202527) and Arjun Maneesh Agarwal (BMC202413)

---
"""

TEXT["method"] = r"""
## 2. The four methods

Throughout, $G$ is a connected graph on $n$ vertices with adjacency matrix $A$, degree matrix $D_G$ and Laplacian $L=D_G-A$, with eigenvalues $0=\lambda_1<\lambda_2\le\dots\le\lambda_n$. $L^\dagger$ is the Moore–Penrose inverse of $L$. We follow Deshpande and Lather [1]; theorem and section numbers refer to that paper.

**Effective resistance.** Treat every edge as a unit resistor. The effective resistance between $i$ and $j$ is

$$r_{ij}=(L^\dagger)_{ii}+(L^\dagger)_{jj}-2(L^\dagger)_{ij}.$$

It is small when $i$ and $j$ are joined by many short paths and large when they are joined only through a bottleneck. The **transmission** of a vertex is $t_i=\sum_j r_{ij}$: small for a vertex near the "centre" of the graph, large for a remote one.

**Resistance Laplacian (equation (1)).** With $R=[r_{ij}]$ and $\mathcal T=\operatorname{diag}(t_1,\dots,t_n)$,

$$\mathcal R=\mathcal T-R,\qquad x^\top\mathcal R\,x=\sum_{i<j}r_{ij}(x_i-x_j)^2 .$$

$\mathcal R$ is symmetric, positive semidefinite and $\mathcal R\mathbf 1=0$, like $L$. For $L$ one *minimises* $x^\top Lx$ (a large weight means "close"); for $\mathcal R$ one *maximises* $x^\top\mathcal Rx$ (a large resistance means "far apart").

We compare four ways of turning a graph into one number per vertex, so that "resistance vs Laplacian" is not confused with "normalized vs unnormalized":

| | Unnormalized | Normalized |
|---|---|---|
| **Laplacian** | **L**: Fiedler vector (2nd-smallest eigenvector of $L$) | **Lsym**: 2nd-smallest solution of $Lx=\lambda D_Gx$ (normalized cut, Shi–Malik [3]) |
| **Resistance** | **R**: top eigenvector of $\mathcal R$ (resistance ratio cut, Theorem 3.4) | **Rsym**: top solution of $\mathcal Rx=\mu\mathcal Tx$ (normalized resistance cut, Theorem 3.7) |

**Turning the vector into two clusters.** The paper splits the vertices by the **sign** of the vector (Section 3.3); this is our main rule. Because a sign split can fail even when the vector itself separates the clusters well, we also record the best split by **1-D 2-means** (the threshold that minimises the within-cluster sum of squares; computed exactly). Where the two rules disagree we say so.

**Score.** The adjusted Rand index (ARI) between the computed split and the planted communities: 1 means identical, about 0 means no better than chance. We also record the size of the smaller side, which shows at once when a method has cut off only a handful of vertices.
"""

TEXT["theory"] = r"""
## 3. Why a resistance method can disagree with a Laplacian method

This section contains all the mathematics we use to explain the experiments. Part 3.1 is from the paper; Part 3.2 is a short observation of our own, proved here.

**Notation (Section 2.1 of [1]).** Let $d_i=(L^\dagger)_{ii}$, let $\bar d$ be their mean and $\delta_i=d_i-\bar d$ (the *resistance deviation*). From the formula for $r_{ij}$ and $L^\dagger\mathbf 1=0$,

$$t_i=n\,d_i+\operatorname{tr}L^\dagger,\qquad \bar t=2\operatorname{tr}L^\dagger,\qquad t_i-\bar t=n\,\delta_i .$$

So $\delta_i>0$ means vertex $i$ is more remote than average, and $\delta_i<0$ means it is more central. Lemma 2.1 writes $R=d\mathbf 1^\top+\mathbf 1d^\top-2L^\dagger$, hence

$$\mathcal R \;=\; \underbrace{\big(\mathcal T-d\mathbf 1^\top-\mathbf 1d^\top\big)}_{=:\ \mathcal R_0\ \text{(depends only on the diagonal of }L^\dagger)} \;+\; 2L^\dagger . \tag{$*$}$$

The term $2L^\dagger$ has the same eigenvectors as $L$, with eigenvalues $2/\lambda_i$, so on its own it would reproduce Laplacian clustering. Everything new comes from $\mathcal R_0$, which only "sees" how remote each vertex is.

### 3.1 Unnormalized R: a smoothness term against a remoteness term (paper, Theorems 2.4 and 2.16)

For a unit vector $w\perp\mathbf 1$, ($*$) gives $w^\top\mathcal Rw = 2n\bar d + 2\,w^\top L^\dagger w + n\sum_v\delta_v w(v)^2$, so the top eigenvector of $\mathcal R$ maximises

$$\underbrace{2\,w^\top L^\dagger w}_{\text{smoothness term}}\;+\;\underbrace{n\sum_v\delta_v\,w(v)^2}_{\text{deviation term}} .$$

Each term has a simple ceiling:

- the smoothness term is at most $2/\lambda_2$, reached exactly at the Fiedler vector (the community vector);
- the deviation term is at most $n\,\delta_{\max}$, approached by putting all of $w$ on the single most remote vertex.

We call these the **smoothness cap** and the **deviation cap**, and their quotient

$$\rho \;=\; \frac{n\,\delta_{\max}}{2/\lambda_2}$$

the **cap ratio**. If $\rho$ is small, $w$ should look like the Fiedler vector; if $\rho$ is large, $w$ should pile up on a few remote vertices and the sign split should cut them off. The caps are bounds, so this is a *prediction*, not a theorem; we test it on every graph.

**A leaf is always remote.** If $v$ has a single neighbour $u$, every path from $v$ passes through $u$, so $r_{vj}=1+r_{uj}$ for all $j\ne v$ (resistors in series). Summing, $t_v=t_u+n-2$, i.e. $\delta_v=\delta_u+\tfrac{n-2}{n}\approx\delta_u+1$. One leaf therefore raises the deviation cap to about $n$.

### 3.2 Normalized Rsym: a smoothness term against a centrality direction (our observation)

The paper gives no analogous pair of numbers for the normalized method. Decomposition ($*$) gives one.

> **Proposition.** Consider the generalized eigenproblem $\mathcal R_0x=\mu\,\mathcal Tx$, and let $\mathrm{AM}(t)$ and $\mathrm{HM}(t)$ be the arithmetic and harmonic means of $t_1,\dots,t_n$. Its eigenvalues are
> $$0\ (\text{at }x=\mathbf 1),\qquad 1\ (\text{multiplicity }n-2),\qquad \frac{\mathrm{AM}(t)}{\mathrm{HM}(t)}\ \Big(\text{at } x^*_i=\frac1{t_i}-\frac1{\bar t}\Big).$$

*Proof.* From $t_i=nd_i+\operatorname{tr}L^\dagger$ and $\bar t=2\operatorname{tr}L^\dagger$ we get $d=\frac1n\big(t-\tfrac{\bar t}{2}\mathbf 1\big)$.

1. $\mathcal R_0\mathbf 1=t-nd-(\mathbf 1^\top d)\mathbf 1=t-t+\tfrac{\bar t}{2}\mathbf 1-\tfrac{\bar t}{2}\mathbf 1=0$.
2. If $\mathbf 1^\top x=0$ and $t^\top x=0$, then $d^\top x=0$ too, so $\mathcal R_0x=\mathcal Tx$. These $x$ form a space of dimension $n-2$.
3. For $x^*$: $\mathcal Tx^*=\mathbf 1-t/\bar t$, $\ \mathbf 1^\top x^*=\frac{n}{\bar t}(\kappa-1)$ and $d^\top x^*=-\tfrac12(\kappa-1)$, where $\kappa=\bar t\cdot\frac1n\sum_i\frac1{t_i}=\mathrm{AM}/\mathrm{HM}$. Substituting,
$$\mathcal R_0x^*=\Big(\mathbf 1-\tfrac{t}{\bar t}\Big)-(\kappa-1)\Big(\tfrac{t}{\bar t}-\tfrac12\mathbf 1\Big)+\tfrac12(\kappa-1)\mathbf 1=\kappa\Big(\mathbf 1-\tfrac{t}{\bar t}\Big)=\kappa\,\mathcal Tx^*. \qquad\blacksquare$$

(If all $t_i$ are equal, the graph is *resistance-transmission regular* in the paper's sense, $x^*=0$, $\kappa=1$, and the eigenvalue 1 simply has multiplicity $n-1$. Our test file checks the whole spectrum numerically.)

**What it means.** Rsym maximises $\dfrac{x^\top\mathcal R_0x+2x^\top L^\dagger x}{x^\top\mathcal Tx}$. Two kinds of vector compete:

- **The centrality direction $x^*$.** The first part already gives $\mathrm{AM}/\mathrm{HM}\ge1$ (equality only when all $t_i$ are equal), and the second part only adds. In particular the top eigenvalue of Rsym is always at least $\mathrm{AM}(t)/\mathrm{HM}(t)$. The sign of $x^*_i$ is the sign of $\bar t-t_i$, so **its sign split is "central vertices against remote vertices".**
- **A community vector** in the $(n-2)$-dimensional space. The first part gives exactly 1, and the second part gives roughly $2/(\lambda_2\bar t)$ for a smooth vector.

So we compare the *excess* $\mathrm{AM}/\mathrm{HM}-1$ (how unequal the transmissions are) with the *normalized smoothness* $2/(\lambda_2\bar t)$, through the **normalized ratio**

$$\nu \;=\; \frac{\mathrm{AM}(t)/\mathrm{HM}(t)-1}{2/(\lambda_2\,\bar t)} .$$

If $\nu>1$ we expect the Rsym vector to be (close to) $x^*$, and to split central from remote vertices; if $\nu<1$ we expect it to follow the communities. Again this is a prediction from comparing two candidate vectors, not a theorem, and we test it directly by measuring the correlation between the Rsym vector and $1/t$.

**Consequence.** Rsym is helped when "central vs remote" *is* the community split (for example one dense and one sparse community), and hurt when centrality varies *inside* each community (hubs and leaves).
"""

TEXT["process"] = r"""
## 4. How the study was done

We worked in three stages, and checked the code before trusting any number.

1. **Checks** (`test_reslap.py`, 24 checks). Hand calculations on small graphs ($P_3$, a tree, $K_6$, bowtie, cliques with a tail), the paper's identities (Theorem 2.4, Theorems 2.14/2.16, the cut identities behind Theorems 3.4 and 3.7, connected sign partitions [2]), the Proposition of Section 3.2, and invariance under rescaling the edge weights and adding self-loops.
2. **Broad screening** (`stress_test/`). 36 graph families, 1,756 random graphs, chosen to vary one structural feature at a time: degree regularity, heavy-tailed degrees, scale-free hubs, geometry, size and density imbalance, tails and bottlenecks, weights, and real $k$-NN data. The purpose was to find *which* kinds of graph make the methods disagree.
3. **Focused experiments** (`run_experiments.py`, E1–E5). For the interesting families found in stage 2 we ran controlled sweeps, 30–40 random graphs per setting, and drew small examples so that the partitions can be seen.

Every random graph is drawn from a fixed integer seed, so every table and figure is reproducible exactly. Effective resistance needs a connected graph, so a disconnected sample is drawn again; this conditions on connectivity but does not change the communities.

**An audit of the code.** Before the final runs, the code of both stages was checked line by line for bugs that could create a false result. Ten were found and fixed (listed in the appendix); an independent second review of the stress-test code found the last two. The most important: the sign split was misreading entries that are exactly zero in theory but $\pm10^{-15}$ in floating point, which could chop a vertex set into many pieces; self-loops changed `Lsym` but nothing else; the stress test drew different random graphs on every run; two graph generators silently added extra edges between the communities; and the edge-deletion experiment kept about four times too many edges between the communities. All numbers below come from the corrected code.
"""

TEXT["references"] = r"""
<small>*Use of AI tools.* An AI coding assistant (Claude Code, Anthropic) was used to assist with the implementation, the running of the experiments and the preparation of this report.</small>

## References

[1] P. Deshpande and G. Lather, *Spectral properties of the resistance Laplacian with applications to data clustering and anomaly detection*, arXiv:2609.04768, 2026.

[2] V. Gupta, G. Lather and R. Balaji, *Spectral partition of connected graphs by resistance Laplacian matrices*, Archiv der Mathematik 126 (2026), 483–491.

[3] J. Shi and J. Malik, *Normalized cuts and image segmentation*, IEEE Transactions on Pattern Analysis and Machine Intelligence 22 (2000), 888–905.
"""

TEXT["toy_head"] = r"""
## 5. Two small examples

Before the large experiments, two graphs small enough to check by hand. In every node-link diagram in this report the **shape** of a vertex is its true community (circle or square) and the **fill** is the side chosen by the method (white or dark). A perfect split has all circles one colour and all squares the other.
"""

TEXT["toy_text"] = r"""
- **Bowtie.** All four methods split the graph into its two triangles.
- **Cliques with a tail.** The tip of the tail, vertex 9, is a leaf, so by Section 3.1 it is the most remote vertex; its deviation is far above every other. **R** cuts off the tail end (vertices 8 and 9) instead of separating the cliques. The other three methods separate the cliques.

These two behaviours, "same answer" and "R cuts off something remote", are what the large experiments show again and again.
"""

TEXT["e1_head"] = r"""
## 7. Focused experiment E1 — community separation and degree regularity

**E1.** Two communities of 100 vertices, $p_{in}=0.3$, and $p_{out}$ raised from 0.0005 (about 5 edges between the communities) to 0.3 (no community structure). 40 graphs per setting.

**E1b.** Is it really the *unequal degrees* that hurt the resistance methods? We compare two kinds of community with the same average degree 10: random **10-regular** graphs (every vertex has degree exactly 10) and Erdős–Rényi blocks with $p_{in}=10/99$ (degrees vary), joined by $k$ random edges. 30 graphs per setting.
"""

TEXT["e1_text"] = r"""
**E1.** L and Lsym are perfect up to $p_{out}=0.1$. Rsym is perfect up to $0.05$ and scores 0.65 at $0.1$. **R** is perfect only up to $p_{out}=0.002$ (about 20 edges between the communities), scores 0.52 at $0.005$ and about 0 from $0.01$ on, where it cuts off a single vertex. The caps (right) cross between $0.002$ and $0.005$: more edges between the communities raise $\lambda_2$, so the smoothness cap $2/\lambda_2$ falls from 21 to 2, while the deviation cap stays near 4.

**E1b.** With regular communities R is perfect up to 100 cross edges and still scores 0.97 at 150; with ordinary random communities of the same average degree it already fails at 15 (ARI 0.00, smaller side 1). The reason is the deviation cap: about 1 to 5 for the regular blocks (all vertices are almost equally remote) against 35 to 50 for the random blocks (the lowest-degree vertices are remote). Rsym tells the same story more mildly: perfect on regular blocks up to 220 edges, but on random blocks it drops to 0.43 at 100 edges and 0.04 at 150. At that point its vector is the centrality direction of Section 3.2 (correlation with $1/t$ is 0.99, $\nu\approx1.1$). Lsym scores at least 0.89 everywhere.

So **degree regularity protects both resistance methods**, exactly as both explanations predict: if every vertex is equally remote, the deviation term and the centrality direction both vanish, and only the Laplacian part $2L^\dagger$ is left.
"""

TEXT["e2_head"] = r"""
## 8. Focused experiment E2 — density

$p_{out}/p_{in}=0.01$ is fixed and both are scaled so the average degree goes from 6 to 96. 40 graphs per setting.
"""

TEXT["e2_text"] = r"""
L, Lsym and Rsym are perfect at every density. **R** scores 0.00 at average degree 6, 0.42 at 16, 0.97 at 32 and 1.00 from 48 on.

In a sparse random graph some vertices have degree 1 or 2 and are therefore very remote (Section 3.1: a leaf adds about 1 to $\delta$, i.e. about $n=200$ to the deviation cap). The deviation cap falls from 206 at degree 6 to 0.19 at degree 96, while the smoothness cap only falls from 25 to 1.1. They cross between degree 32 and 48, where R becomes reliable. The right-hand panel shows the cause directly: $\delta_v$ falls steadily with the degree of $v$.
"""

TEXT["e3_head"] = r"""
## 9. Focused experiment E3 — a few unusual edges

Base graph: two $G(100,0.3)$ communities joined by exactly 5 edges; all four methods are perfect on it. Then **(a)** attach a path ("tail") of 1 to 64 new vertices to one random vertex, or **(b)** add 5 to 100 extra edges between the communities. 30 graphs per setting.
"""

TEXT["e3_text"] = r"""
**(a) A tail.**

- **R** fails with a tail of a *single* vertex (ARI 0.00) and cuts off the end of the tail. One leaf raises the deviation cap from 4.6 to 197, as Section 3.1 predicts, while the smoothness cap stays at 21.
- **L and Rsym** are perfect up to a tail of 6 vertices; at 8 both cut off the tail. **Lsym** survives up to 16 and fails at 32.

The failure of L, Rsym and Lsym is *not* a resistance effect; the tail really is the cheapest thing to cut. A vector that changes slowly along a path costs very little in $x^\top Lx/x^\top x$. On one of these graphs the community vector costs 0.096, while $\lambda_2$ drops from 0.093 (no tail) to 0.034 (tail of 8) and 0.0026 (tail of 32), so from length 8 on the Fiedler vector lives on the tail. Lsym measures cost relative to degree, $x^\top Lx/x^\top D_Gx$; the tail vertices have degree 2, so this cost stays above the community vector's until the tail has 32 vertices, which is exactly where Lsym fails.

**(b) Extra edges between the communities.** L, Lsym and Rsym are perfect throughout. **R** is perfect up to 15 extra edges, then 0.97 at 20, 0.60 at 40 and 0.07 at 100. Each extra edge raises $\lambda_2$ and lowers the smoothness cap (21 → 1.0), while the deviation cap stays near 4.4; they cross at about 20–30 extra edges. Each community has about 1,500 internal edges, so 40 edges between them is still a very clear community structure for the Laplacian methods.
"""

TEXT["e4_head"] = r"""
## 10. Focused experiment E4 — scale-free communities: where the bridges go

The screening showed that both resistance methods struggle when each community contains **hubs and leaves** (scale-free and heavy-tailed degree models). To isolate this, each community is a Barabási–Albert graph on 100 vertices ($m=3$: every new vertex attaches to 3 existing ones, preferring high-degree vertices), and the two communities are joined by $k$ bridges placed in one of three ways: **between hubs** (both ends among the highest-degree vertices), **at random**, or **between low-degree vertices**. Same number of bridges in every case; only their position changes. 30 graphs per setting.

In the diagrams below the size of a vertex shows its degree.
"""

TEXT["e4_text"] = r"""
**What happens.**

- **Lsym** (and L) score at least 0.99 for every placement and every $k$.
- **Rsym** is perfect up to 20 bridges in all three cases. With 35 bridges it **collapses to 0.00 when the bridges join hubs** (0.10 at random), but stays at 0.99 when they join low-degree vertices.
- **R** fails earlier everywhere, again least with bridges between low-degree vertices (0.90 at 20 bridges, against 0.17 between hubs).

**What Rsym does when it fails.** Diagram (a): the Rsym split does not follow the communities at all. It puts the high-degree vertices of *both* communities on one side and the low-degree vertices of both on the other, and the right-hand panel shows that its entries are an increasing function of degree. Its correlation with $1/t$ is 1.00 and $\nu>1$. This is exactly the centrality direction $x^*$ of Section 3.2.

**Why the position of the bridges matters (our explanation).** The table shows that the inequality of transmissions, $\mathrm{AM}/\mathrm{HM}-1$, is about the same for the three placements (0.051, 0.045, 0.044 at 50 bridges). What differs is $\lambda_2$: 0.57 for bridges between hubs against 0.27 between low-degree vertices. A bridge between two low-degree vertices is a *weak* link between the communities, because its endpoints are themselves poorly connected to the rest of their own community; a bridge between two hubs is a strong one. A smaller $\lambda_2$ means a larger smoothness term $2/(\lambda_2\bar t)$, so the community vector keeps winning ($\nu$ stays below 0.65) and Rsym follows the communities. The same smaller $\lambda_2$ also delays the failure of R.
"""

TEXT["e5_head"] = r"""
## 11. Focused experiment E5 — the cases where Rsym beats Lsym

The screening found one kind of graph where the normalized resistance method did *better* than the normalized Laplacian: communities that differ in **size** or in **density**. We study three regimes, 30 graphs per setting:

- **Unequal sizes.** 200 vertices split into a large and a small community (the small one has 10 to 100 vertices), $p_{in}=0.3$, $p_{out}=0.05$.
- **Core–periphery.** A dense core of 60 vertices ($p=0.5$) and a sparse periphery of 140 ($p=0.05$), with $p_{out}$ from 0.01 to 0.10.
- **Unequal density.** Two communities of 100: one with $p_{in}=0.4$, the other with $p_{in}$ from 0.04 to 0.40, $p_{out}=0.04$.

Here we report both rounding rules, and one more method that uses **no spectral information at all**: split the vertices into two groups by their **degree** (1-D 2-means on the degree vector). If that already recovers the communities, then the "communities" are really a degree split.
"""

TEXT["e5_text"] = r"""
**What happens (sign split, as in the paper).**

- *Unequal sizes.* With a small community of 10 vertices Rsym scores 0.67 and Lsym only 0.09; with 20 vertices 0.94 against 0.26. From 45 vertices on, both are above 0.9.
- *Core–periphery.* Lsym is perfect when the core and periphery are well separated ($p_{out}=0.01$: 0.99) and falls to 0.09 at $p_{out}=0.10$. Rsym stays between 0.33 and 0.41 throughout.
- *Unequal density.* At the most unequal setting ($p_{in}=0.04$ against 0.4) Rsym scores 0.83 and Lsym 0.69; from $p_{in}=0.08$ on, both are above 0.9.

**Three observations change how these numbers should be read.**

1. **Degree alone already solves every one of these cases.** In every setting where Rsym beats Lsym, the degree-only split scores at least 0.99 (it drops only as the two communities approach the *same* expected degree, where Lsym and Rsym both score at least 0.97 anyway). In the small-community case each vertex of the small block has about $0.3\times9\approx2.7$ neighbours inside it and $0.05\times190\approx9.5$ outside, so its low degree, not a sparse cut, is what sets it apart. At $p_{out}=0.10$ in the core–periphery graphs, a periphery vertex is *more* likely to be joined to the core than to another periphery vertex: the periphery is not a community in the usual sense at all.
2. **Rsym succeeds here *because* of the mechanism that breaks it on scale-free graphs.** Its vector is the centrality direction $x^*$ (correlation with $1/t$ is 1.00 in every unequal setting; diagrams (a) and (b) show the entries increasing with degree). When "central vs remote" coincides with the planted split, that is the right answer; when it does not (Section 10), it is the wrong one.
3. **Part of the gap is the sign rule, not the vector.** With 1-D 2-means, Lsym scores 0.85 instead of 0.09 on the smallest community, and Rsym scores 0.97–0.99 instead of 0.33–0.41 on core–periphery. Diagram (b) shows why: the Rsym entries of core and periphery are cleanly separated by a gap, but the vector must satisfy $\sum_i t_i x_i=0$ (Theorem 3.7), which puts its zero *inside* the large periphery. For Lsym the constraint $\sum_i d_ix_i=0$ similarly forces the zero into the large community when the sizes are very unequal.

**Conclusion of E5.** Rsym beats Lsym exactly on graphs whose two groups differ in how central their vertices are, which is also exactly the situation where a simple degree threshold works. We do not count this as evidence that resistance clustering finds communities the Laplacian misses; it finds the **centrality split**.
"""

TEXT["real_head"] = r"""
## 13. Real data

- **Zachary's karate club**: 34 members, 78 friendships, two known factions.
- **Iris, Wine and Digits**, the datasets of Section 3.3 of the paper, with the same pairs of classes (Wine classes 1 and 2 with 0-based labels, $n=119$, matching the paper's figure). As in the paper we build a weighted $k$-nearest-neighbour graph on standardised features with weights $w_{ij}=\exp(-\lVert x_i-x_j\rVert^2/2\sigma^2)$; we take $k=30$ and $\sigma$ = the median neighbour distance.
"""

TEXT["real_text"] = r"""
**What happens.**

- **Iris.** The two classes are almost separate (smoothness cap 79 against deviation cap 11). All four methods are perfect.
- **Wine.** The Laplacian methods and Rsym agree (0.78–0.81). R cuts off a single observation (deviation cap 17 against smoothness cap 1.0).
- **Karate club.** L and Lsym score 0.77, Rsym 0.57, and R cuts off one member.
- **Digits 3 vs 8.** Only Lsym finds the two digits (0.80). R and L cut off one or two observations. Rsym cuts off 12 observations, and diagram (b) shows that its vector *is* the centrality direction: plotted against $1/t_i-1/\bar t$ it lies on a straight line (correlation 1.00, $\nu\approx1.1$).

**A caveat about the graph.** With one global $\sigma$, a few Digits images are only weakly attached in the weighted graph: the smallest weighted degree is 0.08, against a median of 24. R cuts off exactly the least-attached image, L the first and third least-attached, and Rsym 12 of the 13 least-attached. That says as much about the graph construction as about the methods; Lsym is protected because it measures cuts relative to degree. We used one $(k,\sigma)$ only, as in the paper; the stress test varied $k$ (from 5 to 50) with the same conclusions, but not $\sigma$.

**Compared with the paper.** Section 3.3 reports that the resistance method agrees with the classical one on Iris and Wine and is driven by a few observations on Digits. Our Rsym shows exactly this pattern, and Section 3.2 says which observations drive it: the ones whose transmission is far from the average.
"""

TEXT["summary"] = r"""
## 1. Question and short answer

**Question (from the project brief).** On what kinds of graphs does spectral clustering with the *resistance Laplacian* give useful partitions, and how does it compare with ordinary Laplacian clustering?

**Short answer.**

1. **Unnormalized resistance clustering (R)** recovers two communities only when the communities are joined by few edges *and* no vertex is much more remote than the rest. One leaf, a sparse graph, or a few dozen edges between the communities is enough to make it cut off a single remote vertex instead. A ratio of two numbers from the paper's Theorem 2.16, the **cap ratio** $\rho$, predicts this on 4,756 graphs: R scored above 0.95 on every graph with $\rho\le0.5$ and failed (ARI below 0.1) on 87% to 93% of the graphs with $\rho>3$.
2. **Normalized resistance clustering (Rsym)** is much more robust and usually agrees with the Laplacian methods. We prove (Section 3.2) that it contains a built-in competitor to the community vector: the **centrality direction** $1/t_i-1/\bar t$, which splits central vertices from remote ones. When a second ratio, $\nu$, is above about 1, the Rsym vector *is* this direction (correlation above 0.9 on 99% of such graphs). This makes Rsym fail on graphs whose communities contain hubs and leaves (scale-free graphs, heavy-tailed degrees, the Digits data).
3. **The same mechanism is why Rsym sometimes beats the normalized Laplacian.** On communities of very different size or density, "central vs remote" *is* the community split, and Rsym wins. But on 294 of the 299 graphs where Rsym beat Lsym by more than 0.2, splitting the vertices by **degree alone** already scored at least 0.95. Part of the gap also comes from splitting by sign rather than by the vector's natural gap.
4. **Overall**, the normalized Laplacian was the most reliable method. The unnormalized resistance method beat it by more than 0.2 on only 2 of 4,756 graphs. The resistance methods are best understood as detectors of *remoteness* (R) and *centrality* (Rsym): useful exactly when the structure you want is of that kind.
"""

TEXT["screen_head"] = r"""
## 6. Stage 1 — broad screening of 36 graph families

Each family varies one structural feature (sizes from 81 to 569 vertices, 2 to 105 graphs per family, 1,756 graphs in total). The table shows the mean ARI of each method with the sign split, plus the degree-only split as a reference. The families are grouped by a fixed rule applied to the numbers (not by eye): *hard for every method* if both Laplacian methods are below 0.65; otherwise *Rsym beats Lsym* if it is ahead by more than 0.05; otherwise *R works* if R is at least 0.75; otherwise *only R fails* if Rsym is within 0.1 of Lsym; otherwise *R and Rsym fail*.
"""

TEXT["screen_text"] = r"""
**What the screening shows, and which families we kept.**

- **R works** only on families where every vertex is about equally remote: regular graphs, hypercubes, caveman graphs, a barbell, a single heavy bridge.
- **Only R fails** on many ordinary families, including dense SBMs and bipartite blocks where the communities are obvious. *Kept for E1–E3:* the question is *when* R breaks, and the cap ratio answers it.
- **R and Rsym fail while the Laplacian methods work** whenever degrees vary a lot *inside* each community: scale-free (Barabási–Albert, Holme–Kim), degree-corrected SBMs with heavy tails, heavy-hub weights, Digits. *Kept for E4*, where we vary only the position of the bridges.
- **Rsym beats Lsym** only on the size-imbalanced SBMs; it is level on the density-imbalanced ones and behind on core–periphery. In all of these the degree-only column is high (0.75–1.00), while it is at most 0.10 everywhere else. *Kept for E5.*
- **Hard for every method:** two random trees, two long grids, long tails ("lollipops") and the BreastCancer data. These have no clear two-community structure for any spectral method (the best cut is somewhere else), so they say nothing about resistance vs Laplacian, and we did not pursue them.

*Note on one family.* The "edge deletion" family had a bug that kept about four times too many edges between the communities at high deletion rates; under the bug Rsym appeared to collapse (0.02) at 80% deletion. After the fix it is perfect (1.00). See the appendix.
"""

TEXT["mech_head"] = r"""
## 12. One picture for everything: the two ratios on all 4,756 graphs

Every graph from the screening and from E1–E5 is one point.
"""

TEXT["mech_text"] = r"""
**Left and middle: R.** Below $\rho=0.5$, R scored above 0.95 on all 457 graphs and its top eigenvector is spread over the whole graph (the largest share on one vertex is about 1%). Between 1 and 3 the outcome is mixed. Above 3, R failed on 87% (for $3<\rho\le10$) and 93% (for $\rho>10$) of the graphs, and in the typical such graph more than 98% of $w$ sits on a *single* vertex. Changing the separation, the density, the degree distribution or a few edges matters for R only through these two numbers.

**Right: Rsym.** For $\nu\le0.3$ (2,500 graphs) the Rsym vector is unrelated to $1/t$ (median correlation 0.05) and Rsym scores the same as Lsym (0.95 against 0.95). For $\nu>1$ the correlation is above 0.9 on 99% of the graphs: the vector is the centrality direction of Section 3.2. The switch happens between about $\nu=0.5$ and $\nu=1$, which is where a comparison of two rough estimates can be expected to be accurate. Whether that is good or bad for clustering depends on whether centrality matches the communities (Sections 10 and 11).

Neither ratio is a theorem about the partition. Both come from comparing the best possible values of two competing terms, and both predict what the eigenvector does with high reliability on every family we tried.
"""

TEXT["conclusion"] = r"""
## 14. Conclusions

**When is resistance-based clustering useful?**

1. **Unnormalized R** finds communities only on graphs where no vertex is much more remote than the others (regular, dense, or very sharply separated graphs). Otherwise its top eigenvector concentrates on the most remote vertex, as Theorem 2.16 implies, and the cap ratio $\rho=n\delta_{\max}/(2/\lambda_2)$ predicts when. As a clustering method it is fragile: a single leaf breaks it. As a detector of *the* most remote vertex it does exactly what the theory says.
2. **Normalized Rsym** usually agrees with the Laplacian methods. Its one systematic difference is the centrality direction $1/t_i-1/\bar t$, an exact eigenvector of the remoteness part of the problem (Section 3.2). Rsym switches to it when $\nu$ is above about 1.
3. **Rsym hurts** when centrality varies *inside* the communities (hubs and leaves): it then puts the hubs of both communities together. Where the bridges between the communities sit matters, through $\lambda_2$: bridges between low-degree vertices are weak and leave Rsym working.
4. **Rsym helps** when centrality differs *between* the communities (unequal size or density, core–periphery). This is the only situation where it beat the normalized Laplacian, and in almost all of it a degree threshold did just as well.
5. **Compared with ordinary Laplacian clustering**, the normalized Laplacian was the most reliable method overall. We found no family where a resistance method found communities that both the Laplacian methods and a degree split missed.

**Hypotheses we did not prove.**

- The thresholds $\rho\approx1$–3 and $\nu\approx0.5$–1 are empirical. Both ratios compare upper bounds or rough estimates of two competing terms; a sharper analysis would treat the coupling between them.
- In E4 we explain the effect of bridge position by $\lambda_2$ alone. The table supports this (the transmission inequality barely changes), but we did not separate the two effects in a controlled experiment.

**Limitations.**

- Two clusters only, as in the paper's theory. Graphs of 34 to 569 vertices.
- Results depend on the rounding rule; we report the sign split (the paper's rule) and 1-D 2-means, not other rules.
- The real-data graphs use one Gaussian width $\sigma$; the near-isolated Digits images are partly a product of that choice.

**How to reproduce.**

```
python test_reslap.py                     # 24 checks
python stress_test/stress_clustering.py   # stage 1, ~5 min
python stress_test/test_invariants.py     # identity checks
python run_experiments.py                 # E1-E5, ~7 min
python build_report.py                    # figures, Report.ipynb
python report/build.py                    # Report.pdf (LaTeX)
```
"""

TEXT["appendix"] = r"""
## Appendix — bugs found and fixed before the final runs

All numbers in this report come from the corrected code. Every fix is checked by a test or by re-running the affected experiment.

| # | Where | Problem | Effect if left in | Fix |
|---|---|---|---|---|
| 1 | `reslap.py` | Self-loops entered the degree used by Lsym but cancel in $L$ | Lsym changed, other methods did not | Remove the diagonal first |
| 2 | `reslap.py` | No check for symmetric, non-negative, finite input | An asymmetric $A$ was silently read as its lower triangle | Validate input, raise an error |
| 3 | `reslap.py` | Connectivity tested by $\lambda_2>10^{-9}$, which depends on the scale of the weights | Valid weighted graphs (e.g. small Gaussian weights) rejected | Test connectivity on the graph itself, plus a relative check |
| 4 | `reslap.py` | Sign split read floating-point noise ($\pm10^{-15}$) on entries that are exactly 0 in theory | Sides "shattered" into many pieces (e.g. Davis Southern Women graph) | Treat entries below $10^{-10}$ times the largest entry as 0 |
| 5 | stress test | Seeds from Python's `hash()`, which changes every run | Different random graphs on every run | Seeds from SHA-256 of the setting |
| 6 | stress test | Two generators could add extra edges between the communities when repairing connectivity | Fewer-than-claimed separated communities | Repair each community separately |
| 7 | stress test | Summary files read by the report were not produced by any script | Report could not be regenerated | Generate them in the analysis script |
| 8 | `graphs.py` | Wine class pair did not match the paper's figure; $k$-NN via a library that hangs on Windows | Mismatch with the paper | Add the paper's pair (1, 2); pure NumPy/SciPy $k$-NN |
| 9 | stress test, edge deletion | The protected spanning tree favoured edges between the communities | At "80% deletion" about 4× too many such edges kept; Rsym appeared to fail (0.02) | Random spanning tree; Rsym now 1.00 |
| 10 | `test_invariants.py` | A numerically wrong case (bridge weight $10^{-10}$) was labelled "OK" | Overstated numerical robustness | Labelled "INACCURATE" when the Theorem 2.4 residual exceeds $10^{-6}$ |

Two problems of *interpretation* were also found and are handled in the text: the cases where Rsym beats Lsym are degree splits (Section 11), and part of the gap is due to the sign rule. The stress test's own working notes (`stress_test/STRESS_TEST_REPORT.md`) contain hand-written numbers that no longer match the data; this report uses only numbers computed from the CSV files.
"""
