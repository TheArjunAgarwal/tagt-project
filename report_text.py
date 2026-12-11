"""The written parts of the report. build_report.py places them between the code cells."""
TEXT = {}

TEXT["title"] = r"""
# Resistance-based graph clustering: a small empirical study
### Topics in Applied Graph Theory — Project 2

**Team:** Rushikesh Vishwasrao (MDS202527) and *[teammate's name and roll no.]*

> **Note:** We used Claude Code to help write the code, run the experiments and draft this report.

---
"""

TEXT["question"] = r"""
## 1. Question and short answer

**Question.** On what kinds of graphs does spectral clustering with the *resistance Laplacian* give useful partitions, and how does it compare with ordinary Laplacian clustering?

We follow Deshpande and Lather [1]. All theorem, definition and section numbers below refer to that paper.

**Short answer.**

- The resistance Laplacian $\mathcal R$ recovers two planted communities only when they are joined by very few edges *and* no vertex is much more remote than the others. In our graphs of 200 vertices it started to fail at 30 to 60 between-community edges, and a single leaf was enough to break it.
- The paper's Theorem 2.16 explains this. The top eigenvector balances a community term against a term that rewards remote vertices, and on most of our graphs the second term is the larger one.
- The normalized version (Theorem 3.7) is far more robust and usually matches the Laplacian methods, but it still fails a little earlier than they do.
- On none of our 1,950 random graphs did a resistance method do better than the normalized Laplacian.
"""

TEXT["method"] = r"""
## 2. The method in brief

Throughout, $G$ is a connected graph on $n$ vertices, $L = D_G - A$ is its Laplacian with eigenvalues $0=\lambda_1<\lambda_2\le\dots\le\lambda_n$, and $L^\dagger$ is the Moore–Penrose inverse of $L$.

**Effective resistance.** Treat every edge as a unit resistor. The effective resistance between vertices $i$ and $j$ is

$$r_{ij} = (L^\dagger)_{ii} + (L^\dagger)_{jj} - 2(L^\dagger)_{ij}.$$

It is small when $i$ and $j$ are joined by many short paths and large when they are joined only through a bottleneck.

**Resistance Laplacian (equation (1)).** With $R=[r_{ij}]$,

$$\mathcal{R} = \operatorname{diag}(R\mathbf 1) - R, \qquad x^\top \mathcal{R}\,x = \sum_{i<j} r_{ij}\,(x_i-x_j)^2 .$$

Like $L$, it is symmetric and positive semidefinite, and $\mathcal R\mathbf 1 = 0$.

**Clustering rule.** Take an eigenvector $w$ for the *largest* eigenvalue of $\mathcal R$ and split the vertices by the sign of $w$. For $L$ one minimises $x^\top Lx$, because a large edge weight means "close". Here a large $r_{ij}$ means "far apart", so one maximises. Gupta, Lather and Balaji [2] proved that both sides of this split are always connected.

**The cuts being relaxed.** For a bipartition $(A,B)$ let $\mathrm{ResCut}(A,B)=\sum_{i\in A,\,j\in B} r_{ij}$.

- *Resistance ratio cut* (Definition 3.3): $\mathrm{RRC}(A,B)=\mathrm{ResCut}(A,B)\left(\frac1{|A|}+\frac1{|B|}\right)$. Its relaxation is the top eigenvector of $\mathcal R$ (Theorem 3.4).
- *Normalized resistance cut* (Definition 3.6): $\mathrm{NRC}(A,B)=\mathrm{ResCut}(A,B)\left(\frac1{t(A)}+\frac1{t(B)}\right)$, where $t_i=\sum_j r_{ij}$ is the resistance transmission of $i$ and $t(C)=\sum_{i\in C}t_i$. Its relaxation is the top solution of $\mathcal R x=\mu\,\mathcal T x$ with $\mathcal T=\operatorname{diag}(t_1,\dots,t_n)$ (Theorem 3.7).

**Why $\mathcal R$ can differ from $L$.** Let $d_i=(L^\dagger)_{ii}$, let $\bar d$ be the mean of the $d_i$, and let $\delta_i=d_i-\bar d$ be the *resistance deviation* of vertex $i$. Since $t_i-\bar t=n\,\delta_i$, a vertex with $\delta_i>0$ is farther than average from the rest of the graph ("globally remote") and one with $\delta_i<0$ is closer ("globally accessible"). Theorem 2.4 states

$$\mathcal R \;=\; 2L^\dagger \;+\; 2n\bar d\,P \;+\; n\,P\Delta P,\qquad P=I-\tfrac1n\mathbf 1\mathbf 1^\top,\quad \Delta=\operatorname{diag}(\delta_1,\dots,\delta_n).$$

On vectors orthogonal to $\mathbf 1$, the first term has the same eigenvectors as $L$ with eigenvalues $2/\lambda_i$, so its top eigenvector is the Fiedler vector. The second term is a multiple of the identity there. So **only the third term can make the resistance method differ from the Fiedler vector.**

Theorem 2.16 says the same thing about the top eigenvector $w$ itself: it maximises, over unit vectors $w\perp\mathbf 1$,

$$\underbrace{2\,w^\top L^\dagger w}_{\text{smoothness term}} \;+\; \underbrace{n\sum_v \delta_v\,w(v)^2}_{\text{deviation term}} .$$

**Two caps.** Each term has a simple upper bound.

- The smoothness term is at most $2/\lambda_2$, with equality at the Fiedler vector.
- The deviation term is at most $n\,\delta_{\max}$, which is approached by putting almost all of $w$ on the most remote vertex.

We call these the *smoothness cap* and the *deviation cap* and compute both for every graph. If the smoothness cap is much larger, $w$ should be close to the Fiedler vector. If the deviation cap is much larger, $w$ should concentrate on a few remote vertices. This is the remark in Section 3.3 that the behaviour depends on the size of $M_L$ relative to $D_L$, written as two numbers: $2/\lambda_2$ is the largest eigenvalue of $2D_L$, and $n\,\delta_{\max}$ bounds the largest eigenvalue of $nM_L$.

The caps are bounds. They show which term *can* dominate; they are not a theorem about the partition.
"""

TEXT["setup"] = r"""
## 3. What we compare and how

Four methods, so that "resistance or Laplacian" is not mixed up with "normalized or not":

| | Unnormalized | Normalized |
|---|---|---|
| **Laplacian** | **L**: Fiedler vector of $L$ | **Lsym**: second-smallest solution of $Lx=\lambda D_Gx$ (normalized cut [3]) |
| **Resistance** | **R**: top eigenvector of $\mathcal R$ (Theorem 3.4) | **Rsym**: top solution of $\mathcal Rx=\mu\mathcal Tx$ (Theorem 3.7) |

- **Partition.** Every method splits the vertices by the sign of its vector, as in Section 3.3.
- **Score.** The adjusted Rand index (ARI) between the partition and the true communities: 1 means identical, about 0 means no better than a random split. We also record the size of the smaller side, which shows at once whether a method has cut off only a few vertices.
- **Graphs.** Two communities of 100 vertices each. A pair of vertices in the same community is joined with probability $p_{in}$, a pair in different communities with probability $p_{out}$. Every setting is repeated on 50 random graphs. Effective resistance needs a connected graph, so a disconnected sample is drawn again.
- **Recorded for every graph.** The two caps, and the largest entry $w(v)^2$ of the unit top eigenvector of $\mathcal R$ (the share of $w$ sitting on a single vertex).

The code is in `reslap.py` (the method), `graphs.py` (the graphs) and `run_experiments.py` (the experiments).
"""

TEXT["checks"] = r"""
## 4. Checks

### 4.1 The code against the paper

Before any experiment, the code is checked against hand calculations and against identities from the paper.
"""

TEXT["examples"] = r"""
### 4.2 Two small examples

White and black mark the two sides of each partition. The tables give, for every vertex, its degree, its resistance deviation $\delta$, and its entry in each unit vector.
"""

TEXT["examples_text"] = r"""
**Bowtie.** All three methods split the graph into its two triangles. The two bridge vertices (2 and 3) have negative deviation, and $\mathcal R$ gives them smaller entries than the Fiedler vector does (0.18 against 0.26): same partition, different vector.

**Cliques with a tail.** The tip of the tail (vertex 9) has deviation $+1.06$, far above every other vertex. The top eigenvector of $\mathcal R$ puts $0.877^2\approx 77\%$ of its weight on that one vertex and cuts off the two tail vertices instead of separating the cliques. $L$ and the normalized $\mathcal R$ both separate the cliques.

The experiments below show the same two behaviours on larger random graphs.
"""

TEXT["e1_head"] = r"""
## 5. Experiment 1 — community separation

$p_{in}=0.3$ is fixed and $p_{out}$ is raised from 0.0005 (about 5 edges between the communities) to 0.3 (no community structure left). The expected number of between-community edges is $10^4\,p_{out}$.
"""

TEXT["e1_text"] = r"""
**What happens.**

- **L and Lsym** are perfect up to $p_{out}=0.1$ and break down between 0.15 and 0.25, where the communities themselves fade.
- **Rsym** is perfect up to $p_{out}=0.05$, drops to 0.63 at 0.1 and to 0.03 at 0.15. It fails a little earlier than the Laplacian methods.
- **R** is perfect only up to $p_{out}=0.002$ (about 20 between-community edges). It scores 0.57 at 0.005 (about 50 edges) and is near 0 from 0.01 onwards. When it fails, its smaller side is a single vertex.

**Why.** The right-hand panel shows the two caps. More between-community edges means a larger $\lambda_2$, so the smoothness cap $2/\lambda_2$ falls steadily. The deviation cap stays near 4. The two lines cross between $p_{out}=0.002$ and $0.005$, which is exactly where R stops working.
"""

TEXT["e2_head"] = r"""
## 6. Experiment 2 — density

The ratio $p_{out}/p_{in}=0.01$ is fixed and both probabilities are scaled together, so that the average degree goes from 6 (sparse) to 96 (dense).
"""

TEXT["e2_text"] = r"""
**What happens.** L, Lsym and Rsym are perfect at every density. **R** scores 0.00 at average degree 6, 0.45 at 16, 0.96 at 32, and 1.00 from 48 upwards.

**Why.** The second figure shows that the remote vertices are the low-degree ones: the deviation falls steadily as the degree grows. In the sparse graph the few vertices of lowest degree have a deviation far above the rest. In the dense graph all degrees are similar and every deviation is tiny. Accordingly the deviation cap falls from 206 at degree 6 to 0.19 at degree 96, while the smoothness cap only falls from 26 to 1.1. The caps cross between degree 32 and 48, where R becomes reliable.

**A leaf is always remote.** If $v$ has a single neighbour $u$, every path from $v$ goes through $u$, so $r_{vj}=1+r_{uj}$ for every other vertex $j$ (resistors in series). Summing over $j$ gives $t_v=t_u+n-2$, that is $\delta_v=\delta_u+\frac{n-2}{n}\approx\delta_u+1$. With $n=200$ the deviation cap is then about 200, far above any smoothness cap in this experiment. (The "leaf identity" check in Section 4.1 confirms this numerically.)

**The crossover is not sharp.** At degree 24 the deviation cap is 1.7 times the smoothness cap and R still scores 0.79. The caps tell us which term can win, not the exact point where the partition changes.
"""

TEXT["e3_head"] = r"""
## 7. Experiment 3 — a small number of unusual edges

The base graph is two communities with $p_{in}=0.3$ joined by exactly 5 edges. All four methods are perfect on it. We then change one thing:

- **(a)** attach a path ("tail") of 1 to 8 new vertices to one randomly chosen vertex;
- **(b)** add 5 to 100 extra edges between the communities.
"""

TEXT["e3_text"] = r"""
**(a) One tail.**

- **R** drops from 1.00 to 0.00 with a tail of a single vertex and stays at 0 for every longer tail. It cuts off the last few vertices of the tail. One leaf raises the deviation cap from 4.5 to 197, as the leaf identity of Section 6 predicts, while the smoothness cap stays near 21.
- **L and Rsym** are perfect for tails of up to 6 vertices. At length 8 both cut off exactly the 8 tail vertices and score 0.
- **Lsym** is perfect for every tail length.

**(b) Extra edges between the communities.**

- **L, Lsym and Rsym** are perfect throughout.
- **R** is perfect up to 15 extra edges, then scores 0.94 at 30, 0.64 at 40, 0.29 at 60 and 0.07 at 100. The smoothness cap halves every time the number of between-community edges doubles, while the deviation cap stays near 4.4. They cross at about 20 extra edges.

Each community has about 1,500 internal edges. So 40 to 60 edges between them is still a very clear community structure, and the Laplacian methods have no difficulty with it.
"""

TEXT["why_head"] = r"""
## 8. One picture for all three experiments

Every graph from Experiments 1–3 is one point. The horizontal axis is the deviation cap divided by the smoothness cap. Left of the dashed line the smoothness cap is larger; right of it the deviation cap is larger.
"""

TEXT["why_text"] = r"""
**What the picture shows.**

- **Deviation cap below the smoothness cap (558 graphs).** R is perfect on every one of them, and $w$ is spread over the whole graph.
- **Caps equal.** The right-hand panel shows that $w$ starts to concentrate on a single vertex exactly here.
- **Deviation cap 1 to 3 times the smoothness cap (402 graphs).** Mixed: R is still perfect on 62% of these graphs and has failed on 26%. Most of $w$ already sits on one vertex, but the signs of its small entries can still follow the communities.
- **Deviation cap more than 3 times the smoothness cap (990 graphs).** R fails on 99% of them (ARI below 0.1).

So the two numbers read off Theorem 2.16 separate the graphs on which R works from those on which it does not, in all three experiments at once. Changing the separation, the density or a few edges matters only through these two numbers: more between-community edges lower the smoothness cap, and low-degree vertices raise the deviation cap.
"""

TEXT["real_head"] = r"""
## 9. Real data

- **Zachary's karate club**: 34 members, 78 friendships, two known factions.
- **Iris, Wine and Digits**, the three datasets of Section 3.3, with the same pairs of classes. As in the paper we build a weighted $k$-nearest-neighbour graph with Gaussian weights $w_{ij}=\exp(-\lVert x_i-x_j\rVert^2/2\sigma^2)$ on standardised features. We take $k=30$ and $\sigma$ = the median neighbour distance, the values in the authors' public code. All three graphs are connected.
"""

TEXT["real_text"] = r"""
**What happens.**

- **Iris.** The two classes are joined by only a few edges: smoothness cap 79 against deviation cap 11. All four methods are perfect.
- **Wine.** Smoothness cap 0.6 against deviation cap 16. R cuts off a single observation (ARI 0). The other three methods agree at 0.82.
- **Digits.** One observation is almost isolated in the weighted graph ($\delta_{\max}=13$, deviation cap 4,652). R cuts off 1 observation, L cuts off 2 and Rsym cuts off 12 (second table). Only Lsym finds the two digits (0.80).
- **Karate club.** R cuts off one member. Rsym scores 0.57, both Laplacian methods 0.77.

The caps point the right way on all four graphs: R works only on Iris, the one graph whose smoothness cap is the larger.

**Compared with the paper.** Section 3.3 reports that the resistance method agrees with the classical one on Iris and Wine and is driven by a few observations on Digits. Our normalized method Rsym shows exactly this pattern. The unnormalized R shows it on Iris and Digits but not on Wine, where it isolates a single observation.
"""

TEXT["conclusion"] = r"""
## 10. Conclusions

**When does resistance clustering work?**

1. **Unnormalized $\mathcal R$** recovers the communities only when the bottleneck between them is very narrow and no vertex is much more remote than the rest. On 200-vertex graphs with dense communities it started to fail at 30 to 60 between-community edges. One leaf, or a sparse graph, broke it completely. When it fails it cuts off one or a few low-degree vertices.
2. **The reason is in Theorem 2.16.** The top eigenvector trades a community term, at most $2/\lambda_2$, against a remoteness term, at most $n\,\delta_{\max}$. R was perfect on all 558 graphs where the first cap was larger and failed on 99% of the 990 graphs where the second was more than three times larger.
3. **Normalized $\mathcal R$** (Theorem 3.7) removes most of the problem. It matched the Laplacian methods in the density and extra-edge experiments and survived tails of up to 6 vertices. It still failed earlier than the Laplacian methods when the communities were weakly separated, and it did worse than the normalized Laplacian on the karate club and Digits graphs.
4. **Compared with ordinary Laplacian clustering.** On none of the 1,950 random graphs and none of the four real graphs did a resistance method do better than the normalized Laplacian. This agrees with the paper's own statement in Section 3 that it does not claim to beat the traditional methods.

So in these experiments the resistance Laplacian did not give a better partition. Where its top eigenvector differs from the Fiedler vector, it is pointing at the globally remote vertices rather than at the communities.

**Limitations.**

- Two communities only; the paper's theory is for bipartitions.
- The random graphs have 200 vertices and are unweighted, as in the paper's theorems. Only Section 9 uses weighted graphs.
- Partitions are always taken by sign. Another rounding rule could give different scores.
- The two caps are bounds. They explained every experiment here, but they are not a proof, and we have no similar pair of numbers for the normalized method.
- The real-data graphs use a single choice of $k$.

**How to reproduce.**

```
python test_reslap.py        # the checks of Section 4.1
python run_experiments.py    # Experiments 1-3  ->  results/*.csv   (about 10 minutes)
python build_report.py       # this notebook
python make_pdf.py           # PDF
```
"""

TEXT["references"] = r"""
## References

[1] P. Deshpande and G. Lather, *Spectral properties of the resistance Laplacian with applications to data clustering and anomaly detection*, arXiv:2609.04768, 2026.

[2] V. Gupta, G. Lather and R. Balaji, *Spectral partition of connected graphs by resistance Laplacian matrices*, Archiv der Mathematik 126 (2026), 483–491.

[3] J. Shi and J. Malik, *Normalized cuts and image segmentation*, IEEE Transactions on Pattern Analysis and Machine Intelligence 22 (2000), 888–905.
"""
