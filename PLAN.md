> **Original plan, kept for the record.** The work grew beyond it (a 1,756-graph screening stage, new experiments E1b, E4 and E5, and the Rsym analysis of Section 3.2). For the final structure see `README.md`; for results see `Report.pdf`. Experiment numbers here do not match the report.

# Project 2 plan — Resistance-based graph clustering: a small empirical study

Reference: Deshpande & Lather, *Spectral properties of the resistance Laplacian…* (arXiv:2609.04768v1).
Brief: `../project (1).pdf`, Project 2.

**Ground rule.** Use only what is in the paper or is standard course material. Every explanation in the report should be traceable to a numbered result in the paper.

## 1. Question

On what kinds of graphs does resistance-based spectral clustering give useful partitions, and how does it compare with ordinary Laplacian clustering?

## 2. The idea the whole study rests on

The paper's Theorem 2.16 says the top eigenvector $w$ of the resistance Laplacian $\mathcal{R}$ maximises, over unit vectors $w\perp\mathbf{1}$,

$$\underbrace{2\,w^\top L^\dagger w}_{\text{smoothness term}} \;+\; \underbrace{n\sum_v \delta_v\,w(v)^2}_{\text{deviation term}} .$$

- The smoothness term alone is largest at the Fiedler vector, where it equals $2/\lambda_2$.
- The deviation term alone is at most $n\,\delta_{\max}$, reached by putting all the weight on the most remote vertex.

So two numbers, both computable for any graph, say which way $w$ will lean:

| | meaning |
|---|---|
| smoothness cap $=2/\lambda_2$ | the most the community structure can contribute |
| deviation cap $=n\,\delta_{\max}$ | the most a single remote vertex can contribute |

If the smoothness cap is much larger, $w$ should look like the Fiedler vector. If the deviation cap is much larger, $w$ should concentrate on a few remote vertices. This is the paper's "size of $M_L$ relative to $D_L$" (§3.3) written as two numbers. We test whether it explains what we see.

## 3. Methods compared

| | Unnormalized | Normalized |
|---|---|---|
| **Laplacian** | `L`: Fiedler vector of $L$ | `Lsym`: 2nd-smallest solution of $Lx=\lambda D_G x$ (normalized cut) |
| **Resistance** | `R`: top eigenvector of $\mathcal{R}$ (RRC, Thm 3.4) | `Rsym`: top solution of $\mathcal{R}x=\mu\mathcal{T}x$ (NRC, Thm 3.7) |

- **Rounding:** split by sign, as in the paper.
- **Scores:** ARI (main) and NMI against the planted labels; size of the smaller side.
- **Recorded for every graph:** $\lambda_2$, $\delta_{\max}$, the two caps, the two terms of Theorem 2.16 at the computed $w$, the overlap $|\langle w,u_2\rangle|$ with the Fiedler vector, and the largest $w(v)^2$.

## 4. Experiments

Two communities of 100 vertices each, 50 random graphs per setting. Effective resistance needs a connected graph, so a disconnected sample is redrawn.

- **E0 — checks on small graphs.** Hand examples ($P_3$, bowtie, two $K_4$ plus a tail) and the paper's identities: Theorem 2.4, Theorem 2.16, the cut identities in the proofs of Theorems 3.4 and 3.7, connected sign partitions. These are the tests.
- **E1 — community separation.** $p_{in}=0.3$ fixed; $p_{out}$ from 0.0005 to 0.3.
- **E2 — density.** $p_{out}/p_{in}=0.01$ fixed; average degree from 6 to 96.
- **E3 — a small number of unusual edges.** Base graph: two $G(100,0.3)$ blocks joined by 5 edges, where all four methods are perfect. Then (a) attach a tail of length 0–8; (b) add 0–100 extra cross edges.
- **E4 — one summary figure.** Every graph from E1–E3: ARI of `R` against deviation cap ÷ smoothness cap.
- **E5 — real data.** Zachary's karate club, and the paper's three datasets (Iris, Wine, Digits 3 vs 8) with the paper's weighted $k$-NN graph. Computed inside the report notebook.

## 5. Files

```
reslap.py           core computations (resistance Laplacian, four methods, diagnostics)
graphs.py           graph generators
test_reslap.py      E0
run_experiments.py  E1–E3  →  results/*.csv
report_text.py      the written parts of the report
build_report.py     →  Report.ipynb (figures, E5, text); figures also saved to figures/
make_pdf.py         →  Report.html, Report.pdf
```

## 6. Limits

- Two clusters only; the paper's theory is for bipartitions.
- Synthetic graphs are unweighted, matching the paper's theorems. Only E5 uses weights.
- The two caps are bounds on the two terms, so they indicate which term can dominate; they are not a theorem about the partition.
