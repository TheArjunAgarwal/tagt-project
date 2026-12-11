"""Core computations for Project 2: resistance-based graph clustering.

Everything here follows Deshpande & Lather, "Spectral properties of the resistance
Laplacian with applications to data clustering and anomaly detection" (arXiv:2609.04768).
Section / theorem numbers in the comments refer to that paper.

A graph is given by its symmetric adjacency matrix A (a numpy array). A may be weighted.
The graph must be connected, because effective resistance is only defined then.
"""
import numpy as np
from scipy.linalg import eigh
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

METHODS = ["L", "Lsym", "R", "Rsym"]


def resistance(A):
    """All the matrices and vectors the paper builds from a connected graph (Section 2)."""
    A = np.asarray(A, dtype=float)
    n = len(A)
    deg = A.sum(axis=1)
    L = np.diag(deg) - A                         # combinatorial Laplacian L = D_G - A

    lam, U = eigh(L)                             # eigenvalues in increasing order; lam[0] = 0
    assert lam[1] > 1e-9, "graph is not connected"
    Lp = (U[:, 1:] / lam[1:]) @ U[:, 1:].T       # Moore-Penrose inverse: same eigenvectors, eigenvalues 1/lam_i

    d = np.diag(Lp).copy()                       # resistance centralities d_i = (L^+)_ii
    R = d[:, None] + d[None, :] - 2 * Lp         # effective resistances r_ij = d_i + d_j - 2 (L^+)_ij
    np.fill_diagonal(R, 0.0)
    t = R.sum(axis=1)                            # resistance transmissions t_i = sum_j r_ij
    RL = np.diag(t) - R                          # resistance Laplacian, eq. (1)
    delta = d - d.mean()                         # resistance deviations delta_i = d_i - d_bar

    return dict(n=n, deg=deg, L=L, lam=lam, U=U, Lp=Lp, d=d, R=R, t=t, RL=RL, delta=delta)


def embeddings(q):
    """The four one-dimensional spectral embeddings we compare. q = resistance(A)."""
    fiedler = q["U"][:, 1]                                   # 2nd-smallest eigenvector of L
    _, V = eigh(q["L"], np.diag(q["deg"]))                   # L x = lambda D_G x   (normalized cut)
    _, W = eigh(q["RL"])                                     # top eigenvector of the resistance Laplacian (Thm 3.4)
    _, X = eigh(q["RL"], np.diag(q["t"]))                    # R x = mu T x         (Thm 3.7)
    return {"L": fiedler, "Lsym": V[:, 1], "R": W[:, -1], "Rsym": X[:, -1]}


def sign_split(v):
    """Bipartition by the sign of the entries, as in the paper (Section 3.3)."""
    return (v >= 0).astype(int)


def diagnostics(q, w):
    """Quantities from Theorem 2.16 that explain where the top eigenvector w of R puts its weight."""
    n, lam2, delta = q["n"], q["lam"][1], q["delta"]
    w = w / np.linalg.norm(w)
    return dict(
        lam2=lam2,
        delta_max=delta.max(),
        smooth_cap=2 / lam2,                         # largest possible value of the smoothness term
        dev_cap=n * delta.max(),                     # largest possible value of the deviation term
        smooth_term=2 * w @ q["Lp"] @ w,             # 2 w^T L^+ w            at the actual w
        dev_term=n * np.sum(delta * w**2),           # n sum_v delta_v w(v)^2 at the actual w
        overlap=abs(w @ q["U"][:, 1]),               # |<w, Fiedler vector>|, 1 means identical
        top_weight=np.max(w**2),                     # share of w's squared norm on one vertex
    )


def analyse(A, y):
    """Run all four methods on one graph with true labels y. Returns one flat row of results."""
    q = resistance(A)
    emb = embeddings(q)
    row = {}
    for m in METHODS:
        labels = sign_split(emb[m])
        row[f"ari_{m}"] = adjusted_rand_score(y, labels)
        row[f"nmi_{m}"] = normalized_mutual_info_score(y, labels)
        row[f"small_{m}"] = int(min(labels.sum(), len(labels) - labels.sum()))
    row.update(diagnostics(q, emb["R"]))
    row["n"] = q["n"]
    return row
