"""Core computations for Project 2: resistance-based graph clustering.

Everything here follows Deshpande & Lather, "Spectral properties of the resistance
Laplacian with applications to data clustering and anomaly detection" (arXiv:2609.04768).
Section / theorem numbers in the comments refer to that paper.

A graph is given by its symmetric adjacency matrix A (a numpy array). A may be weighted.
The graph must be connected, because effective resistance is only defined then.
"""
import numpy as np
from scipy.linalg import eigh
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

METHODS = ["L", "Lsym", "R", "Rsym"]


def resistance(A):
    """All the matrices and vectors the paper builds from a connected graph (Section 2)."""
    A = np.asarray(A, dtype=float)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError(f"A must be a square 2D matrix, got shape {A.shape}")
    n = A.shape[0]
    if n < 2:
        raise ValueError(f"graph must have at least 2 vertices, got n={n}")
    if not np.all(np.isfinite(A)):
        raise ValueError("A must contain only finite numbers")
    if not np.allclose(A, A.T, atol=1e-10, rtol=1e-10):
        raise ValueError("A must be symmetric")

    # Symmetrize exact float noise and discard self-loops before degree calculation
    # (self-loops cancel in L = D_G - A, so keeping them in deg would corrupt Lsym).
    A = 0.5 * (A + A.T)
    np.fill_diagonal(A, 0.0)
    if np.any(A < -1e-12):
        raise ValueError("A must have non-negative edge weights")
    A = np.where(A < 0.0, 0.0, A)

    n_comp, _ = connected_components(A > 0, directed=False)
    if n_comp != 1:
        raise ValueError("graph is not connected")

    deg = A.sum(axis=1)
    L = np.diag(deg) - A                         # combinatorial Laplacian L = D_G - A

    lam, U = eigh(L)                             # eigenvalues in increasing order; lam[0] = 0
    lam[0] = 0.0
    if lam[1] <= 1e-13 * max(lam[-1], 1e-300):
        raise ValueError("graph Laplacian is numerically disconnected / ill-conditioned")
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


def canonicalize_vec(v, tol=1e-10):
    """Snap near-zero entries to 0 and pick a canonical global sign (+/-1)."""
    v = np.asarray(v, dtype=float).copy()
    scale = float(np.max(np.abs(v)))
    if scale == 0.0:
        return np.zeros_like(v)
    v[np.abs(v) <= tol * scale] = 0.0
    n_pos = int(np.sum(v > 0.0))
    n_neg = int(np.sum(v < 0.0))
    if n_neg > n_pos:
        v = -v
    elif n_neg == n_pos:
        idx = int(np.argmax(np.abs(v)))
        if v[idx] < 0.0:
            v = -v
    return v


def sign_split(v, tol=1e-10):
    """Bipartition by sign after zero-tolerance snapping and canonical orientation."""
    vc = canonicalize_vec(v, tol=tol)
    return (vc >= 0.0).astype(int)


def kmeans2_1d(v):
    """Exact 1D 2-means via sorted prefix sums (deterministic, no subprocess calls)."""
    v = np.asarray(v, dtype=float)
    n = len(v)
    if n < 2 or np.allclose(v, v[0]):
        return np.zeros(n, dtype=int)
    order = np.argsort(v, kind="mergesort")
    vs = v[order]
    cs1 = np.cumsum(vs)
    cs2 = np.cumsum(vs * vs)
    k = np.arange(1, n, dtype=float)
    sse_left = cs2[:-1] - (cs1[:-1] ** 2) / k
    rem1 = cs1[-1] - cs1[:-1]
    rem2 = cs2[-1] - cs2[:-1]
    sse_right = rem2 - (rem1 ** 2) / (n - k)
    best_k = int(np.argmin(sse_left + sse_right)) + 1
    labels = np.zeros(n, dtype=int)
    labels[order[best_k:]] = 1
    return labels


def best_sweep_ari(y, v):
    """Oracle best Adjusted Rand Index over all (n - 1) threshold cuts along v."""
    y = np.asarray(y, dtype=int)
    v = np.asarray(v, dtype=float)
    n = len(v)
    if n < 2 or len(np.unique(y)) != 2:
        return 0.0
    order = np.argsort(v, kind="mergesort")
    yo = (y[order] == np.unique(y)[1]).astype(float)
    n1 = float(yo.sum())
    n0 = float(n) - n1
    k = np.arange(1, n, dtype=float)
    c11 = np.cumsum(yo)[:-1]
    c10 = k - c11
    c01 = n1 - c11
    c00 = n0 - c10
    comb2 = lambda x: x * (x - 1.0) * 0.5
    sum_nij = comb2(c11) + comb2(c10) + comb2(c01) + comb2(c00)
    sum_a = comb2(k) + comb2(n - k)
    sum_b = comb2(n1) + comb2(n0)
    tot = comb2(float(n))
    exp_idx = sum_a * sum_b / tot
    max_idx = 0.5 * (sum_a + sum_b)
    denom = max_idx - exp_idx
    ari = np.where(denom > 0.0, (sum_nij - exp_idx) / denom, 0.0)
    # Only consider split points where consecutive sorted values differ
    diff = np.diff(v[order]) > 1e-14 * max(float(np.max(np.abs(v))), 1.0)
    if not np.any(diff):
        return 0.0
    return float(np.max(ari[diff]))


def diagnostics(q, w, x_rsym=None):
    """Theorem 2.16 caps/terms for R plus normalized AM/HM transmission diagnostics for Rsym."""
    if isinstance(w, dict):
        if x_rsym is None and "Rsym" in w:
            x_rsym = w["Rsym"]
        w = w["R"]
    n, lam2, delta, t = q["n"], q["lam"][1], q["delta"], q["t"]
    w = w / np.linalg.norm(w)

    t_mean = float(t.mean())
    # Normalize t by t_mean before reciprocating/squaring to avoid overflow across scales 1e-200..1e+200
    t_norm = t / t_mean if t_mean > 0.0 else t
    hm_t_norm = float(n / np.sum(1.0 / t_norm))
    am_hm_excess = float(1.0 / hm_t_norm - 1.0)
    norm_smooth_cap = float(2.0 / (lam2 * t_mean))
    norm_ratio = float(am_hm_excess / norm_smooth_cap) if norm_smooth_cap > 0 else 0.0

    corr_inv_t = np.nan
    if x_rsym is not None:
        inv_t = 1.0 / t_norm
        inv_t = inv_t - np.mean(inv_t)
        xr = x_rsym - np.mean(x_rsym)
        n_xr = float(np.linalg.norm(xr))
        n_it = float(np.linalg.norm(inv_t))
        if n_it < 1e-12 * np.sqrt(n) or n_xr < 1e-12:
            corr_inv_t = 0.0
        else:
            corr_inv_t = float(abs(np.dot(xr / n_xr, inv_t / n_it)))

    return dict(
        lam2=float(lam2),
        delta_max=float(delta.max()),
        smooth_cap=float(2.0 / lam2),               # largest possible value of the smoothness term
        dev_cap=float(n * delta.max()),             # largest possible value of the deviation term
        smooth_term=float(2.0 * (w @ q["Lp"] @ w)), # 2 w^T L^+ w            at the actual w
        dev_term=float(n * np.sum(delta * w**2)),   # n sum_v delta_v w(v)^2 at the actual w
        overlap=float(abs(w @ q["U"][:, 1])),       # |<w, Fiedler vector>|, 1 means identical
        top_weight=float(np.max(w**2)),             # share of w's squared norm on one vertex
        t_mean=t_mean,
        am_hm_excess=am_hm_excess,                  # AM(t)/HM(t) - 1 (exact Rank-2 R0 cap excess)
        norm_smooth_cap=norm_smooth_cap,            # 2 / (lam2 * t_bar)
        norm_ratio=norm_ratio,                      # am_hm_excess / norm_smooth_cap
        corr_inv_t=corr_inv_t,                      # |corr(x_Rsym, 1/t)|
    )


def analyse(A, y):
    """Run all four methods on one graph with true labels y. Returns one flat row of results."""
    q = resistance(A)
    emb = embeddings(q)
    row = {}
    for m in METHODS:
        v = emb[m]
        labels = sign_split(v)
        labels_km = kmeans2_1d(v)
        row[f"ari_{m}"] = adjusted_rand_score(y, labels)
        row[f"nmi_{m}"] = normalized_mutual_info_score(y, labels)
        row[f"small_{m}"] = int(min(labels.sum(), len(labels) - labels.sum()))
        row[f"km_ari_{m}"] = adjusted_rand_score(y, labels_km)
        row[f"best_ari_{m}"] = best_sweep_ari(y, v)
    # Sanity baseline that uses no spectral information at all: 1D 2-means on the degree vector.
    # If this already recovers y, the "communities" are really a degree split.
    row["km_ari_deg"] = adjusted_rand_score(y, kmeans2_1d(q["deg"]))
    row.update(diagnostics(q, emb["R"], x_rsym=emb["Rsym"]))
    row["n"] = q["n"]
    return row
