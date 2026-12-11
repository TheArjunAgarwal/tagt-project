"""Part II Stress Test: Clustering Performance & Two-Caps Predictive Model Across Graph Topologies.

Systematically stress-tests:
  1. The four spectral bipartition methods: L, Lsym, R, Rsym
  2. The report's "two caps" model: ratio = dev_cap / smooth_cap = (n * delta_max) / (2 / lam2)
  3. The report's empirical claims:
     - Claim A: ratio < 1 => R succeeds; ratio > 3 => R fails & localizes
     - Claim B: R and Rsym never outperform Lsym (or L)
     - Claim C: Rsym is nearly as robust as L/Lsym, failing only slightly earlier

All seeds are fixed and recorded for full reproducibility.
"""
import hashlib
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import networkx as nx
from scipy.spatial import Delaunay

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from reslap import analyse, METHODS
from graphs import two_blocks, add_tail, add_cross_edges, knn_graph, two_class_data, is_connected

warnings.filterwarnings("ignore")

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(parents=True, exist_ok=True)


def stable_seed(*parts):
    """Deterministic 31-bit integer seed independent of PYTHONHASHSEED."""
    key = "|".join(map(str, parts)).encode("utf-8")
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "little") % (2**31)


def ensure_internal_connected(G, rng):
    """Patch any disconnected components inside a single community graph internally."""
    G = nx.convert_node_labels_to_integers(G)
    if nx.is_connected(G):
        return G
    comps = [list(c) for c in nx.connected_components(G)]
    for c_idx in range(1, len(comps)):
        u = int(rng.choice(comps[0]))
        v = int(rng.choice(comps[c_idx]))
        G.add_edge(u, v)
    return G


# ---------------------------------------------------------------------------
# Helpers for building connected 2-community graphs across topologies
# ---------------------------------------------------------------------------

def join_two_graphs(G0, G1, k_cross, rng, mode="random"):
    """Join two internally connected graphs G0, G1 with exact k_cross cross-community edges."""
    G0 = ensure_internal_connected(G0, rng)
    G1 = ensure_internal_connected(G1, rng)
    n0, n1 = len(G0), len(G1)
    n = n0 + n1
    A = np.zeros((n, n), dtype=float)
    A[:n0, :n0] = nx.to_numpy_array(G0, weight="weight")
    A[n0:, n0:] = nx.to_numpy_array(G1, weight="weight")
    y = np.concatenate([np.zeros(n0, dtype=int), np.ones(n1, dtype=int)])

    deg0 = A[:n0, :n0].sum(axis=1)
    deg1 = A[n0:, n0:].sum(axis=1)

    if mode == "hubs":
        # Connect top-degree hubs across communities
        idx0 = np.argsort(deg0)[::-1][:max(5, int(np.ceil(np.sqrt(k_cross) * 2)))]
        idx1 = np.argsort(deg1)[::-1][:max(5, int(np.ceil(np.sqrt(k_cross) * 2)))] + n0
        pairs = [(i, j) for i in idx0 for j in idx1]
        rng.shuffle(pairs)
        for i, j in pairs[:k_cross]:
            A[i, j] = A[j, i] = 1.0
    elif mode == "periphery":
        # Connect lowest-degree vertices across communities
        idx0 = np.argsort(deg0)[:max(5, int(np.ceil(np.sqrt(k_cross) * 2)))]
        idx1 = np.argsort(deg1)[:max(5, int(np.ceil(np.sqrt(k_cross) * 2)))] + n0
        pairs = [(i, j) for i in idx0 for j in idx1]
        rng.shuffle(pairs)
        for i, j in pairs[:k_cross]:
            A[i, j] = A[j, i] = 1.0
    else:
        # Random cross edges
        added = 0
        tries = 0
        while added < k_cross and tries < k_cross * 50 + 500:
            i = int(rng.integers(0, n0))
            j = int(rng.integers(n0, n))
            if A[i, j] == 0:
                A[i, j] = A[j, i] = 1.0
                added += 1
            tries += 1

    # Because both G0 and G1 are internally connected and k_cross >= 1, A is already connected.
    return A, y


def connected_lcc_with_labels(G, y):
    """Restrict to largest connected component, returning (A, y_sub) if both classes present."""
    lcc = sorted(max(nx.connected_components(G), key=len))
    H = G.subgraph(lcc)
    A = nx.to_numpy_array(H, weight="weight")
    y_sub = y[lcc]
    if len(np.unique(y_sub)) < 2:
        return None, None
    return A, y_sub


def make_dcsbm_two_blocks(n0, n1, p_in, p_out, alpha, rng):
    """Degree-corrected 2-block SBM with Pareto(alpha) expected degree multipliers."""
    n = n0 + n1
    y = np.concatenate([np.zeros(n0, dtype=int), np.ones(n1, dtype=int)])
    same = y[:, None] == y[None, :]
    for _ in range(500):
        w = rng.pareto(alpha, n) + 1.0
        w = w / w.mean()
        P = np.clip(np.where(same, p_in, p_out) * np.outer(w, w), 0.0, 1.0)
        upper = np.triu(rng.random((n, n)) < P, k=1)
        A = (upper | upper.T).astype(float)
        if is_connected(A):
            return A, y
    # Fallback: take LCC
    return connected_lcc_with_labels(nx.from_numpy_array(A), y)


def make_asymmetric_sbm(n0, n1, p0, p1, p_out, rng):
    n = n0 + n1
    y = np.concatenate([np.zeros(n0, dtype=int), np.ones(n1, dtype=int)])
    P = np.full((n, n), p_out)
    P[:n0, :n0] = p0
    P[n0:, n0:] = p1
    for _ in range(500):
        upper = np.triu(rng.random((n, n)) < P, k=1)
        A = (upper | upper.T).astype(float)
        if is_connected(A):
            return A, y
    return connected_lcc_with_labels(nx.from_numpy_array(A), y)


def make_spatial_two_clusters(n_half, sep, kind, rng, radius=0.45):
    """Two 2D Gaussian clusters of n_half points; graph built via RGG, Delaunay, or Gabriel."""
    pts0 = rng.normal(loc=[0.0, 0.0], scale=1.0, size=(n_half, 2))
    pts1 = rng.normal(loc=[sep, 0.0], scale=1.0, size=(n_half, 2))
    pts = np.vstack([pts0, pts1])
    y = np.repeat([0, 1], n_half)
    n = len(pts)

    if kind == "rgg":
        D = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
        A = ((D <= radius) & (D > 0)).astype(float)
        return connected_lcc_with_labels(nx.from_numpy_array(A), y)
    elif kind in ("delaunay", "gabriel"):
        tri = Delaunay(pts)
        G_del = nx.Graph()
        G_del.add_nodes_from(range(n))
        for s in tri.simplices:
            G_del.add_edge(int(s[0]), int(s[1]))
            G_del.add_edge(int(s[1]), int(s[2]))
            G_del.add_edge(int(s[0]), int(s[2]))
        if kind == "delaunay":
            return nx.to_numpy_array(G_del), y
        # Gabriel subgraph
        G = nx.Graph()
        G.add_nodes_from(range(n))
        for u, v in G_del.edges():
            mid = 0.5 * (pts[u] + pts[v])
            r2 = np.sum((pts[u] - mid) ** 2)
            d2 = np.sum((pts - mid) ** 2, axis=1)
            d2[u] = d2[v] = np.inf
            if np.all(d2 >= r2 - 1e-12):
                G.add_edge(u, v)
        return connected_lcc_with_labels(G, y)
    raise ValueError(kind)


def make_caveman_two_super(n_cliques_per_side, clique_size, p_rewire, rng):
    """2 super-communities, each a ring of `n_cliques_per_side` cliques, joined by 3 weak bridges."""
    def super_block():
        G = nx.ring_of_cliques(n_cliques_per_side, clique_size)
        if p_rewire > 0:
            edges = list(G.edges())
            nodes = list(G.nodes())
            for u, v in edges:
                if rng.random() < p_rewire:
                    w = int(rng.choice(nodes))
                    if w != u and not G.has_edge(u, w):
                        G.remove_edge(u, v)
                        G.add_edge(u, w)
                        if not nx.is_connected(G):
                            # Revert rewiring if it disconnects the super-community internally
                            G.remove_edge(u, w)
                            G.add_edge(u, v)
        return G
    return join_two_graphs(super_block(), super_block(), k_cross=3, rng=rng)


def make_elongated_grids_parallel(length, width, k_cross, rng):
    """Two elongated (length x width) 2D grids joined by k_cross parallel edges between them."""
    G0 = nx.grid_2d_graph(length, width)
    G1 = nx.grid_2d_graph(length, width)
    return join_two_graphs(G0, G1, k_cross=k_cross, rng=rng)


def make_barbell_labeled(clique_size, path_len):
    """Two cliques of size `clique_size` joined by a path of `path_len` vertices."""
    G = nx.barbell_graph(clique_size, path_len)
    A = nx.to_numpy_array(G)
    n = len(A)
    y = np.zeros(n, dtype=int)
    # Left clique: 0..clique_size-1, path: clique_size..clique_size+path_len-1, right clique: rest
    mid = clique_size + path_len // 2
    y[mid:] = 1
    return A, y


# ---------------------------------------------------------------------------
# Stress-test runner
# ---------------------------------------------------------------------------

def run_suite():
    rows = []
    SEEDS = 15

    def eval_setting(suite, family, param_name, param_val, make_fn, n_seeds=SEEDS, n_target=None):
        base_seed = stable_seed(suite, family, param_val)
        for s in range(n_seeds):
            rng = np.random.default_rng([base_seed, s])
            A, y = make_fn(rng)
            if A is None or len(A) < 4 or not is_connected(A):
                continue
            res = analyse(A, y)
            n_cur = int(res["n"])
            res.update(
                suite=suite,
                family=family,
                param_name=param_name,
                param_val=str(param_val),
                seed=s,
                ratio=res["dev_cap"] / res["smooth_cap"],
                n_dropped=int(n_target - n_cur) if n_target is not None else 0,
            )
            rows.append(res)
        print(f"  done: {suite:4s} | {family:34s} | {param_name}={param_val}", flush=True)

    # ---- S1: Random Regular 2-block (tiny deviation cap!) ----
    for k in [5, 15, 30, 60, 120, 200, 350]:
        eval_setting("S1", "Random 10-regular blocks", "k_cross", k,
                     lambda rng, k=k: join_two_graphs(
                         nx.random_regular_graph(10, 100, seed=int(rng.integers(1e9))),
                         nx.random_regular_graph(10, 100, seed=int(rng.integers(1e9))),
                         k, rng))

    # ---- S2: Degree-Corrected SBM (heavy-tailed degrees) ----
    for alpha in [1.5, 2.0, 3.0]:
        for p_out in [0.002, 0.01, 0.05]:
            eval_setting("S2", f"DC-SBM Pareto(a={alpha})", "p_out", p_out,
                         lambda rng, a=alpha, po=p_out: make_dcsbm_two_blocks(100, 100, 0.20, po, a, rng))

    # ---- S3: Scale-Free (BA & Holme-Kim) with random / hub / periphery bridges ----
    for mode in ["random", "hubs", "periphery"]:
        for k in [5, 20, 50]:
            eval_setting("S3", f"BA(m=3) bridges={mode}", "k_cross", k,
                         lambda rng, m=mode, k=k: join_two_graphs(
                             nx.barabasi_albert_graph(100, 3, seed=int(rng.integers(1e9))),
                             nx.barabasi_albert_graph(100, 3, seed=int(rng.integers(1e9))),
                             k, rng, mode=m))
    for k in [5, 20, 50]:
        eval_setting("S3", "Holme-Kim(m=3,p=0.8)", "k_cross", k,
                     lambda rng, k=k: join_two_graphs(
                         nx.powerlaw_cluster_graph(100, 3, 0.8, seed=int(rng.integers(1e9))),
                         nx.powerlaw_cluster_graph(100, 3, 0.8, seed=int(rng.integers(1e9))),
                         k, rng))

    # ---- S4: Small-World (Watts-Strogatz) sweeping rewiring p ----
    for p_rw in [0.0, 0.01, 0.05, 0.2, 0.5, 1.0]:
        eval_setting("S4", "Watts-Strogatz(k=8, cross=15)", "p_rewire", p_rw,
                     lambda rng, p=p_rw: join_two_graphs(
                         nx.watts_strogatz_graph(100, 8, p, seed=int(rng.integers(1e9))),
                         nx.watts_strogatz_graph(100, 8, p, seed=int(rng.integers(1e9))),
                         15, rng))

    # ---- S5: Road / Planar / Spatial graphs ----
    for k in [1, 3, 10, 25]:
        eval_setting("S5", "Two 2D grids (10x10)", "k_cross", k,
                     lambda rng, k=k: join_two_graphs(
                         nx.grid_2d_graph(10, 10), nx.grid_2d_graph(10, 10), k, rng))
    # Elongated parallel grids (false positive trap for two caps: internal bottleneck!)
    for k in [5, 15, 30]:
        eval_setting("S5", "Two elongated grids (25x4)", "k_cross", k,
                     lambda rng, k=k: make_elongated_grids_parallel(25, 4, k, rng))
    for sep in [2.5, 3.5, 4.5]:
        eval_setting("S5", "Spatial RGG (2 blobs, r=1.0)", "sep", sep,
                     lambda rng, s=sep: make_spatial_two_clusters(100, s, "rgg", rng, radius=1.0), n_target=200)
        eval_setting("S5", "Spatial Delaunay (2 blobs)", "sep", sep,
                     lambda rng, s=sep: make_spatial_two_clusters(100, s, "delaunay", rng), n_target=200)
        eval_setting("S5", "Spatial Gabriel (2 blobs)", "sep", sep,
                     lambda rng, s=sep: make_spatial_two_clusters(100, s, "gabriel", rng), n_target=200)

    # ---- S6: Asymmetric Communities, Core-Periphery, Caveman ----
    # S6a: Size imbalance
    for n1 in [10, 20, 40, 60, 100]:
        eval_setting("S6", "Size imbalance (p_in=0.3,p_out=0.01)", "n_small", n1,
                     lambda rng, n1=n1: make_asymmetric_sbm(200 - n1, n1, 0.3, 0.3, 0.01, rng))
        eval_setting("S6", "Size imbalance (p_in=0.3,p_out=0.05)", "n_small", n1,
                     lambda rng, n1=n1: make_asymmetric_sbm(200 - n1, n1, 0.3, 0.3, 0.05, rng))

    # S6b: Density imbalance (one dense block, one sparse block)
    for p1 in [0.04, 0.08, 0.15, 0.25, 0.40]:
        eval_setting("S6", "Density imbalance (p0=0.4,p_out=0.01)", "p1", p1,
                     lambda rng, p1=p1: make_asymmetric_sbm(100, 100, 0.40, p1, 0.01, rng))
        eval_setting("S6", "Density imbalance (p0=0.4,p_out=0.04)", "p1", p1,
                     lambda rng, p1=p1: make_asymmetric_sbm(100, 100, 0.40, p1, 0.04, rng))

    # S6c: Core-periphery (dense core n0=60 p0=0.5 + sparse periphery n1=140 p1=0.05)
    for p_out in [0.005, 0.02, 0.05, 0.10]:
        eval_setting("S6", "Core-periphery (60@0.5 vs 140@0.05)", "p_out", p_out,
                     lambda rng, po=p_out: make_asymmetric_sbm(60, 140, 0.50, 0.05, po, rng))

    # S6d: Hierarchical Relaxed Caveman (2 super-communities of 5 x K10)
    for p_rw in [0.0, 0.05, 0.15]:
        eval_setting("S6", "Relaxed caveman (2x 5*K10)", "p_rewire", p_rw,
                     lambda rng, p=p_rw: make_caveman_two_super(5, 10, p, rng))

    # ---- S7: Trees, Lollipops (long tail), Barbells ----
    for k in [1, 2, 5, 10]:
        eval_setting("S7", "Two random trees (n=100+100)", "k_cross", k,
                     lambda rng, k=k: join_two_graphs(
                         nx.random_labeled_tree(100, seed=int(rng.integers(1e9))),
                         nx.random_labeled_tree(100, seed=int(rng.integers(1e9))),
                         k, rng))

    # S7b: Long-tail sweep (extending E3a to L=200 where ratio drops back < 1!)
    for L_tail in [0, 1, 4, 8, 16, 32, 64, 128, 200]:
        def make_long_tail(rng, Lt=L_tail):
            A, y = two_blocks(100, 0.3, 0.0, rng, cross=5)
            return add_tail(A, y, Lt, rng)
        eval_setting("S7", "Two blocks + long tail (lollipop)", "tail_len", L_tail, make_long_tail, n_seeds=10)

    # S7c: Barbell (deterministic)
    for p_len in [1, 5, 15, 30]:
        eval_setting("S7", "Barbell (2x K40 + path)", "bridge_len", p_len,
                     lambda rng, pl=p_len: make_barbell_labeled(40, pl), n_seeds=1)

    # ---- S8: Dense, Bipartite, Hypercubes ----
    for k in [5, 20, 60, 120]:
        eval_setting("S8", "Two random bipartite (50+50 each)", "k_cross", k,
                     lambda rng, k=k: join_two_graphs(
                         nx.bipartite.random_graph(50, 50, 0.25, seed=int(rng.integers(1e9))),
                         nx.bipartite.random_graph(50, 50, 0.25, seed=int(rng.integers(1e9))),
                         k, rng))

    for k in [1, 5, 15, 40, 80]:
        eval_setting("S8", "Two Hypercubes Q6 (64+64)", "k_cross", k,
                     lambda rng, k=k: join_two_graphs(
                         nx.hypercube_graph(6), nx.hypercube_graph(6), k, rng))

    for p_out in [0.05, 0.20, 0.40, 0.60]:
        eval_setting("S8", "Ultra-dense SBM (p_in=0.8)", "p_out", p_out,
                     lambda rng, po=p_out: two_blocks(100, 0.80, po, rng))

    # ---- S9: Weighted & Adversarial-Weight Communities ----
    # S9a: Lognormal edge weights on SBM (heavy-tailed conductance)
    for sigma in [0.5, 1.5, 2.5]:
        def make_lognorm(rng, sig=sigma):
            A, y = two_blocks(100, 0.30, 0.02, rng)
            W = rng.lognormal(0.0, sig, size=A.shape)
            W = 0.5 * (W + W.T)
            return A * W, y
        eval_setting("S9", "Weighted SBM lognormal weights", "sigma", sigma, make_lognorm)

    # S9b: Internal high-weight hub/star perturbation (tests L vs Lsym vs R vs Rsym!)
    for w_hub in [1.0, 10.0, 50.0, 200.0]:
        def make_heavy_hub(rng, wh=w_hub):
            A, y = two_blocks(100, 0.25, 0.05, rng)
            # Boost all internal edges incident to 5 hubs in each block
            for v in list(range(5)) + list(range(100, 105)):
                mask = (y == y[v]) & (A[v] > 0)
                A[v, mask] = wh
                A[mask, v] = wh
            return A, y
        eval_setting("S9", "Weighted SBM heavy internal hubs", "w_hub", w_hub, make_heavy_hub)

    # S9c: Strong cross-edge outlier (1 single bridge edge with huge weight W_bridge)
    for w_br in [1.0, 10.0, 50.0, 200.0]:
        def make_heavy_bridge(rng, wb=w_br):
            A, y = two_blocks(100, 0.30, 0.0, rng, cross=5)
            # Pick one cross edge and give it weight wb
            cross_i, cross_j = np.where((A[:100, 100:] > 0))
            if len(cross_i) > 0:
                A[cross_i[0], 100 + cross_j[0]] = wb
                A[100 + cross_j[0], cross_i[0]] = wb
            return A, y
        eval_setting("S9", "SBM + 1 heavy cross-edge", "w_bridge", w_br, make_heavy_bridge)

    # S9d: Real datasets k-NN parameter sweep (Iris, Wine, Digits 3v8, Breast Cancer)
    real_specs = [
        ("Iris (0v1)", "iris", [0, 1]),
        ("Wine (0v1)", "wine", [0, 1]),
        ("Wine (1v2)", "wine", [1, 2]),
        ("Digits (3v8)", "digits", [3, 8]),
        ("Digits (4v9)", "digits", [4, 9]),
        ("BreastCancer", "breast_cancer", [0, 1]),
    ]
    for label, ds_name, classes in real_specs:
        X, y = two_class_data(ds_name, classes)
        for k_nn in [5, 10, 15, 30, 50]:
            if k_nn >= len(X):
                continue
            A = knn_graph(X, k=k_nn)
            if not is_connected(A):
                continue
            eval_setting("S9", f"Real kNN: {label}", "k", k_nn,
                         lambda rng, A=A, y=y: (A, y), n_seeds=1)

    # ---- S10: Dynamic Edge Deletions (SBM & BA) ----
    for del_frac in [0.0, 0.3, 0.6, 0.8]:
        def make_deleted_sbm(rng, df=del_frac):
            A, y = two_blocks(100, 0.30, 0.005, rng)
            if df > 0:
                G = nx.from_numpy_array(A)
                edges = list(G.edges())
                rng.shuffle(edges)
                n_del = int(df * len(edges))
                # Delete edges without disconnecting: protect a spanning tree, then delete in random order.
                # The protected tree must be RANDOM. On an unweighted graph nx.minimum_spanning_tree
                # follows edge-listing order, which protected ~38 of ~48 cross-community edges and made
                # the "80% deletion" setting keep ~4x the nominal share of cross edges (audit fix).
                for a, b in G.edges():
                    G[a][b]["tree_key"] = float(rng.random())
                st = set(tuple(sorted(e)) for e in nx.minimum_spanning_tree(G, weight="tree_key").edges())
                removed = 0
                for u, v in edges:
                    if removed >= n_del:
                        break
                    if tuple(sorted((u, v))) not in st:
                        G.remove_edge(u, v)
                        removed += 1
                A = nx.to_numpy_array(G)
            return A, y
        eval_setting("S10", "Dynamic SBM edge deletions", "del_frac", del_frac, make_deleted_sbm)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "stress_clustering_all.csv", index=False)
    print(f"\nSaved {len(df)} total stress-test runs to {OUT / 'stress_clustering_all.csv'}")
    return df


if __name__ == "__main__":
    run_suite()
