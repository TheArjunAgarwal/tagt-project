"""Part I Stress Test: Invariants, Adversarial Inputs, Connected Partitions, and Scaling.

Tests reslap.py across the full catalog of graph models:
  1. Degenerate, adversarial, and weighted edge cases
  2. Mathematical identities (Thm 2.4, 2.16, 3.4, 3.7, PSD, caps) across 40+ graph families
  3. Connected partition theorem (Gupta-Lather-Balaji) & sign_split zero/multiplicity edge cases
  4. Runtime and memory scaling up to n = 2000
"""
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np
import pandas as pd
import networkx as nx
from scipy.spatial import Delaunay, cKDTree

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from reslap import resistance, embeddings, sign_split, diagnostics, METHODS

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Extra graph generators covering the full catalog
# ---------------------------------------------------------------------------

def largest_cc_adj(G, weight=None):
    """Return adjacency matrix of the largest connected component of an undirected graph."""
    if G.is_directed():
        G = G.to_undirected()
    if len(G) == 0:
        return np.zeros((0, 0))
    lcc = max(nx.connected_components(G), key=len)
    H = G.subgraph(lcc).copy()
    return nx.to_numpy_array(H, weight=weight)


def make_delaunay(n, rng):
    pts = rng.random((n, 2))
    tri = Delaunay(pts)
    G = nx.Graph()
    G.add_nodes_from(range(n))
    for s in tri.simplices:
        G.add_edge(int(s[0]), int(s[1]))
        G.add_edge(int(s[1]), int(s[2]))
        G.add_edge(int(s[0]), int(s[2]))
    return G, pts


def make_gabriel(n, rng):
    G_del, pts = make_delaunay(n, rng)
    G = nx.Graph()
    G.add_nodes_from(range(n))
    for u, v in G_del.edges():
        mid = 0.5 * (pts[u] + pts[v])
        r2 = np.sum((pts[u] - mid) ** 2)
        d2 = np.sum((pts - mid) ** 2, axis=1)
        d2[u] = d2[v] = np.inf
        if np.all(d2 >= r2 - 1e-12):
            G.add_edge(u, v)
    return G


def make_rng_graph(n, rng):
    """Relative Neighborhood Graph (subgraph of Delaunay)."""
    G_del, pts = make_delaunay(n, rng)
    G = nx.Graph()
    G.add_nodes_from(range(n))
    for u, v in G_del.edges():
        duv = np.sum((pts[u] - pts[v]) ** 2)
        du = np.sum((pts - pts[u]) ** 2, axis=1)
        dv = np.sum((pts - pts[v]) ** 2, axis=1)
        m = np.maximum(du, dv)
        m[u] = m[v] = np.inf
        if np.all(m >= duv - 1e-12):
            G.add_edge(u, v)
    return G


def make_kronecker_rmat(k_exp, rng, probs=(0.57, 0.19, 0.19, 0.05), edge_factor=8):
    """R-MAT / Kronecker graph on n = 2^k_exp vertices."""
    n = 1 << k_exp
    m = edge_factor * n
    p = np.array(probs, dtype=float)
    p /= p.sum()
    cdf = np.cumsum(p)
    G = nx.Graph()
    G.add_nodes_from(range(n))
    for _ in range(m):
        u = 0
        v = 0
        for b in range(k_exp):
            r = rng.random()
            bit = 1 << (k_exp - 1 - b)
            if r < cdf[0]:
                pass
            elif r < cdf[1]:
                v |= bit
            elif r < cdf[2]:
                u |= bit
            else:
                u |= bit
                v |= bit
        if u != v:
            G.add_edge(u, v)
    return G


def make_hyperbolic_like(n, rng, alpha=0.75, R_disk=6.0):
    """2D Hyperbolic Random Graph (Krioukov et al. native disk model)."""
    # Radial coords with density ~ sinh(alpha * r), angles uniform on [0, 2pi)
    u = rng.random(n)
    radii = np.arccosh(1.0 + u * (np.cosh(alpha * R_disk) - 1.0)) / alpha
    theta = rng.uniform(0, 2 * np.pi, n)
    dtheta = np.abs(theta[:, None] - theta[None, :])
    dtheta = np.minimum(dtheta, 2 * np.pi - dtheta)
    # Hyperbolic law of cosines: cosh d = cosh r1 cosh r2 - sinh r1 sinh r2 cos dtheta
    ch = (np.cosh(radii[:, None]) * np.cosh(radii[None, :])
          - np.sinh(radii[:, None]) * np.sinh(radii[None, :]) * np.cos(dtheta))
    A = ((ch <= np.cosh(R_disk)) & (~np.eye(n, dtype=bool))).astype(float)
    return nx.from_numpy_array(A)


def make_paley(q):
    """Paley graph on prime q == 1 (mod 4)."""
    assert q % 4 == 1
    qr = {(x * x) % q for x in range(1, q)}
    G = nx.Graph()
    G.add_nodes_from(range(q))
    for i in range(q):
        for j in range(i + 1, q):
            if (j - i) % q in qr:
                G.add_edge(i, j)
    return G


def make_random_recursive_tree(n, rng):
    G = nx.Graph()
    G.add_node(0)
    for i in range(1, n):
        parent = int(rng.integers(i))
        G.add_edge(parent, i)
    return G


def make_caterpillar(spine_len, legs_per_node):
    G = nx.path_graph(spine_len)
    nxt = spine_len
    for u in range(spine_len):
        for _ in range(legs_per_node):
            G.add_edge(u, nxt)
            nxt += 1
    return G


def make_spider(arms, arm_len):
    """Symmetric spider: central node 0 with `arms` paths of length `arm_len`."""
    G = nx.Graph()
    G.add_node(0)
    nxt = 1
    for _ in range(arms):
        prev = 0
        for _ in range(arm_len):
            G.add_edge(prev, nxt)
            prev = nxt
            nxt += 1
    return G


def make_threshold_graph(n, rng):
    """Build a random connected threshold graph via dominating/isolated sequence."""
    seq = [str(rng.choice(["d", "i"])) for _ in range(n - 1)] + ["d"]  # last 'd' ensures connected
    G = nx.Graph()
    G.add_node(0)
    for k, s in enumerate(seq, start=1):
        G.add_node(k)
        if s == "d":
            for u in range(k):
                G.add_edge(u, k)
    return G


def make_interval_graph(n, rng):
    starts = rng.uniform(0, 1, n)
    lengths = rng.uniform(0.05, 0.25, n)
    ends = starts + lengths
    G = nx.Graph()
    G.add_nodes_from(range(n))
    for i in range(n):
        for j in range(i + 1, n):
            if starts[i] <= ends[j] and starts[j] <= ends[i]:
                G.add_edge(i, j)
    return G


def make_percolated_grid(side, keep_p, rng):
    G = nx.grid_2d_graph(side, side)
    G = nx.convert_node_labels_to_integers(G)
    keep = [e for e in G.edges() if rng.random() < keep_p]
    H = nx.Graph()
    H.add_nodes_from(G.nodes())
    H.add_edges_from(keep)
    return H


def make_knn_undirected(n, k, rng):
    pts = rng.random((n, 2))
    tree = cKDTree(pts)
    dists, idxs = tree.query(pts, k=k + 1)
    G = nx.Graph()
    G.add_nodes_from(range(n))
    for i in range(n):
        for j in idxs[i, 1:]:
            G.add_edge(i, int(j))
    return G


def make_dcsbm(n_half, p_in, p_out, rng, alpha=2.2):
    """Degree-corrected 2-block SBM via Pareto vertex weights."""
    n = 2 * n_half
    w = (rng.pareto(alpha, n) + 1.0)
    w = w / w.mean()
    y = np.repeat([0, 1], n_half)
    same = y[:, None] == y[None, :]
    base = np.where(same, p_in, p_out)
    P = np.clip(base * np.outer(w, w), 0.0, 1.0)
    upper = np.triu(rng.random((n, n)) < P, k=1)
    A = (upper | upper.T).astype(float)
    return nx.from_numpy_array(A)


# ---------------------------------------------------------------------------
# 1. Adversarial & Pathological Input Tests
# ---------------------------------------------------------------------------

def run_adversarial_tests():
    print("=" * 78)
    print("SECTION 1: ADVERSARIAL & PATHOLOGICAL INPUTS")
    print("=" * 78)
    rng = np.random.default_rng(42)
    records = []

    def try_case(name, A, expected_note):
        status = "OK"
        detail = ""
        try:
            q = resistance(A)
            emb = embeddings(q)
            dg = diagnostics(q, emb)
            # Check NaN/Inf
            has_bad = (
                any(not np.all(np.isfinite(q[k])) for k in ["L", "Lp", "R", "RL", "t", "delta"])
                or any(not np.all(np.isfinite(emb[m])) for m in METHODS)
            )
            # Check Thm 2.4 residual (both absolute and scale-normalized)
            n = q["n"]
            P = np.eye(n) - np.ones((n, n)) / n
            lhs_24 = q["RL"]
            rhs_24 = 2 * q["Lp"] + 2 * n * q["d"].mean() * P + n * P @ np.diag(q["delta"]) @ P
            r_24 = float(np.max(np.abs(lhs_24 - rhs_24)))
            rel_24 = r_24 / max(float(np.max(np.abs(lhs_24))), 1e-300)
            detail = (
                f"n={n}, lam2={q['lam'][1]:.3e}, finite={not has_bad}, "
                f"rel_Thm2.4={rel_24:.2e}, ratio={dg['dev_cap']/dg['smooth_cap']:.2e}"
            )
            if has_bad:
                status = "NAN/INF"
            elif rel_24 > 1e-6:
                # finite but numerically wrong (e.g. bridge weight 1e-10 makes L+ ill-conditioned)
                status = "INACCURATE"
        except Exception as e:
            status = type(e).__name__
            detail = str(e)
        records.append(dict(case=name, status=status, detail=detail, note=expected_note))
        print(f"  [{status:14s}] {name:42s} | {detail}")

    # Degenerate sizes
    try_case("Empty graph (n=0)", np.zeros((0, 0)), "Clean ValueError on n<2")
    try_case("Single node (n=1)", np.zeros((1, 1)), "Clean ValueError on n<2")
    try_case("Single edge K2 (n=2)", np.array([[0., 1.], [1., 0.]]), "Minimal connected graph")

    # Disconnected graphs
    A_disc = np.zeros((10, 10))
    A_disc[:5, :5] = 1 - np.eye(5)
    A_disc[5:, 5:] = 1 - np.eye(5)
    try_case("Disconnected (2 x K5)", A_disc, "Cleanly rejects disconnected graph")

    A_iso = np.zeros((10, 10))
    A_iso[:9, :9] = 1 - np.eye(9)
    try_case("Graph + 1 isolated vertex", A_iso, "Cleanly rejects isolated vertex")

    # Self-loops: after fix, Lsym and all embeddings ignore self-loops identically
    A_base = nx.to_numpy_array(nx.karate_club_graph())
    A_loop = A_base.copy()
    A_loop[0, 0] = 100.0
    try_case("Karate + heavy self-loop (A[0,0]=100)", A_loop, "Self-loops zeroed before deg; Lsym matches clean")
    q_base, q_loop = resistance(A_base), resistance(A_loop)
    emb_base, emb_loop = embeddings(q_base), embeddings(q_loop)
    l_diff = np.max(np.abs(q_base["L"] - q_loop["L"]))
    r_diff = np.max(np.abs(q_base["RL"] - q_loop["RL"]))
    lsym_overlap = abs(np.dot(emb_base["Lsym"] / np.linalg.norm(emb_base["Lsym"]),
                              emb_loop["Lsym"] / np.linalg.norm(emb_loop["Lsym"])))
    print(f"      -> Self-loop check: |dL|={l_diff:.1e}, |dRL|={r_diff:.1e}, |<Lsym_base, Lsym_loop>|={lsym_overlap:.4f}")

    # Multigraph / parallel edges (integer multiplicities > 1)
    A_multi = A_base.copy()
    A_multi[0, 1] = A_multi[1, 0] = 5.0
    try_case("Parallel edges (multiplicity 5 on 0-1)", A_multi, "Treated as edge weight 5 (5 parallel unit resistors)")

    # Directed / asymmetric adjacency matrix (e.g. random DAG / directed preferential attachment)
    G_dag = nx.gnp_random_graph(20, 0.3, seed=1, directed=True)
    G_dag = nx.DiGraph([(u, v) for (u, v) in G_dag.edges() if u < v])
    A_dag = nx.to_numpy_array(G_dag)
    try_case("Directed DAG (upper triangular A)", A_dag, "Cleanly rejects asymmetric directed DAG")

    # Asymmetric matrix with strong upper triangle and path in lower triangle
    A_asym = np.zeros((10, 10))
    for i in range(9):
        A_asym[i + 1, i] = 1.0       # lower triangle = path
        A_asym[i, i + 1] = 100.0     # upper triangle = 100x different!
    try_case("Asymmetric A (lower=1, upper=100)", A_asym, "Cleanly rejects asymmetric weighted matrix")

    # Negative weights and negative cycles
    A_neg_edge = A_base.copy()
    A_neg_edge[0, 1] = A_neg_edge[1, 0] = -2.0
    try_case("Negative edge weight (w=-2 on 0-1)", A_neg_edge, "Cleanly rejects negative weight")

    A_neg_all = -A_base.copy()
    try_case("All negative weights (-Karate)", A_neg_all, "Cleanly rejects all-negative weights")

    # Extreme weight scales (positive, connected)
    for scale in [1e-12, 1e-10, 1e-8, 1e-6, 1e6, 1e12, 1e100, 1e200]:
        try_case(f"Uniform weight scale {scale:.0e} (Karate)", A_base * scale,
                 "Scale-invariant across 212 orders of magnitude")

    # Connected barbell with tiny bridge weight
    A_bridge = np.zeros((20, 20))
    A_bridge[:10, :10] = 1 - np.eye(10)
    A_bridge[10:, 10:] = 1 - np.eye(10)
    for w_b in [1e-4, 1e-8, 1e-10]:
        Ab = A_bridge.copy()
        Ab[9, 10] = Ab[10, 9] = w_b
        try_case(f"Barbell with bridge weight {w_b:.0e}", Ab, "Weak bridge still recognized as connected")

    # Huge dynamic range weights (10^9 : 1)
    A_dyn = A_base.copy()
    A_dyn[A_dyn > 0] = rng.choice([1.0, 1e9], size=int((A_dyn > 0).sum()))
    A_dyn = 0.5 * (A_dyn + A_dyn.T)
    try_case("Huge dynamic weight range (1 vs 1e9)", A_dyn, "Conditioning & precision stress")

    # Dense graph with tiny weight perturbation (tie-breaking)
    A_tie = 1.0 - np.eye(30)
    noise = rng.uniform(-1e-12, 1e-12, (30, 30))
    noise = 0.5 * (noise + noise.T)
    np.fill_diagonal(noise, 0.0)
    try_case("K30 + 1e-12 weight jitter (tie-break)", A_tie + noise, "Near-degenerate eigenspace")

    # Very long path (testing lam2 ~ pi^2 / n^2 precision & threshold)
    for n_path in [50, 200, 500, 1000]:
        A_p = nx.to_numpy_array(nx.path_graph(n_path))
        try_case(f"Long path P_{n_path}", A_p, "High diameter, small lam2 ~ pi^2/n^2")

    # Star with many leaves (degree skew)
    for n_star in [50, 500, 1500]:
        A_s = nx.to_numpy_array(nx.star_graph(n_star))
        try_case(f"Star S_{n_star} (n={n_star+1})", A_s, "Extreme degree skew & multiplicity n-2")

    # Lollipop (large clique + long path)
    A_lol = nx.to_numpy_array(nx.lollipop_graph(50, 150))
    try_case("Lollipop(50, 150) (max cover time)", A_lol, "Extreme resistance asymmetry")

    # Barbell
    A_bar = nx.to_numpy_array(nx.barbell_graph(30, 50))
    try_case("Barbell(30, 50)", A_bar, "Two cliques + long bridge path")

    pd.DataFrame(records).to_csv(OUT / "adversarial_results.csv", index=False)
    return records


# ---------------------------------------------------------------------------
# 2. Mathematical Identities & Connected Partition Across Catalog Families
# ---------------------------------------------------------------------------

def build_catalog_graphs(rng):
    """Build 45+ representative connected graphs across all catalog categories."""
    catalog = []

    def add(cat, name, G_or_A):
        if isinstance(G_or_A, np.ndarray):
            A = G_or_A.astype(float)
        else:
            A = largest_cc_adj(G_or_A)
        if len(A) >= 3:
            catalog.append((cat, name, A))

    # 1. Classical random graphs
    add("Classical", "ER sparse (n=100, p=0.05)", nx.gnp_random_graph(100, 0.05, seed=1))
    add("Classical", "ER medium (n=100, p=0.20)", nx.gnp_random_graph(100, 0.20, seed=2))
    add("Classical", "ER dense (n=100, p=0.70)", nx.gnp_random_graph(100, 0.70, seed=3))
    add("Classical", "Random 3-regular (n=100)", nx.random_regular_graph(3, 100, seed=4))
    add("Classical", "Random 10-regular (n=100)", nx.random_regular_graph(10, 100, seed=5))
    # Configuration model (power-law degree sequence, collapsed to simple)
    deg_seq = nx.utils.powerlaw_sequence(100, 2.5, seed=6)
    deg_seq = [max(2, int(round(d))) for d in deg_seq]
    if sum(deg_seq) % 2 == 1:
        deg_seq[0] += 1
    G_cfg = nx.configuration_model(deg_seq, seed=6)
    add("Classical", "Configuration model (simple)", nx.Graph(G_cfg))
    # Chung-Lu expected degree
    w_cl = np.clip(rng.pareto(2.3, 100) * 3 + 2.5, 2, 40)
    add("Classical", "Chung-Lu heavy-tail (n=100)", nx.expected_degree_graph(w_cl.tolist(), selfloops=False, seed=7))
    # Random geometric graph
    add("Classical", "Random Geometric (n=100, r=0.20)", nx.random_geometric_graph(100, 0.20, seed=8))
    add("Classical", "Random Geometric (n=100, r=0.35)", nx.random_geometric_graph(100, 0.35, seed=9))

    # 2. Small-world and scale-free
    add("SmallWorld/SF", "Watts-Strogatz (n=100, k=6, p=0.02)", nx.watts_strogatz_graph(100, 6, 0.02, seed=10))
    add("SmallWorld/SF", "Watts-Strogatz (n=100, k=6, p=0.20)", nx.watts_strogatz_graph(100, 6, 0.20, seed=11))
    add("SmallWorld/SF", "Barabasi-Albert (n=100, m=2)", nx.barabasi_albert_graph(100, 2, seed=12))
    add("SmallWorld/SF", "Barabasi-Albert (n=100, m=5)", nx.barabasi_albert_graph(100, 5, seed=13))
    add("SmallWorld/SF", "Holme-Kim (n=100, m=3, p=0.8)", nx.powerlaw_cluster_graph(100, 3, 0.8, seed=14))
    add("SmallWorld/SF", "Hyperbolic random (n=100)", make_hyperbolic_like(100, rng))
    add("SmallWorld/SF", "Kronecker / R-MAT (n=128)", make_kronecker_rmat(7, rng))

    # 3. Community structure
    add("Community", "SBM 2-block (n=100)", nx.stochastic_block_model([50, 50], [[0.3, 0.01], [0.01, 0.3]], seed=15))
    add("Community", "SBM 4-block (n=120)", nx.stochastic_block_model([30]*4, 0.01*np.ones((4,4)) + 0.39*np.eye(4), seed=16))
    add("Community", "Degree-corrected SBM (n=100)", make_dcsbm(50, 0.25, 0.01, rng))
    add("Community", "Ring of cliques (10 x K10)", nx.ring_of_cliques(10, 10))
    add("Community", "Connected caveman (10 x K10)", nx.connected_caveman_graph(10, 10))
    add("Community", "Relaxed caveman (10 x K10, p=0.1)", nx.relaxed_caveman_graph(10, 10, 0.1, seed=17))

    # 4. Road & infrastructure-like
    add("Road/Planar", "2D Grid (10x10)", nx.convert_node_labels_to_integers(nx.grid_2d_graph(10, 10)))
    add("Road/Planar", "2D Grid rectangular (25x4)", nx.convert_node_labels_to_integers(nx.grid_2d_graph(25, 4)))
    add("Road/Planar", "3D Grid (5x5x4)", nx.convert_node_labels_to_integers(nx.grid_graph(dim=(5, 5, 4))))
    add("Road/Planar", "Percolated 2D Grid (12x12, p=0.7)", make_percolated_grid(12, 0.7, rng))
    add("Road/Planar", "Triangular lattice (8x8)", nx.convert_node_labels_to_integers(nx.triangular_lattice_graph(8, 8)))
    add("Road/Planar", "Hexagonal lattice (6x6)", nx.convert_node_labels_to_integers(nx.hexagonal_lattice_graph(6, 6)))
    G_del, _ = make_delaunay(100, rng)
    add("Road/Planar", "Delaunay triangulation (n=100)", G_del)
    add("Road/Planar", "Gabriel graph (n=100)", make_gabriel(100, rng))
    add("Road/Planar", "Relative Neighborhood (n=100)", make_rng_graph(100, rng))
    add("Road/Planar", "Random k-NN undirected (n=100, k=6)", make_knn_undirected(100, 6, rng))

    # 5. Trees & extreme depth/degree
    add("Trees", "Random labeled tree Prufer (n=100)", nx.random_labeled_tree(100, seed=18))
    add("Trees", "Random recursive tree (n=100)", make_random_recursive_tree(100, rng))
    add("Trees", "Path P_80 (even)", nx.path_graph(80))
    add("Trees", "Path P_81 (odd - zero entry!)", nx.path_graph(81))
    add("Trees", "Star S_50 (center=0)", nx.star_graph(50))
    add("Trees", "Caterpillar (20 spine x 4 legs)", make_caterpillar(20, 4))
    add("Trees", "Complete binary tree (h=6, n=127)", nx.balanced_tree(2, 6))
    add("Trees", "Spider 3 arms x 10 (symmetric!)", make_spider(3, 10))
    add("Trees", "Spider 4 arms x 10 (symmetric!)", make_spider(4, 10))
    add("Trees", "Spider 5 arms x 10 (symmetric!)", make_spider(5, 10))

    # 6. Dense & structured
    add("Dense/Struct", "Complete K_30", nx.complete_graph(30))
    add("Dense/Struct", "Complete bipartite K_15,15", nx.complete_bipartite_graph(15, 15))
    add("Dense/Struct", "Complete bipartite K_5,45 (skew)", nx.complete_bipartite_graph(5, 45))
    add("Dense/Struct", "Turan graph T(60, 3)", nx.turan_graph(60, 3))
    add("Dense/Struct", "Random bipartite (50+50, p=0.15)", nx.bipartite.random_graph(50, 50, 0.15, seed=19))
    add("Dense/Struct", "Hypercube Q_6 (n=64)", nx.convert_node_labels_to_integers(nx.hypercube_graph(6)))
    add("Dense/Struct", "Circulant C(60, [1,2,7])", nx.circulant_graph(60, [1, 2, 7]))
    add("Dense/Struct", "Paley graph (q=41)", make_paley(41))
    add("Dense/Struct", "Interval / chordal (n=80)", make_interval_graph(80, rng))
    add("Dense/Struct", "Threshold graph (n=80)", make_threshold_graph(80, rng))
    add("Dense/Struct", "Cograph (n=64)", nx.random_cograph(6, seed=20))
    add("Dense/Struct", "Petersen graph (n=10)", nx.petersen_graph())
    add("Dense/Struct", "Lollipop (20, 40)", nx.lollipop_graph(20, 40))
    add("Dense/Struct", "Barbell (20, 10)", nx.barbell_graph(20, 10))
    add("Dense/Struct", "Barbell (20, 11) (odd bridge!)", nx.barbell_graph(20, 11))

    # 7. Classic small real-world graphs (NetworkX built-ins)
    add("ClassicReal", "Zachary karate club (n=34)", nx.karate_club_graph())
    add("ClassicReal", "Les Miserables (n=77)", nx.les_miserables_graph())
    add("ClassicReal", "Florentine families (n=15)", nx.florentine_families_graph())
    add("ClassicReal", "Davis Southern women (n=32)", nx.davis_southern_women_graph())
    add("ClassicReal", "Krackhardt kite (n=10)", nx.krackhardt_kite_graph())

    return catalog


def check_connected_sides(G, labels):
    """Return (both_nonempty, n_comp_0, n_comp_1, connected_both)."""
    s0 = np.flatnonzero(labels == 0)
    s1 = np.flatnonzero(labels == 1)
    if len(s0) == 0 or len(s1) == 0:
        return False, int(len(s0) > 0), int(len(s1) > 0), False
    c0 = nx.number_connected_components(G.subgraph(s0))
    c1 = nx.number_connected_components(G.subgraph(s1))
    return True, c0, c1, (c0 == 1 and c1 == 1)


def run_catalog_invariant_tests():
    print("\n" + "=" * 78)
    print("SECTION 2: MATHEMATICAL IDENTITIES & CONNECTED PARTITIONS (60+ GRAPHS)")
    print("=" * 78)
    rng = np.random.default_rng(123)
    catalog = build_catalog_graphs(rng)
    rows = []
    amhm_rows = []

    for cat, name, A in catalog:
        q = resistance(A)
        emb = embeddings(q)
        n = q["n"]
        d, delta = q["d"], q["delta"]
        P = np.eye(n) - np.ones((n, n)) / n

        # Algebraic identities
        res_R1 = float(np.max(np.abs(q["RL"] @ np.ones(n))))
        rl_eigs = np.linalg.eigvalsh(q["RL"])
        min_eig_RL = float(rl_eigs[0])
        top_eig_gap = float(rl_eigs[-1] - rl_eigs[-2])  # detects multiplicity!
        res_trans = float(np.max(np.abs((q["t"] - q["t"].mean()) - n * delta)))
        res_thm24 = float(np.max(np.abs(q["RL"] - (2 * q["Lp"] + 2 * n * d.mean() * P + n * P @ np.diag(delta) @ P))))

        w = emb["R"] / np.linalg.norm(emb["R"])
        dg = diagnostics(q, emb)
        rho = float(rl_eigs[-1])
        res_thm216 = float(abs(rho - (2 * n * d.mean() + dg["smooth_term"] + dg["dev_term"])))
        caps_ok = (dg["smooth_term"] <= dg["smooth_cap"] + 1e-7) and (dg["dev_term"] <= dg["dev_cap"] + 1e-7)

        # Cut identities (Thm 3.4 & Thm 3.7)
        side = np.zeros(n, dtype=bool)
        side[: n // 2] = True
        rescut = q["R"][side][:, ~side].sum()
        if n % 2 == 0:
            x34 = np.where(side, 1.0, -1.0)
            res_thm34 = float(abs(x34 @ q["RL"] @ x34 - 4 * rescut))
        else:
            res_thm34 = 0.0
        tA, tB = q["t"][side].sum(), q["t"][~side].sum()
        x37 = np.where(side, 1.0 / tA, -1.0 / tB)
        res_thm37 = float(abs((x37 @ q["RL"] @ x37) / (x37 @ (q["t"] * x37)) - rescut * (1.0 / tA + 1.0 / tB)))

        # Connected partition check for all 4 methods
        G = nx.from_numpy_array(A)
        conn_info = {}
        rsym_max_comps = 1
        for m in METHODS:
            v = emb[m]
            labels = sign_split(v)
            _, c0, c1, ok = check_connected_sides(G, labels)
            labels_flip = sign_split(-v)
            _, c0f, c1f, ok_flip = check_connected_sides(G, labels_flip)
            n_zeros = int(np.sum(np.abs(v) < 1e-10 * max(float(np.max(np.abs(v))), 1.0)))
            conn_info[f"conn_{m}"] = ok
            conn_info[f"conn_flip_{m}"] = ok_flip
            conn_info[f"comps_{m}"] = f"{c0}/{c1}"
            conn_info[f"small_{m}"] = int(min(labels.sum(), n - labels.sum()))
            if m == "R":
                conn_info["R_zeros"] = n_zeros
            if m == "Rsym":
                rsym_max_comps = max(c0, c1)

        t_vec = q["t"]
        x_r = emb["Rsym"]
        corr_t = 0.0 if (np.std(t_vec) < 1e-12 * np.mean(t_vec) or np.std(x_r) < 1e-12) else float(abs(np.corrcoef(x_r, t_vec)[0, 1]))
        amhm_rows.append(dict(
            category=cat, name=name, n=n,
            am_hm=dg["am_hm_excess"],
            norm_smooth=dg["norm_smooth_cap"],
            norm_ratio=dg["norm_ratio"],
            corr_inv_t=dg["corr_inv_t"],
            corr_t=corr_t,
            rsym_max_comps=rsym_max_comps,
        ))

        rows.append(dict(
            category=cat, name=name, n=n,
            res_R1=res_R1, min_eig_RL=min_eig_RL, res_trans=res_trans,
            res_thm24=res_thm24, res_thm216=res_thm216,
            res_thm34=res_thm34, res_thm37=res_thm37,
            caps_ok=caps_ok, top_eig_gap=top_eig_gap,
            ratio=dg["dev_cap"] / dg["smooth_cap"],
            overlap=dg["overlap"], top_weight=dg["top_weight"],
            **conn_info,
        ))

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "catalog_invariants.csv", index=False)
    pd.DataFrame(amhm_rows).to_csv(OUT / "catalog_rsym_amhm.csv", index=False)

    print(f"  Tested {len(df)} graphs across {df['category'].nunique()} categories.")
    print(f"  Max residuals:")
    for col in ["res_R1", "res_trans", "res_thm24", "res_thm216", "res_thm34", "res_thm37"]:
        print(f"    {col:12s}: max = {df[col].max():.3e}  (worst: {df.loc[df[col].idxmax(), 'name']})")
    print(f"  Min eig(RL): {df['min_eig_RL'].min():.3e}")
    print(f"  Caps respected on all graphs: {df['caps_ok'].all()}")

    print("\n  Connected-partition theorem check (sign_split(v) = (v >= 0)):")
    for m in METHODS:
        n_fail = int((~df[f"conn_{m}"]).sum())
        n_fail_flip = int((~df[f"conn_flip_{m}"]).sum())
        print(f"    Method {m:4s}: {len(df) - n_fail}/{len(df)} connected  (flipped sign -v: {len(df) - n_fail_flip}/{len(df)})")

    bad_R = df[(~df["conn_R"]) | (~df["conn_flip_R"])]
    if len(bad_R) > 0:
        print("\n  *** DISCONNECTED sign_split(R) or sign_split(-R) CASES FOUND ***")
        for _, r in bad_R.iterrows():
            print(f"    - {r['name']:36s} | comps(R)={r['comps_R']} | conn(R)={r['conn_R']} | "
                  f"conn(-R)={r['conn_flip_R']} | zeros={r['R_zeros']} | eig_gap={r['top_eig_gap']:.2e} | small_R={r['small_R']}")

    return df


# ---------------------------------------------------------------------------
# 3. Scaling / Performance Benchmark
# ---------------------------------------------------------------------------

def run_scaling_benchmark():
    print("\n" + "=" * 78)
    print("SECTION 3: SCALING & MEMORY BENCHMARK")
    print("=" * 78)
    rows = []
    for n in [50, 100, 200, 500, 1000, 1500, 2000]:
        G = nx.barabasi_albert_graph(n, 3, seed=42)
        A = nx.to_numpy_array(G)

        tracemalloc.start()
        t0 = time.perf_counter()
        q = resistance(A)
        t1 = time.perf_counter()
        _ = embeddings(q)
        t2 = time.perf_counter()
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        row = dict(
            n=n,
            t_resistance_s=t1 - t0,
            t_embeddings_s=t2 - t1,
            t_total_s=t2 - t0,
            peak_mem_mb=peak / (1024 * 1024),
        )
        rows.append(row)
        print(f"  n={n:4d} | resistance: {row['t_resistance_s']:6.3f}s | embeddings: {row['t_embeddings_s']:6.3f}s "
              f"| total: {row['t_total_s']:6.3f}s | peak_mem: {row['peak_mem_mb']:6.1f} MB")

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "scaling_benchmark.csv", index=False)
    return df


if __name__ == "__main__":
    run_adversarial_tests()
    run_catalog_invariant_tests()
    run_scaling_benchmark()
