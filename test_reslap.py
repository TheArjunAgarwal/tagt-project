"""E0: checks of the code against hand calculations and against the paper's identities.

Run:  python test_reslap.py
Each check prints one line; the script stops with an error if any check fails.
"""
import numpy as np
import networkx as nx
from scipy.linalg import eigh
from sklearn.metrics import adjusted_rand_score
from reslap import resistance, embeddings, sign_split, diagnostics, kmeans2_1d, best_sweep_ari
from graphs import two_blocks, add_tail, bowtie, cliques_with_tail, from_edges

rng = np.random.default_rng(0)
close = lambda a, b: np.allclose(a, b, atol=1e-8)


def check(name, ok):
    assert ok, f"FAILED: {name}"
    print("ok  ", name)


def random_connected(n=30, p=0.2):
    while True:
        G = nx.gnp_random_graph(n, p, seed=int(rng.integers(1e9)))
        if nx.is_connected(G):
            return nx.to_numpy_array(G)


# 1. Hand calculation on the path with 3 vertices.
q = resistance(from_edges(3, [(0, 1), (1, 2)]))
check("P3: resistance matrix is [[0,1,2],[1,0,1],[2,1,0]]", close(q["R"], [[0, 1, 2], [1, 0, 1], [2, 1, 0]]))
check("P3: resistance Laplacian has eigenvalues 0, 3, 5", close(np.linalg.eigvalsh(q["RL"]), [0, 3, 5]))

# 2. On a tree, effective resistance equals path length.
T = nx.random_labeled_tree(25, seed=1)
dist = np.array([[nx.shortest_path_length(T, i, j) for j in range(25)] for i in range(25)])
check("tree: effective resistance = distance", close(resistance(nx.to_numpy_array(T))["R"], dist))

# 3-6. The paper's identities on a random connected graph.
A = random_connected()
q = resistance(A)
n, d, delta = q["n"], q["d"], q["delta"]
P = np.eye(n) - np.ones((n, n)) / n
check("R1 = 0 and R is positive semidefinite",
      close(q["RL"] @ np.ones(n), 0) and np.linalg.eigvalsh(q["RL"]).min() > -1e-8)
check("transmission identity  t_i - t_bar = n delta_i  (Section 2.1)",
      close(q["t"] - q["t"].mean(), n * delta))
check("Theorem 2.4:  R = 2 L^+ + 2 n d_bar P + n P Delta P",
      close(q["RL"], 2 * q["Lp"] + 2 * n * d.mean() * P + n * P @ np.diag(delta) @ P))

emb = embeddings(q)
w = emb["R"] / np.linalg.norm(emb["R"])
dg = diagnostics(q, w)
rho = np.linalg.eigvalsh(q["RL"])[-1]
check("Theorems 2.14/2.16:  rho = 2 n d_bar + smoothness term + deviation term",
      close(rho, 2 * n * d.mean() + dg["smooth_term"] + dg["dev_term"]))
check("each term is below its cap:  smoothness <= 2/lambda_2,  deviation <= n delta_max",
      dg["smooth_term"] <= dg["smooth_cap"] + 1e-9 and dg["dev_term"] <= dg["dev_cap"] + 1e-9)

# 7. The cut identities used in the proofs of Theorems 3.4 and 3.7.
side = rng.permutation(np.repeat([True, False], n // 2))
rescut = q["R"][side][:, ~side].sum()
x = np.where(side, 1.0, -1.0)
check("Theorem 3.4 (proof):  x^T R x = 4 ResCut  for a balanced +-1 vector", close(x @ q["RL"] @ x, 4 * rescut))

side = rng.random(n) < 0.3
rescut = q["R"][side][:, ~side].sum()
tA, tB = q["t"][side].sum(), q["t"][~side].sum()
x = np.where(side, 1 / tA, -1 / tB)
check("Theorem 3.7 (proof):  x^T R x / x^T T x = NRC(A,B)",
      close((x @ q["RL"] @ x) / (x @ (q["t"] * x)), rescut * (1 / tA + 1 / tB)))

# 8. Cycle and complete graph: all deviations vanish, so R and L share eigenvectors on 1-perp.
for name, G in [("cycle C8", nx.cycle_graph(8)), ("complete K6", nx.complete_graph(6))]:
    q = resistance(nx.to_numpy_array(G))
    w = embeddings(q)["R"]
    check(f"{name}: deviations are 0 and the top vector of R is a Fiedler vector of L",
          close(q["delta"], 0) and close(q["L"] @ w, q["lam"][1] * w))

# 9. Connected partition theorem (Gupta, Lather, Balaji; quoted in the paper's introduction).
ok = True
for _ in range(30):
    A = random_connected()
    labels = sign_split(embeddings(resistance(A))["R"])
    G = nx.from_numpy_array(A)
    ok &= all(nx.is_connected(G.subgraph(np.flatnonzero(labels == s))) for s in (0, 1))
check("sign partition of the top vector of R has connected sides (30 random graphs)", ok)

# 10. A leaf is remote: if leaf v hangs off u, then t_v = t_u + n - 2 (resistors in series).
A, y = two_blocks(20, 0.4, 0.05, rng)
A, y = add_tail(A, y, 1, rng)
q = resistance(A)
leaf = len(A) - 1
u = int(np.flatnonzero(A[leaf])[0])
check("leaf identity:  t_leaf = t_neighbour + n - 2", close(q["t"][leaf], q["t"][u] + q["n"] - 2))

# 11. The two worked examples from the study notes.
same = lambda lab, ref: np.array_equal(lab, ref) or np.array_equal(1 - lab, ref)

A, y = bowtie()
emb = embeddings(resistance(A))
check("bowtie: all four methods give the two triangles", all(same(sign_split(emb[m]), y) for m in emb))

A, y = cliques_with_tail()
emb = embeddings(resistance(A))
tail_cut = np.array([0] * 8 + [1, 1])
check("two K4 + tail: L and Rsym find the cliques, R cuts off the tail",
      same(sign_split(emb["L"]), y) and same(sign_split(emb["Rsym"]), y) and same(sign_split(emb["R"]), tail_cut))

# 12. Exact Rank-2 (R0, T) generalized eigenvalue identity for Rsym.
A_asym = random_connected()
q_asym = resistance(A_asym)
emb_asym = embeddings(q_asym)
t = q_asym["t"]
T = np.diag(t)
R0 = q_asym["RL"] - 2.0 * q_asym["Lp"]
x_star = 1.0 / t - 1.0 / t.mean()
am_hm = float(t.mean() / (q_asym["n"] / np.sum(1.0 / t)))
lhs = R0 @ x_star
rhs = am_hm * (T @ x_star)
check("rank-2 (R0, T) identity: R0 (1/t - 1/t_bar) = (AM/HM) T (1/t - 1/t_bar)",
      np.allclose(lhs, rhs, atol=1e-10))
mu_r0, _ = eigh(R0, T)
# Largest generalized eig is AM/HM, middle (n-2) are 1.0, smallest (trivial null) is 0.0
check("rank-2 (R0, T) spectrum is {0, 1^(n-2), AM(t)/HM(t)}",
      np.isclose(mu_r0[0], 0.0, atol=1e-10)
      and np.allclose(mu_r0[1:-1], 1.0, atol=1e-10)
      and np.isclose(mu_r0[-1], am_hm, atol=1e-10))
dg_full = diagnostics(q_asym, emb_asym)
check("diagnostics exposes normalized AM/HM excess and |corr(x_Rsym, 1/t)|",
      np.isclose(dg_full["am_hm_excess"], am_hm - 1.0, atol=1e-12)
      and 0.0 <= dg_full["corr_inv_t"] <= 1.0 + 1e-12)

# 13. Input validation, self-loop invariance, and scale invariance.
def raises_value_error(fn):
    try:
        fn()
        return False
    except ValueError:
        return True

A_bad_asym = np.array([[0.0, 1.0, 0.0], [2.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
A_bad_neg = np.array([[0.0, 1.0, -0.5], [1.0, 0.0, 1.0], [-0.5, 1.0, 0.0]])
A_disc = np.block([[np.ones((2, 2)) - np.eye(2), np.zeros((2, 2))],
                   [np.zeros((2, 2)), np.ones((2, 2)) - np.eye(2)]])
check("input validation rejects n<2, asymmetric, negative, and disconnected graphs",
      raises_value_error(lambda: resistance(np.zeros((1, 1))))
      and raises_value_error(lambda: resistance(A_bad_asym))
      and raises_value_error(lambda: resistance(A_bad_neg))
      and raises_value_error(lambda: resistance(A_disc)))

A_kar = nx.to_numpy_array(nx.karate_club_graph())
A_kar_loop = A_kar.copy()
A_kar_loop[0, 0] = 100.0
emb_clean = embeddings(resistance(A_kar))
emb_loop = embeddings(resistance(A_kar_loop))
check("self-loop invariance: Lsym and all embeddings ignore self-loops",
      all(np.allclose(np.abs(emb_clean[m]), np.abs(emb_loop[m]), atol=1e-10) for m in emb_clean))

emb_tiny = embeddings(resistance(1e-12 * A_kar))
emb_huge = embeddings(resistance(1e6 * A_kar))
check("scale invariance across 1e-12 .. 1e6",
      all(same(sign_split(emb_tiny[m]), sign_split(emb_huge[m])) for m in emb_clean))

# 14. Zero-entry & sign-flip invariance (odd paths, spiders, Davis Southern Women).
p9 = nx.to_numpy_array(nx.path_graph(9))
dsw = nx.to_numpy_array(nx.davis_southern_women_graph())
spider3 = np.zeros((31, 31))
for arm in range(3):
    prev = 0
    for step in range(10):
        node = 1 + arm * 10 + step
        spider3[prev, node] = spider3[node, prev] = 1.0
        prev = node

ok_zero = True
for G_arr in (p9, dsw, spider3):
    e_g = embeddings(resistance(G_arr))
    G_nx = nx.from_numpy_array(G_arr)
    for m in e_g:
        s1 = sign_split(e_g[m])
        s2 = sign_split(-e_g[m])
        ok_zero &= (adjusted_rand_score(s1, s2) == 1.0)
        if m == "R":
            ok_zero &= all(nx.is_connected(G_nx.subgraph(np.flatnonzero(s1 == c))) for c in (0, 1))
check("zero-snapped sign_split is sign-flip invariant and connected for R (P9, Spider, Davis)", ok_zero)

# 15. Exact 1D 2-means check.
v_bimodal = np.array([-3.0, -2.9, -2.8, 0.9, 1.0, 1.1])
check("kmeans2_1d recovers planted 1D split exactly",
      same(kmeans2_1d(v_bimodal), np.array([0, 0, 0, 1, 1, 1]))
      and best_sweep_ari(np.array([0, 0, 0, 1, 1, 1]), v_bimodal) == 1.0)

print("\nAll checks passed.")
