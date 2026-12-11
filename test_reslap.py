"""E0: checks of the code against hand calculations and against the paper's identities.

Run:  python test_reslap.py
Each check prints one line; the script stops with an error if any check fails.
"""
import numpy as np
import networkx as nx
from reslap import resistance, embeddings, sign_split, diagnostics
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

print("\nAll checks passed.")
