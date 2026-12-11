"""Graph generators for Project 2. Every generator returns (A, y):
A is the adjacency matrix and y the true community label (0 or 1) of each vertex.
"""
import numpy as np
import networkx as nx


def is_connected(A):
    return nx.is_connected(nx.from_numpy_array(A))


def two_blocks(half, p_in, p_out, rng, cross=None):
    """Two communities of `half` vertices each.

    Edges inside a community appear with probability p_in.
    Edges between communities appear with probability p_out, or, if `cross` is given,
    exactly `cross` between-community edges are placed at random.
    A disconnected sample is redrawn, because effective resistance needs a connected graph.
    """
    n = 2 * half
    y = np.repeat([0, 1], half)
    same = y[:, None] == y[None, :]
    for _ in range(10_000):
        P = np.where(same, p_in, 0.0 if cross is not None else p_out)
        upper = np.triu(rng.random((n, n)) < P, k=1)
        A = (upper | upper.T).astype(float)
        if cross is not None:
            A = add_cross_edges(A, y, cross, rng)
        if is_connected(A):
            return A, y
    raise RuntimeError("could not draw a connected graph")


def add_cross_edges(A, y, k, rng):
    """Add k new edges between the two communities (pairs that are not already joined)."""
    A = A.copy()
    left, right = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
    added = 0
    while added < k:
        i, j = rng.choice(left), rng.choice(right)
        if A[i, j] == 0:
            A[i, j] = A[j, i] = 1.0
            added += 1
    return A


def add_tail(A, y, length, rng):
    """Attach a path of `length` new vertices to one random vertex. The tail gets that vertex's label."""
    if length == 0:
        return A, y
    n = len(A)
    start = int(rng.integers(n))
    B = np.zeros((n + length, n + length))
    B[:n, :n] = A
    prev = start
    for new in range(n, n + length):
        B[prev, new] = B[new, prev] = 1.0
        prev = new
    return B, np.concatenate([y, np.full(length, y[start])])


# ---- small named graphs used in the checks -------------------------------------------------

def from_edges(n, edges):
    A = np.zeros((n, n))
    for i, j in edges:
        A[i, j] = A[j, i] = 1.0
    return A


def bowtie():
    """Two triangles {0,1,2} and {3,4,5} joined by the edge 2-3."""
    A = from_edges(6, [(0, 1), (0, 2), (1, 2), (2, 3), (3, 4), (3, 5), (4, 5)])
    return A, np.array([0, 0, 0, 1, 1, 1])


def cliques_with_tail():
    """Two 4-cliques {0..3} and {4..7} joined by the edge 3-4, plus the tail 7-8-9."""
    K = [(i, j) for i in range(4) for j in range(i + 1, 4)]
    edges = K + [(i + 4, j + 4) for i, j in K] + [(3, 4), (7, 8), (8, 9)]
    return from_edges(10, edges), np.array([0, 0, 0, 0, 1, 1, 1, 1, 1, 1])


# ---- real data (E5) ------------------------------------------------------------------------

def karate():
    """Zachary's karate club: 34 members, 78 friendships, split into two known factions."""
    G = nx.karate_club_graph()
    y = np.array([int(G.nodes[v]["club"] == "Officer") for v in G])
    return nx.to_numpy_array(G, weight=None), y


def knn_graph(X, k=30):
    """Weighted k-nearest-neighbour graph with Gaussian weights, as in Section 3.3 of the paper.

    i and j are joined if either is among the other's k nearest neighbours, with weight
    exp(-dist^2 / (2 sigma^2)). k = 30 and sigma = median neighbour distance are the values
    used in the authors' public code.
    """
    from sklearn.neighbors import kneighbors_graph
    D = kneighbors_graph(X, n_neighbors=k, mode="distance", include_self=False).toarray()
    D = np.maximum(D, D.T)
    sigma = np.median(D[D > 0])
    return np.where(D > 0, np.exp(-D**2 / (2 * sigma**2)), 0.0)


def two_class_data(name, classes):
    """Two classes of a scikit-learn dataset ('iris', 'wine' or 'digits'), features standardised."""
    from sklearn import datasets
    from sklearn.preprocessing import StandardScaler
    data = getattr(datasets, "load_" + name)()
    keep = np.isin(data.target, classes)
    X = StandardScaler().fit_transform(data.data[keep])
    return X, (data.target[keep] == classes[1]).astype(int)
