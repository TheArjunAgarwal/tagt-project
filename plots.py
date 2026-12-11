"""Plotting helpers for the report. Build_report.py calls these from short notebook cells.

Conventions used in every figure
- Methods have fixed colours/markers (STYLE).
- In node-link diagrams the FILL of a vertex is the side chosen by the method
  (white / dark), and its SHAPE is the true community (circle / square).
  So a correct partition shows all circles one colour and all squares the other.
"""
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt

from reslap import resistance, embeddings, sign_split, kmeans2_1d, METHODS

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SIDE = ["#ffffff", "#2b2b2b"]           # fill colours for the two sides of a partition
CLASS = ["#4c78a8", "#e45756"]          # true community A / B in scatter plots (circle / square)
STYLE = {   # method: (colour, marker, line style, marker size, legend label)
    "L":    ("#257de0", "o", "-",  9, "L: Laplacian (Fiedler)"),
    "Lsym": ("#f47230", "s", "--", 8, "Lsym: normalized Laplacian"),
    "R":    ("#00a383", "^", "-",  8, "R: resistance Laplacian"),
    "Rsym": ("#d99400", "D", "--", 6, "Rsym: normalized resistance"),
}
DEG_STYLE = ("#8a8a8a", "x", ":", 7, "degree only (no spectrum)")

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 180, "font.size": 10, "text.color": INK,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 10.5,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False,
})


# ---------------------------------------------------------------- node-link diagrams

def layout(A, seed=1, k=None):
    G = nx.from_numpy_array(A)
    if len(A) <= 40:
        return G, nx.kamada_kawai_layout(G, weight=None)
    return G, nx.spring_layout(G, seed=seed, k=k, iterations=200)


def draw_partition(ax, A, labels, y, pos=None, title="", node_size=60, labels_on=False, edge_alpha=0.25):
    """Fill = side of the partition, shape = true community (circle = 0, square = 1)."""
    G = nx.from_numpy_array(A)
    if pos is None:
        _, pos = layout(A)
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color=AXIS, alpha=edge_alpha + 0.35 if len(A) < 30 else edge_alpha,
                           width=1.6 if len(A) < 30 else 0.6)
    for cls, shape in [(0, "o"), (1, "s")]:
        nodes = [v for v in G if y[v] == cls]
        size = node_size if np.isscalar(node_size) else [node_size[v] for v in nodes]
        nx.draw_networkx_nodes(G, pos, nodelist=nodes, ax=ax, node_shape=shape, node_size=size,
                               node_color=[SIDE[labels[v]] for v in nodes], edgecolors=INK, linewidths=1.0)
    if labels_on:
        nx.draw_networkx_labels(G, pos, ax=ax, font_size=8,
                                font_color={v: (INK if labels[v] == 0 else "white") for v in G})
    ax.set_title(title)
    ax.set_axis_off()


def method_row(axes, A, y, pos, methods=METHODS, rounding="sign", node_size=60, labels_on=False):
    """One node-link panel per method, all with the same layout."""
    q = resistance(A)
    emb = embeddings(q)
    from sklearn.metrics import adjusted_rand_score
    for ax, m in zip(axes, methods):
        lab = sign_split(emb[m]) if rounding == "sign" else kmeans2_1d(emb[m])
        if lab[0] == 1:                      # cosmetic: vertex 0's side is always white
            lab = 1 - lab
        a = adjusted_rand_score(y, lab)
        small = int(min(lab.sum(), len(lab) - lab.sum()))
        draw_partition(ax, A, lab, y, pos, title=f"{m}   ARI {a:.2f}, smaller side {small}",
                       node_size=node_size, labels_on=labels_on)
    return emb, q


def sorted_vector(ax, v, y, title="", colour=INK):
    """Entries of an eigenvector sorted increasingly; marker = true community."""
    v = np.asarray(v) / np.linalg.norm(v)
    if np.sum(v > 0) < np.sum(v < 0):
        v = -v
    order = np.argsort(v)
    xs = np.arange(len(v))
    for cls, mk in [(0, "o"), (1, "s")]:
        sel = y[order] == cls
        ax.scatter(xs[sel], v[order][sel], marker=mk, s=14, facecolor=CLASS[cls], edgecolor="white",
                   linewidth=0.3, label=["true community A", "true community B"][cls])
    ax.axhline(0, color=colour, lw=1, ls="--")
    ax.set_xlabel("vertices, sorted by their entry")
    ax.set_ylabel("entry of unit vector")
    ax.set_title(title)


# ---------------------------------------------------------------- curves from CSVs

def ari_curves(ax, df, knob, xlabel, col="ari", logx=False, methods=METHODS, with_deg=False, legend=False):
    """Mean score of each method against the knob; band = +- one standard error."""
    g = df.groupby(knob)
    for m in methods:
        colour, marker, ls, ms, label = STYLE[m]
        mean, se = g[f"{col}_{m}"].mean(), g[f"{col}_{m}"].sem()
        ax.fill_between(mean.index, mean - se, mean + se, color=colour, alpha=0.15, lw=0)
        ax.plot(mean.index, mean, color=colour, marker=marker, ls=ls, lw=1.8, ms=ms,
                markeredgecolor="white", markeredgewidth=0.8, label=label)
    if with_deg and "km_ari_deg" in df:
        colour, marker, ls, ms, label = DEG_STYLE
        mean = g["km_ari_deg"].mean()
        ax.plot(mean.index, mean, color=colour, marker=marker, ls=ls, lw=1.5, ms=ms, label=label)
    if logx:
        ax.set_xscale("log")
    ax.set_ylim(-0.08, 1.08)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("mean ARI" + (" (sign split)" if col == "ari" else " (1D 2-means)" if col == "km_ari" else ""))
    if legend:
        ax.legend(loc="best", fontsize=8)


def caps_curves(ax, df, knob, xlabel, logx=False):
    """Median smoothness cap 2/lambda_2 and deviation cap n*delta_max against the knob."""
    g = df.groupby(knob)
    s, d = g["smooth_cap"].median(), g["dev_cap"].median()
    ax.plot(s.index, s, color=INK, lw=1.8, marker="o", ms=4, label="smoothness cap 2/λ₂")
    ax.plot(d.index, d, color=INK, lw=1.8, marker="o", ms=4, ls=":", markerfacecolor="white",
            label="deviation cap n·δmax")
    if logx:
        ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("median (log scale)")
    ax.legend(loc="best", fontsize=8)


def method_legend(fig, methods=METHODS, with_deg=False, ncol=5, y=1.0):
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=STYLE[m][0], marker=STYLE[m][1], ls=STYLE[m][2], lw=1.8,
                      ms=STYLE[m][3], markeredgecolor="white", label=STYLE[m][4]) for m in methods]
    if with_deg:
        c, mk, ls, ms, lab = DEG_STYLE
        handles.append(Line2D([], [], color=c, marker=mk, ls=ls, lw=1.5, ms=ms, label=lab))
    fig.legend(handles=handles, loc="upper center", ncol=ncol, fontsize=8.5, bbox_to_anchor=(0.5, y))


def shape_legend(fig, y=0.0):
    from matplotlib.lines import Line2D
    handles = [
        Line2D([], [], marker="o", ls="", mfc="white", mec=INK, ms=7, label="true community A (circle)"),
        Line2D([], [], marker="s", ls="", mfc="white", mec=INK, ms=7, label="true community B (square)"),
        Line2D([], [], marker="o", ls="", mfc="white", mec=INK, ms=7, label="white fill = one side of the split"),
        Line2D([], [], marker="o", ls="", mfc=SIDE[1], mec=INK, ms=7, label="dark fill = other side"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=8.5, bbox_to_anchor=(0.5, y))


# ================================================================ report figures
# Each function draws one numbered figure of the report and saves it to figures/.

FIG = "figures"


def _save(fig, name):
    fig.savefig(f"{FIG}/{name}.png", bbox_inches="tight")


def _vs_degree(ax, emb, q, y, title="Rsym entry against degree", logx=False):
    """Rsym entry of every vertex against its degree, oriented so central vertices are positive."""
    x = emb["Rsym"] / np.linalg.norm(emb["Rsym"])
    it = 1 / q["t"] - 1 / q["t"].mean()
    x = x * np.sign(x @ it)
    for c, mk in [(0, "o"), (1, "s")]:
        ax.scatter(q["deg"][y == c], x[y == c], marker=mk, s=16, c=CLASS[c], edgecolor="white", lw=0.3)
    if logx:
        ax.set_xscale("log")
    ax.axhline(0, color=INK, lw=1, ls="--")
    ax.set_xlabel("degree" + (" (log scale)" if logx else ""))
    ax.set_ylabel("Rsym entry")
    ax.set_title(title)


def fig_toy():
    from graphs import bowtie, cliques_with_tail
    fig, axes = plt.subplots(2, 4, figsize=(12, 5.6))
    A, y = bowtie()
    _, pos = layout(A)
    method_row(axes[0], A, y, pos, node_size=380, labels_on=True)
    A, y = cliques_with_tail()
    _, pos = layout(A)
    method_row(axes[1], A, y, pos, node_size=320, labels_on=True)
    fig.text(0.01, 0.97, "(a) Bowtie: two triangles joined by one edge", weight="bold")
    fig.text(0.01, 0.50, "(b) Two 4-cliques joined by one edge, plus a tail 7-8-9", weight="bold")
    shape_legend(fig, y=-0.01)
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    fig.subplots_adjust(hspace=0.35)
    _save(fig, "fig1_toy_examples")
    plt.show()


GROUPS = [
    "R works: all four methods agree",
    "Only R fails",
    "R and Rsym fail, Laplacian methods work",
    "Rsym beats Lsym (sign split)",
    "Hard for every method",
]


def screening_table(stress):
    """Mean sign-split ARI per family, plus the degree-only baseline, and a regime label by a fixed rule."""
    g = stress.groupby("family")
    t = g[[f"ari_{m}" for m in METHODS]].mean()
    t.columns = METHODS
    t["degree only"] = g["km_ari_deg"].mean()
    t["graphs"] = g.size()

    def regime(r):
        if max(r.L, r.Lsym) < 0.65:
            return GROUPS[4]
        if r.Rsym - r.Lsym > 0.05:
            return GROUPS[3]
        if r.R >= 0.75:
            return GROUPS[0]
        if r.Rsym >= r.Lsym - 0.10:
            return GROUPS[1]
        return GROUPS[2]

    t["regime"] = t.apply(regime, axis=1)
    t["order"] = t["regime"].map({k: i for i, k in enumerate(GROUPS)})
    return t.sort_values(["order", "R"], ascending=[True, False]).drop(columns="order")


def fig_screening(stress):
    from matplotlib.colors import LinearSegmentedColormap
    t = screening_table(stress)
    cols = METHODS + ["degree only"]
    M = t[cols].values
    cmap = LinearSegmentedColormap.from_list("ari", ["#b2182b", "#f7f7f7", "#2166ac"])
    fig, ax = plt.subplots(figsize=(8.6, 0.27 * len(t) + 1.6))
    ax.imshow(np.clip(M, -0.1, 1), cmap=cmap, vmin=-0.1, vmax=1.0, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7.5,
                    color="white" if M[i, j] > 0.75 or M[i, j] < 0.05 else INK)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, fontsize=9)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(t)))
    ax.set_yticklabels([f"{f}  ({n})" for f, n in zip(t.index, t["graphs"])], fontsize=8)
    ax.grid(False)
    ax.axvline(3.5, color="white", lw=4)
    reg = t["regime"].values
    for i in range(1, len(reg)):
        if reg[i] != reg[i - 1]:
            ax.axhline(i - 0.5, color=INK, lw=1.2)
    starts = [0] + [i for i in range(1, len(reg)) if reg[i] != reg[i - 1]]
    for s in starts:
        ax.annotate(reg[s], xy=(len(cols) - 0.45, s - 0.5), xycoords="data", fontsize=8.5,
                    weight="bold", va="top", ha="left", annotation_clip=False)
    ax.set_title("Mean ARI (sign split) per family; number of graphs in brackets", pad=28)
    for s in ["top", "right", "left", "bottom"]:
        ax.spines[s].set_visible(False)
    _save(fig, "fig2_screening")
    plt.show()
    return t


def fig_e1(e1, e1b):
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.9))
    ari_curves(axes[0], e1, "p_out", "p_out  (log scale)", logx=True)
    axes[0].set_title("E1: mean ARI")
    caps_curves(axes[1], e1, "p_out", "p_out  (log scale)", logx=True)
    axes[1].set_title("E1: the two caps of R")
    for ax, topo in zip(axes[2:], ["10-regular", "SBM (avg deg 10)"]):
        ari_curves(ax, e1b[e1b.topology == topo], "k_cross", "edges between the communities")
        ax.set_title(f"E1b: {'10-regular communities' if topo == '10-regular' else 'random communities, mean degree 10'}")
    method_legend(fig, y=1.08)
    fig.tight_layout()
    _save(fig, "fig3_separation_regularity")
    plt.show()


def fig_e2(e2):
    from graphs import two_blocks
    from reslap import resistance as res
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.9))
    ari_curves(axes[0], e2, "avg_degree", "average degree", logx=True)
    axes[0].set_title("E2: mean ARI")
    caps_curves(axes[1], e2, "avg_degree", "average degree", logx=True)
    axes[1].set_title("E2: the two caps of R")
    ax = axes[2]
    for c, col in [(6, "#d95f02"), (24, "#7570b3"), (96, "#1b9e77")]:
        p_in = c / (100 * 1.01)
        A, _ = two_blocks(100, p_in, 0.01 * p_in, np.random.default_rng(7))
        q = res(A)
        ax.scatter(q["deg"], q["delta"], s=10, color=col, alpha=0.7, label=f"average degree {c}")
    ax.axhline(0, color=INK, lw=1, ls="--")
    ax.set_xscale("log")
    ax.set_xlabel("degree of the vertex (log scale)")
    ax.set_ylabel("resistance deviation δ")
    ax.set_title("Low degree = remote")
    ax.legend(fontsize=8)
    method_legend(fig, y=1.08, ncol=4)
    fig.tight_layout()
    _save(fig, "fig4_density")
    plt.show()


def fig_e3(e3a, e3b):
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.9))
    e3a = e3a.assign(tl=e3a.tail_length.replace(0, 0.5))
    ari_curves(axes[0], e3a, "tl", "tail length (log scale; 0 drawn at 0.5)", logx=True)
    axes[0].set_title("E3a: one tail")
    ari_curves(axes[1], e3b, "extra_edges", "extra edges between the communities")
    axes[1].set_title("E3b: extra edges between the communities")
    caps_curves(axes[2], e3b, "extra_edges", "extra edges between the communities")
    axes[2].set_title("E3b: the two caps of R")
    method_legend(fig, y=1.08, ncol=4)
    fig.tight_layout()
    _save(fig, "fig5_unusual_edges")
    plt.show()


def _diagram_pair(cases, name, logx=False):
    """Two rows of (Lsym diagram, Rsym diagram, Rsym entry vs degree). cases = [(title, make), ...]."""
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 8.2), gridspec_kw=dict(width_ratios=[1, 1, 0.8]))
    for r, (title, make, size) in enumerate(cases):
        A, y = make()
        _, pos = layout(A, seed=4)
        emb, q = method_row(axes[r, :2], A, y, pos, methods=["Lsym", "Rsym"], node_size=size(A.sum(1)))
        _vs_degree(axes[r, 2], emb, q, y, logx=logx)
        fig.text(0.01, 0.985 if r == 0 else 0.5, title, weight="bold")
    shape_legend(fig, y=-0.01)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.subplots_adjust(hspace=0.3)
    _save(fig, name)
    plt.show()


def fig_e4_diagrams():
    from graphs import ba_two_blocks
    size = lambda deg: 6 + 3 * deg
    _diagram_pair([
        ("(a) 35 bridges between the hubs of the two communities",
         lambda: ba_two_blocks(100, 3, 35, "hubs", np.random.default_rng([41, 3, 0])), size),
        ("(b) 35 bridges between low-degree vertices",
         lambda: ba_two_blocks(100, 3, 35, "periphery", np.random.default_rng([42, 3, 0])), size),
    ], "fig6a_scale_free_diagrams", logx=True)


def fig_e4_curves(e4):
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.9))
    for ax, mode in zip(axes, ["hubs", "random", "periphery"]):
        ari_curves(ax, e4[e4.bridge_mode == mode], "k_cross", "number of bridges")
        ax.set_title({"hubs": "bridges between hubs", "random": "bridges at random",
                      "periphery": "bridges between low-degree vertices"}[mode])
    method_legend(fig, y=1.1, ncol=4)
    fig.tight_layout()
    _save(fig, "fig6b_scale_free_curves")
    plt.show()


def fig_e5_diagrams():
    from graphs import asymmetric_sbm
    size = lambda deg: 4 + 60 * deg / deg.max()
    _diagram_pair([
        ("(a) Unequal sizes: 70 + 10 vertices, p_in = 0.3, p_out = 0.05",
         lambda: asymmetric_sbm(70, 10, 0.3, 0.3, 0.05, np.random.default_rng(2)), size),
        ("(b) Core-periphery: core of 60 (p = 0.5), periphery of 140 (p = 0.05), p_out = 0.10",
         lambda: asymmetric_sbm(60, 140, 0.5, 0.05, 0.10, np.random.default_rng([52, 4, 0])), size),
    ], "fig7a_imbalance_diagrams")


def fig_e5_curves(e5):
    specs = [("size_imbalance", "size of the small community (of 200)"),
             ("core_periphery", "p_out (core-periphery)"),
             ("density_imbalance", "p_in of the sparse community")]
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.4))
    for j, (reg, xl) in enumerate(specs):
        d = e5[e5.regime == reg]
        for i, col in enumerate(["ari", "km_ari"]):
            ari_curves(axes[i, j], d, "param", xl, col=col, methods=["L", "Lsym", "Rsym"], with_deg=True)
        axes[0, j].set_title({"size_imbalance": "Unequal sizes (p_out = 0.05)", "core_periphery": "Core-periphery",
                              "density_imbalance": "Unequal density (p_out = 0.04)"}[reg] + ": sign split")
        axes[1, j].set_title("same, 1-D 2-means split")
    method_legend(fig, methods=["L", "Lsym", "Rsym"], with_deg=True, y=1.05, ncol=4)
    fig.tight_layout()
    fig.subplots_adjust(hspace=0.45)
    _save(fig, "fig7b_imbalance_curves")
    plt.show()


def fig_mechanisms(df):
    """All graphs: (left) ARI of R against the cap ratio rho; (right) |corr(Rsym, 1/t)| against nu."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    rho = df.dev_cap / df.smooth_cap
    ax = axes[0]
    ax.scatter(rho, df.ari_R, s=6, alpha=0.25, color=STYLE["R"][0], lw=0)
    bins = np.logspace(np.log10(rho.min()), np.log10(rho.max()), 25)
    b = pd.cut(rho, bins)
    med = df.ari_R.groupby(b, observed=True).mean()
    ax.plot([iv.mid for iv in med.index], med.values, color=INK, lw=2, label="mean in bin")
    ax.axvline(1, color=INK2, ls="--", lw=1)
    ax.set_xscale("log")
    ax.set_xlabel("cap ratio ρ = n·δmax / (2/λ₂)  (log scale)")
    ax.set_ylabel("ARI of R")
    ax.set_title("R: works when ρ < 1, fails when ρ > 3")
    ax.legend(fontsize=8)
    ax = axes[1]
    ax.scatter(rho, df.top_weight, s=6, alpha=0.25, color=STYLE["R"][0], lw=0)
    ax.axvline(1, color=INK2, ls="--", lw=1)
    ax.set_xscale("log")
    ax.set_xlabel("cap ratio ρ  (log scale)")
    ax.set_ylabel("largest share of w on one vertex, max w(v)²")
    ax.set_title("…because w piles up on one vertex")
    ax = axes[2]
    nu = df.norm_ratio
    ax.scatter(nu, df.corr_inv_t, s=6, alpha=0.25, color=STYLE["Rsym"][0], lw=0)
    bins = np.logspace(np.log10(max(nu.min(), 1e-4)), np.log10(nu.max()), 25)
    med = df.corr_inv_t.groupby(pd.cut(nu, bins), observed=True).median()
    ax.plot([iv.mid for iv in med.index], med.values, color=INK, lw=2, label="median in bin")
    ax.axvline(1, color=INK2, ls="--", lw=1)
    ax.set_xscale("log")
    ax.set_xlabel("normalized ratio ν  (log scale)")
    ax.set_ylabel("|correlation of Rsym vector with 1/t|")
    ax.set_title("Rsym: becomes the 1/t direction when ν > 1")
    ax.legend(fontsize=8)
    fig.tight_layout()
    _save(fig, "fig8_mechanisms")
    plt.show()


def fig_real():
    from graphs import karate, knn_graph, two_class_data
    fig = plt.figure(figsize=(13, 7.6))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.1, 1])
    A, y = karate()
    _, pos = layout(A)
    axs = [fig.add_subplot(gs[0, i]) for i in range(4)]
    method_row(axs, A, y, pos, node_size=110)
    axs[0].text(0, 1.12, "(a) Zachary's karate club (34 members, two factions)", transform=axs[0].transAxes,
                weight="bold", fontsize=10.5)
    X, y = two_class_data("digits", [3, 8])
    W = knn_graph(X, 30)
    q = resistance(W)
    e = embeddings(q)
    ax = fig.add_subplot(gs[1, 0:2])
    sorted_vector(ax, e["Lsym"], y, "Lsym vector, sorted")
    ax.legend(fontsize=8, loc="upper left")
    ax.text(0, 1.12, "(b) Digits 3 vs 8, weighted 30-nearest-neighbour graph (357 images)",
            transform=ax.transAxes, weight="bold", fontsize=10.5)
    sorted_vector(fig.add_subplot(gs[1, 2]), e["Rsym"], y, "Rsym vector, sorted")
    ax = fig.add_subplot(gs[1, 3])
    x = e["Rsym"] / np.linalg.norm(e["Rsym"])
    it = 1 / q["t"] - 1 / q["t"].mean()
    x = x * np.sign(x @ it)
    ax.scatter(it / np.linalg.norm(it), x, s=8, c=[CLASS[c] for c in y])
    ax.set_xlabel("1/tᵢ − 1/t̄  (scaled to unit length)")
    ax.set_ylabel("Rsym entry")
    ax.set_title("Rsym vector = centrality direction")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.subplots_adjust(hspace=0.45)
    _save(fig, "fig9_real_data")
    plt.show()
