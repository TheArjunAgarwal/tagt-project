"""Builds and executes Report.ipynb from the CSV files in results/.

Run after run_experiments.py:
    python build_report.py
The report text lives in report_text.py; the figures are also saved to figures/.
"""
import nbformat as nbf
from nbclient import NotebookClient
from pathlib import Path
from report_text import TEXT

HERE = Path(__file__).parent
(HERE / "figures").mkdir(exist_ok=True)
cells = []
md = lambda key: cells.append(nbf.v4.new_markdown_cell(TEXT[key].strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md("title")
md("question")
md("method")
md("setup")

code(r"""
import subprocess, sys
import numpy as np, pandas as pd, networkx as nx
import matplotlib.pyplot as plt
from reslap import resistance, embeddings, sign_split, analyse, METHODS
from graphs import two_blocks, bowtie, cliques_with_tail, karate, knn_graph, two_class_data, is_connected

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
STYLE = {   # method: (colour, marker, line style, marker size, legend label)
    "L":    ("#257de0", "o", "-",  11, "L: Laplacian (Fiedler vector)"),
    "Lsym": ("#f47230", "s", "--",  9, "Lsym: normalized Laplacian"),
    "R":    ("#00b894", "^", "-",   8, "R: resistance Laplacian"),
    "Rsym": ("#f2a600", "D", "--",  5, "Rsym: normalized resistance Laplacian"),
}
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "font.size": 10, "text.color": INK,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "legend.frameon": False,
})
pd.options.display.float_format = "{:.2f}".format
load = lambda name: pd.read_csv(f"results/{name}.csv")

def ari_plot(ax, df, knob, xlabel, logx=False):
    # mean ARI of each method against the knob; the band is +- one standard error over the 50 graphs
    g = df.groupby(knob)
    for m in METHODS:
        colour, marker, ls, ms, label = STYLE[m]
        mean, se = g[f"ari_{m}"].mean(), g[f"ari_{m}"].sem()
        ax.fill_between(mean.index, mean - se, mean + se, color=colour, alpha=0.15, lw=0)
        ax.plot(mean.index, mean, color=colour, marker=marker, ls=ls, lw=2, ms=ms,
                markeredgecolor="white", markeredgewidth=1, label=label)
    if logx: ax.set_xscale("log")
    ax.set_ylim(-0.05, 1.08); ax.set_xlabel(xlabel); ax.set_ylabel("mean ARI (1 = perfect, 0 = chance)")

def caps_plot(ax, df, knob, xlabel, logx=False):
    # median of the two caps of Theorem 2.16 against the knob
    g = df.groupby(knob)
    s, d = g["smooth_cap"].median(), g["dev_cap"].median()
    ax.plot(s.index, s, color=INK, lw=2, marker="o", ms=5, label="smoothness cap  2/λ₂")
    ax.plot(d.index, d, color=INK, lw=2, marker="o", ms=5, ls=":", markerfacecolor="white", label="deviation cap  n·δmax")
    if logx: ax.set_xscale("log")
    ax.set_yscale("log"); ax.set_xlabel(xlabel); ax.set_ylabel("median over 50 graphs (log scale)")
    ax.legend(loc="best")

def summary(df, knob):
    g = df.groupby(knob)
    out = g[[f"ari_{m}" for m in METHODS]].mean()
    out.columns = [f"ARI {m}" for m in METHODS]
    out["smaller side of R (median)"] = g["small_R"].median().astype(int)
    out["smoothness cap"] = g["smooth_cap"].median()
    out["deviation cap"] = g["dev_cap"].median()
    out.index = pd.Index([f"{v:g}" for v in out.index], name=knob)      # show 0.0005 as 0.0005, not 0.00
    return out

def two_panel(df, knob, xlabel, title, fname, logx=False):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    ari_plot(axes[0], df, knob, xlabel, logx); axes[0].set_title(title)
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=9)
    caps_plot(axes[1], df, knob, xlabel, logx); axes[1].set_title("The two caps of Theorem 2.16")
    plt.tight_layout(); plt.savefig(f"figures/{fname}.png", bbox_inches="tight"); plt.show()
""")

# ---------------------------------------------------------------------------------------------
md("checks")

code(r"""
print(subprocess.run([sys.executable, "test_reslap.py"], capture_output=True, text=True).stdout)
""")

md("examples")

code(r"""
def draw_partitions(A, title, fname, seed):
    G = nx.from_numpy_array(A); pos = nx.spring_layout(G, seed=seed)
    q = resistance(A); emb = embeddings(q)
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.3))
    for ax, m in zip(axes, ["L", "R", "Rsym"]):
        side = sign_split(emb[m])
        if side[0] == 1: side = 1 - side                      # vertex 0 always drawn light
        nx.draw_networkx_edges(G, pos, ax=ax, edge_color=AXIS, width=1.5)
        nx.draw_networkx_nodes(G, pos, ax=ax, node_size=330, edgecolors=INK, linewidths=1.2,
                               node_color=["#ffffff" if s == 0 else INK for s in side])
        for v, (x, y) in pos.items():
            ax.text(x, y, str(v), ha="center", va="center", fontsize=9, color=INK if side[v] == 0 else "#ffffff")
        ax.set_title(STYLE[m][4].split(":")[0] + f"   (sides: {int((side == 0).sum())} + {int((side == 1).sum())})")
        ax.grid(False); ax.set_axis_off()
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, fontweight="bold")
    plt.tight_layout(); plt.savefig(f"figures/{fname}.png", bbox_inches="tight"); plt.show()
    two = lambda v: [f"{x:.2f}" for x in v]
    return pd.DataFrame({"degree": q["deg"].astype(int).astype(str), "deviation δ": two(q["delta"]), "L": two(emb["L"]),
                         "R": two(emb["R"]), "Rsym": two(emb["Rsym"] / np.linalg.norm(emb["Rsym"]))}).T

A, y = bowtie()
display(draw_partitions(A, "Bowtie: two triangles joined by one edge", "ex_bowtie", seed=3))
A, y = cliques_with_tail()
display(draw_partitions(A, "Two 4-cliques joined by one edge, with a tail of two vertices", "ex_tail", seed=5))
""")

md("examples_text")

# ---------------------------------------------------------------------------------------------
md("e1_head")
code(r"""
e1 = load("E1_separation")
two_panel(e1, "p_out", "p_out (between-community edge probability, log scale)",
          "Experiment 1: community separation  (p_in = 0.3)", "E1_separation", logx=True)
summary(e1, "p_out")
""")
md("e1_text")

md("e2_head")
code(r"""
e2 = load("E2_density")
two_panel(e2, "avg_degree", "average degree (log scale)",
          "Experiment 2: density  (p_out / p_in = 0.01)", "E2_density", logx=True)
summary(e2, "avg_degree")
""")

code(r"""
# Which vertices are remote? Deviation against degree, for one sparse and one dense graph of Experiment 2.
fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.6))
for ax, c in zip(axes, [8, 64]):
    p_in = c / (100 * 1.01)
    A, y = two_blocks(100, p_in, 0.01 * p_in, np.random.default_rng(c))
    q = resistance(A)
    ax.scatter(q["deg"], q["delta"], s=22, color=INK2, alpha=0.6, edgecolors="white", linewidths=0.5)
    ax.axhline(0, color=AXIS, lw=1)
    ax.set_xlabel("degree of the vertex"); ax.set_ylabel("resistance deviation δ")
    ax.set_title(f"average degree {c}:  δmax = {q['delta'].max():.3f}")
plt.tight_layout(); plt.savefig("figures/E2_deviation_vs_degree.png", bbox_inches="tight"); plt.show()
""")
md("e2_text")

md("e3_head")
code(r"""
e3a, e3b = load("E3a_tail"), load("E3b_shortcuts")
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
ari_plot(axes[0], e3a, "tail_length", "length of the attached tail (vertices)")
axes[0].set_title("Experiment 3a: one tail")
ari_plot(axes[1], e3b, "extra_edges", "extra edges between the communities")
axes[1].set_title("Experiment 3b: extra between-community edges")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.09), ncol=4, fontsize=9)
plt.tight_layout(); plt.savefig("figures/E3_unusual_edges.png", bbox_inches="tight"); plt.show()
display(summary(e3a, "tail_length")); display(summary(e3b, "extra_edges"))
""")
md("e3_text")

# ---------------------------------------------------------------------------------------------
md("why_head")
code(r"""
allg = pd.concat([e1, e2, e3a, e3b], ignore_index=True)
allg["ratio"] = allg["dev_cap"] / allg["smooth_cap"]
colour = STYLE["R"][0]
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0))
for ax, col, ylabel in [(axes[0], "ari_R", "ARI of R"), (axes[1], "top_weight", "largest w(v)²  (share of w on one vertex)")]:
    ax.scatter(allg["ratio"], allg[col], s=14, color=colour, alpha=0.25, linewidths=0)
    ax.axvline(1, color=INK, lw=1, ls="--")
    ax.set_xscale("log"); ax.set_xlabel("deviation cap ÷ smoothness cap   (log scale)"); ax.set_ylabel(ylabel)
axes[0].set_title(f"All {len(allg)} graphs of Experiments 1–3")
axes[0].text(1, 1.09, " caps equal", fontsize=8.5, color=INK2, ha="left", va="bottom")
axes[0].set_ylim(-0.08, 1.16)
plt.tight_layout(); plt.savefig("figures/E4_caps_summary.png", bbox_inches="tight"); plt.show()

bands = pd.cut(allg["ratio"], [0, 1, 3, np.inf], labels=["below 1", "1 to 3", "above 3"])
t = allg.groupby(bands, observed=True).agg(graphs=("ari_R", "size"), mean_ARI_R=("ari_R", "mean"),
        share_R_perfect=("ari_R", lambda s: (s > 0.99).mean()), share_R_failed=("ari_R", lambda s: (s < 0.1).mean()),
        median_top_weight=("top_weight", "median"))
t.index.name = "deviation cap ÷ smoothness cap"; t
""")
md("why_text")

# ---------------------------------------------------------------------------------------------
md("real_head")
code(r"""
rows = []
A, y = karate(); rows.append({"data": "Karate club", **analyse(A, y)})
for label, name, classes in [("Iris (setosa / versicolor)", "iris", [0, 1]), ("Wine (classes 1 / 2)", "wine", [0, 1]),
                             ("Digits (3 / 8)", "digits", [3, 8])]:
    X, y = two_class_data(name, classes); A = knn_graph(X, k=30); assert is_connected(A)
    rows.append({"data": label, **analyse(A, y)})
real = pd.DataFrame(rows).set_index("data")
out = real[["n"] + [f"ari_{m}" for m in METHODS]].copy(); out.columns = ["n"] + [f"ARI {m}" for m in METHODS]
out["smoothness cap"] = real["smooth_cap"]; out["deviation cap"] = real["dev_cap"]
sides = real[[f"small_{m}" for m in METHODS]].copy(); sides.columns = [f"smaller side, {m}" for m in METHODS]
display(out); display(sides)
""")
md("real_text")

md("conclusion")
md("references")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}

if __name__ == "__main__":
    NotebookClient(nb, timeout=1800, kernel_name="python3", resources={"metadata": {"path": str(HERE)}}).execute()
    nbf.write(nb, HERE / "Report.ipynb")
    print("wrote", HERE / "Report.ipynb")
