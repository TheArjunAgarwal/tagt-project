"""Builds and executes Report.ipynb from the CSV files in results/ and stress_test/results/.

Run after run_experiments.py and the stress test:
    python build_report.py
The prose lives in report_text.py, the figure code in plots.py; figures are also saved to figures/.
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
md("summary")
md("method")
md("theory")
md("process")

code(r"""
import numpy as np, pandas as pd
import plots
from plots import METHODS
pd.options.display.float_format = "{:.2f}".format
load = lambda name: pd.read_csv(f"results/{name}.csv")
stress = pd.read_csv("stress_test/results/stress_clustering_all.csv")

def table(df, keys, cols=("ari",), methods=METHODS, deg=False, small=("R",)):
    # mean ARI per setting; 'km_ari' = 1-D 2-means split; small_X = median size of X's smaller side
    g = df.groupby(keys)
    out = pd.DataFrame(index=g.size().index)
    for c in cols:
        for m in methods:
            out[f"{m}" if c == "ari" else f"{m} (2-means)"] = g[f"{c}_{m}"].mean()
    if deg:
        out["degree only"] = g["km_ari_deg"].mean()
    for m in small:
        out[f"smaller side {m}"] = g[f"small_{m}"].median().astype(int)
    return out
""")

md("toy_head")
code("plots.fig_toy()")
md("toy_text")

md("screen_head")
code("screen = plots.fig_screening(stress)")
md("screen_text")

md("e1_head")
code(r"""
e1, e1b = load("E1_separation"), load("E1b_regular")
plots.fig_e1(e1, e1b)
display(table(e1, "p_out"))
display(table(e1b, ["topology", "k_cross"], small=("R", "Rsym")))
""")
md("e1_text")

md("e2_head")
code(r"""
e2 = load("E2_density")
plots.fig_e2(e2)
display(table(e2, "avg_degree"))
""")
md("e2_text")

md("e3_head")
code(r"""
e3a, e3b = load("E3a_tail"), load("E3b_shortcuts")
plots.fig_e3(e3a, e3b)
display(table(e3a, "tail_length", small=("L", "Lsym", "R", "Rsym")))
display(table(e3b, "extra_edges"))
""")
md("e3_text")

md("e4_head")
code(r"""
e4 = load("E4_ba_bridges")
plots.fig_e4_diagrams()
plots.fig_e4_curves(e4)
display(table(e4, ["bridge_mode", "k_cross"], small=("R", "Rsym")))
display(e4.groupby(["bridge_mode", "k_cross"])[["lam2", "am_hm_excess", "norm_ratio", "corr_inv_t"]].median()
        .rename(columns={"lam2": "λ₂", "am_hm_excess": "AM/HM − 1", "norm_ratio": "ν", "corr_inv_t": "|corr(Rsym, 1/t)|"}))
""")
md("e4_text")

md("e5_head")
code(r"""
e5 = load("E5_imbalance")
plots.fig_e5_diagrams()
plots.fig_e5_curves(e5)
e5m = e5[e5.regime != "size_imbalance_p001"]
display(table(e5m, ["regime", "param"], cols=("ari", "km_ari"), methods=["Lsym", "Rsym"], deg=True, small=("Lsym", "Rsym")))
""")
md("e5_text")

md("mech_head")
code(r"""
focused = pd.concat([load(n) for n in ["E1_separation", "E1b_regular", "E2_density", "E3a_tail",
                                       "E3b_shortcuts", "E4_ba_bridges", "E5_imbalance"]], ignore_index=True)
allg = pd.concat([stress, focused], ignore_index=True)
plots.fig_mechanisms(allg)
rho = allg.dev_cap / allg.smooth_cap
bands = pd.cut(rho, [0, 0.5, 1, 2, 3, 10, np.inf])
display(allg.groupby(bands, observed=True).agg(graphs=("ari_R", "size"), mean_ARI_R=("ari_R", "mean"),
        share_perfect=("ari_R", lambda s: (s > 0.95).mean()), share_failed=("ari_R", lambda s: (s < 0.1).mean()))
        .rename_axis("cap ratio ρ"))
nb = pd.cut(allg.norm_ratio, [0, 0.3, 0.5, 1, 2, np.inf])
display(allg.groupby(nb, observed=True).agg(graphs=("corr_inv_t", "size"),
        median_corr=("corr_inv_t", "median"), mean_ARI_Rsym=("ari_Rsym", "mean"), mean_ARI_Lsym=("ari_Lsym", "mean"))
        .rename_axis("normalized ratio ν"))
""")
md("mech_text")

md("real_head")
code(r"""
from graphs import karate, knn_graph, two_class_data, is_connected
from reslap import analyse
rows = {}
A, y = karate(); rows["Karate club"] = analyse(A, y)
for name, cl, label in [("iris", [0, 1], "Iris 0 vs 1"), ("wine", [1, 2], "Wine 1 vs 2"), ("digits", [3, 8], "Digits 3 vs 8")]:
    X, y = two_class_data(name, cl)
    W = knn_graph(X, 30)
    assert is_connected(W)
    rows[label] = analyse(W, y)
real = pd.DataFrame(rows).T
cols = {f"ari_{m}": m for m in METHODS} | {"km_ari_Rsym": "Rsym (2-means)", "km_ari_deg": "degree only",
        "small_R": "smaller side R", "small_Rsym": "smaller side Rsym", "n": "n"}
display(real[list(cols)].rename(columns=cols).astype({"n": int, "smaller side R": int, "smaller side Rsym": int}))
display(real[["smooth_cap", "dev_cap", "norm_ratio", "corr_inv_t"]].rename(columns={
        "smooth_cap": "smoothness cap", "dev_cap": "deviation cap", "norm_ratio": "ν", "corr_inv_t": "|corr(Rsym, 1/t)|"}))
plots.fig_real()
""")
md("real_text")

md("conclusion")
md("appendix")
md("references")

nb = nbf.v4.new_notebook()
nb.cells = cells
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
print("executing notebook ...")
NotebookClient(nb, timeout=1200, kernel_name="python3", resources={"metadata": {"path": str(HERE)}}).execute()
nbf.write(nb, HERE / "Report.ipynb")
print("wrote", HERE / "Report.ipynb")
