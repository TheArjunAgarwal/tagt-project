"""Writes every table of the LaTeX report to report/tables/*.tex, straight from the CSV files.

No number in a table is typed by hand. Run from anywhere:
    python report/make_tables.py
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("MPLBACKEND", "Agg")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import plots  # noqa: E402  (screening_table: the same grouping rule as the notebook)
from graphs import is_connected, karate, knn_graph, two_class_data  # noqa: E402
from reslap import analyse  # noqa: E402

OUT = ROOT / "report" / "tables"
OUT.mkdir(parents=True, exist_ok=True)
METHODS = ["L", "Lsym", "R", "Rsym"]
load = lambda name: pd.read_csv(ROOT / "results" / f"{name}.csv")


def f2(x):
    """Two decimals, and no '-0.00'."""
    s = f"{x:.2f}"
    if s == "-0.00":
        return "0.00"
    return "$-$" + s[1:] if s.startswith("-") else s


def esc(s):
    return str(s).replace("&", r"\&").replace("%", r"\%").replace("_", r"\_").replace("#", r"\#")


def write(name, colspec, header, rows, size=r"\small"):
    """rows: list of lists of strings, or the string 'mid' for a \\midrule."""
    lines = [size, rf"\begin{{tabular}}{{{colspec}}}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    for r in rows:
        lines.append(r"\midrule" if r == "mid" else " & ".join(r) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", OUT / f"{name}.tex")


def sweep(df, keys, methods=METHODS, small=("R",), caps=False, km=False, deg=False):
    """One row per setting: mean ARI per method, median smaller side, optionally median caps."""
    g = df.groupby(keys, sort=True)
    out = pd.DataFrame(index=g.size().index)
    for m in methods:
        out[m] = g[f"ari_{m}"].mean()
    if km:
        for m in methods:
            out[f"km_{m}"] = g[f"km_ari_{m}"].mean()
    if deg:
        out["deg"] = g["km_ari_deg"].mean()
    for m in small:
        out[f"small_{m}"] = g[f"small_{m}"].median()
    if caps:
        out["smooth"] = g["smooth_cap"].median()
        out["dev"] = g["dev_cap"].median()
    return out


def ari_cells(r, methods=METHODS):
    return [f2(r[m]) for m in methods]


# ---------------------------------------------------------------- screening (stage 1)
stress = pd.read_csv(ROOT / "stress_test" / "results" / "stress_clustering_all.csv")
t = plots.screening_table(stress)
rows, prev = [], None
for fam, r in t.iterrows():
    if r.regime != prev:
        if prev is not None:
            rows.append("mid")
        rows.append([rf"\multicolumn{{7}}{{l}}{{\textit{{{esc(r.regime)}}}}}"])
        prev = r.regime
    rows.append([r"\quad " + esc(fam), str(int(r.graphs))] + ari_cells(r) + [f2(r["degree only"])])
write("screening", "lrrrrrr", ["Family", "Graphs", "L", "Lsym", "R", "Rsym", "Degree"], rows, size=r"\footnotesize")

# ---------------------------------------------------------------- E1
e1 = sweep(load("E1_separation"), "p_out", caps=True)
write("e1", "rrrrrrrr", [r"$p_{out}$", "L", "Lsym", "R", "Rsym", r"Smaller side (R)", r"$2/\lambda_2$", r"$n\delta_{\max}$"],
      [[f"{k:g}"] + ari_cells(r) + [str(int(r.small_R)), f"{r.smooth:.1f}", f"{r.dev:.1f}"] for k, r in e1.iterrows()])

e1b = sweep(load("E1b_regular"), ["topology", "k_cross"], small=("R", "Rsym"), caps=True)
rows, prev = [], None
for (top, k), r in e1b.iterrows():
    if prev is not None and top != prev:
        rows.append("mid")
    label = "10-regular" if top == "10-regular" else "Random"
    rows.append([label if top != prev else "", str(k)] + ari_cells(r) +
                [str(int(r.small_R)), str(int(r.small_Rsym)), f"{r.dev:.1f}"])
    prev = top
write("e1b", "lrrrrrrrr", ["Blocks", r"$k$", "L", "Lsym", "R", "Rsym", "Side (R)", "Side (Rsym)", r"$n\delta_{\max}$"], rows)

# ---------------------------------------------------------------- E2
e2 = sweep(load("E2_density"), "avg_degree", caps=True)
write("e2", "rrrrrrrr", ["Avg.\\ degree", "L", "Lsym", "R", "Rsym", "Smaller side (R)", r"$2/\lambda_2$", r"$n\delta_{\max}$"],
      [[str(k)] + ari_cells(r) + [str(int(r.small_R)), f"{r.smooth:.1f}", f"{r.dev:.2f}"] for k, r in e2.iterrows()])

# ---------------------------------------------------------------- E3
e3a = sweep(load("E3a_tail"), "tail_length", small=METHODS, caps=True)
write("e3a", "rrrrrrrrrr", ["Tail", "L", "Lsym", "R", "Rsym", "Side L", "Side Lsym", "Side R", "Side Rsym", r"$n\delta_{\max}$"],
      [[str(k)] + ari_cells(r) + [str(int(r[f"small_{m}"])) for m in METHODS] + [f"{r.dev:.1f}"] for k, r in e3a.iterrows()])

e3b = sweep(load("E3b_shortcuts"), "extra_edges", caps=True)
write("e3b", "rrrrrrrr", ["Extra edges", "L", "Lsym", "R", "Rsym", "Smaller side (R)", r"$2/\lambda_2$", r"$n\delta_{\max}$"],
      [[str(k)] + ari_cells(r) + [str(int(r.small_R)), f"{r.smooth:.1f}", f"{r.dev:.1f}"] for k, r in e3b.iterrows()])

# ---------------------------------------------------------------- E4
e4raw = load("E4_ba_bridges")
e4 = sweep(e4raw, ["bridge_mode", "k_cross"], small=("Rsym",))
diag = e4raw.groupby(["bridge_mode", "k_cross"])[["lam2", "am_hm_excess", "norm_ratio", "corr_inv_t"]].median()
names = {"hubs": "Hubs", "random": "Random", "periphery": "Low-degree"}
rows, prev = [], None
for mode in ["hubs", "random", "periphery"]:
    if prev is not None:
        rows.append("mid")
    for i, k in enumerate(sorted(e4.loc[mode].index)):
        r, d = e4.loc[(mode, k)], diag.loc[(mode, k)]
        rows.append([names[mode] if i == 0 else "", str(k)] + ari_cells(r) + [str(int(r.small_Rsym)),
                    f2(d.lam2), f"{d.am_hm_excess:.3f}", f2(d.norm_ratio), f2(d.corr_inv_t)])
    prev = mode
write("e4", "lrrrrrrrrrr", ["Bridges", r"$k$", "L", "Lsym", "R", "Rsym", "Side (Rsym)", r"$\lambda_2$",
                             r"$\frac{\mathrm{AM}}{\mathrm{HM}}{-}1$", r"$\nu$", r"$|\mathrm{corr}|$"], rows)

# ---------------------------------------------------------------- E5
e5raw = load("E5_imbalance")
e5raw = e5raw[e5raw.regime != "size_imbalance_p001"]
e5 = sweep(e5raw, ["regime", "param"], methods=["Lsym", "Rsym"], small=(), km=True, deg=True)
corr = e5raw.groupby(["regime", "param"])["corr_inv_t"].median()
labels = {"size_imbalance": (r"Unequal sizes (size of small block)", lambda p: str(int(p))),
          "core_periphery": (r"Core--periphery ($p_{out}$)", lambda p: f"{p:g}"),
          "density_imbalance": (r"Unequal density ($p_{in}$ of sparse block)", lambda p: f"{p:g}")}
rows, prev = [], None
for reg in ["size_imbalance", "core_periphery", "density_imbalance"]:
    if prev is not None:
        rows.append("mid")
    rows.append([rf"\multicolumn{{7}}{{l}}{{\textit{{{labels[reg][0]}}}}}"])
    for p in sorted(e5.loc[reg].index):
        r = e5.loc[(reg, p)]
        rows.append([r"\quad " + labels[reg][1](p), f2(r.Lsym), f2(r.Rsym), f2(r.km_Lsym), f2(r.km_Rsym),
                     f2(r.deg), f2(corr.loc[(reg, p)])])
    prev = reg
write("e5", "lrrrrrr", ["Setting", "Lsym", "Rsym", "Lsym (2-means)", "Rsym (2-means)", "Degree", r"$|\mathrm{corr}|$"], rows)

# ---------------------------------------------------------------- the two ratios on all graphs
focused = pd.concat([load(n) for n in ["E1_separation", "E1b_regular", "E2_density", "E3a_tail",
                                       "E3b_shortcuts", "E4_ba_bridges", "E5_imbalance"]], ignore_index=True)
allg = pd.concat([stress, focused], ignore_index=True)
rho = allg.dev_cap / allg.smooth_cap
band_names = [r"$\le 0.5$", "0.5--1", "1--2", "2--3", "3--10", r"$>10$"]
g = allg.groupby(pd.cut(rho, [0, 0.5, 1, 2, 3, 10, np.inf]), observed=True)
rr = g.agg(n=("ari_R", "size"), m=("ari_R", "mean"), ok=("ari_R", lambda s: (s > 0.95).mean()),
           bad=("ari_R", lambda s: (s < 0.1).mean()), w=("top_weight", "median"))
write("rho", "lrrrrr", [r"$\rho$", "Graphs", "Mean ARI of R", r"ARI $>0.95$", r"ARI $<0.1$", r"Median $\max_v w(v)^2$"],
      [[b, str(int(r.n)), f2(r.m), f"{100 * r.ok:.0f}\\%", f"{100 * r.bad:.0f}\\%", f2(r.w)] for b, (_, r) in zip(band_names, rr.iterrows())])

nu_names = [r"$\le 0.3$", "0.3--0.5", "0.5--1", "1--2", r"$>2$"]
g = allg.groupby(pd.cut(allg.norm_ratio, [0, 0.3, 0.5, 1, 2, np.inf]), observed=True)
nn = g.agg(n=("corr_inv_t", "size"), c=("corr_inv_t", "median"), hi=("corr_inv_t", lambda s: (s > 0.9).mean()),
           rs=("ari_Rsym", "mean"), ls=("ari_Lsym", "mean"))
write("nu", "lrrrrr", [r"$\nu$", "Graphs", r"Median $|\mathrm{corr}|$", r"$|\mathrm{corr}|>0.9$", "Mean ARI Rsym", "Mean ARI Lsym"],
      [[b, str(int(r.n)), f2(r.c), f"{100 * r.hi:.0f}\\%", f2(r.rs), f2(r.ls)] for b, (_, r) in zip(nu_names, nn.iterrows())])

# ---------------------------------------------------------------- real data (same construction as the notebook)
real = {}
A, y = karate()
real["Karate club"] = analyse(A, y)
for name, cl, label in [("iris", [0, 1], "Iris 0 vs 1"), ("wine", [1, 2], "Wine 1 vs 2"), ("digits", [3, 8], "Digits 3 vs 8")]:
    X, yy = two_class_data(name, cl)
    W = knn_graph(X, 30)
    assert is_connected(W)
    real[label] = analyse(W, yy)
write("real", "lrrrrrrrrrr", ["Data", r"$n$", "L", "Lsym", "R", "Rsym", "Side (R)", "Side (Rsym)",
                              r"$2/\lambda_2$", r"$n\delta_{\max}$", r"$\nu$"],
      [[k, str(int(r["n"]))] + [f2(r[f"ari_{m}"]) for m in METHODS] +
       [str(int(r["small_R"])), str(int(r["small_Rsym"])), f"{r['smooth_cap']:.1f}", f"{r['dev_cap']:.1f}", f2(r["norm_ratio"])]
       for k, r in real.items()])
