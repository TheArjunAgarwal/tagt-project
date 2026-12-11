"""Analyze all stress-test outputs and generate diagnostic summary figures."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from reslap import resistance, embeddings, sign_split, METHODS

RES = Path(__file__).resolve().parent / "results"
FIG = Path(__file__).resolve().parent / "figures"
FIG.mkdir(parents=True, exist_ok=True)


def inspect_davis_bug():
    """Inspect why Davis Southern Women breaks connected sign_split(R) despite a simple top eigenvalue."""
    G = nx.davis_southern_women_graph()
    nodes = list(G.nodes())
    A = nx.to_numpy_array(G)
    q = resistance(A)
    emb = embeddings(q)
    w = emb["R"]
    eigs = np.linalg.eigvalsh(q["RL"])
    nz = np.flatnonzero(np.abs(w) > 1e-6)
    print("\n--- Deep-dive: Davis Southern Women disconnected sign_split(R) ---")
    print(f"  Top 3 eigenvalues of RL: {eigs[-3:]}")
    print(f"  Nonzero entries (|w_i| > 1e-6): {len(nz)} / {len(w)}")
    for idx in nz:
        nbrs = list(G.neighbors(nodes[idx]))
        print(f"    node[{idx}] = {nodes[idx]!r}, deg={G.degree(nodes[idx])}, w={w[idx]:+.6f}, delta={q['delta'][idx]:+.4f}, neighbors={nbrs}")
    labels = sign_split(w)
    s0 = np.flatnonzero(labels == 0)
    s1 = np.flatnonzero(labels == 1)
    G_int = nx.from_numpy_array(A)
    print(f"  sign_split(w): |side0|={len(s0)} ({nx.number_connected_components(G_int.subgraph(s0))} comps), "
          f"|side1|={len(s1)} ({nx.number_connected_components(G_int.subgraph(s1))} comps)")
    print(f"  Max |w_i| among the {len(w) - len(nz)} 'zero' vertices: {np.max(np.abs(np.delete(w, nz))):.3e}")


def analyze_clustering():
    df = pd.read_csv(RES / "stress_clustering_all.csv")
    print("=" * 88)
    print(f"PART II ANALYSIS: {len(df)} STRESS-TEST GRAPHS ACROSS {df['family'].nunique()} FAMILIES")
    print("=" * 88)

    # 1. Per-family summary table
    fam = df.groupby(["suite", "family"]).agg(
        n_graphs=("ari_R", "size"),
        L=("ari_L", "mean"),
        Lsym=("ari_Lsym", "mean"),
        R=("ari_R", "mean"),
        Rsym=("ari_Rsym", "mean"),
        med_ratio=("ratio", "median"),
        med_topw=("top_weight", "median"),
        med_smallR=("small_R", "median"),
    ).reset_index()
    fam.to_csv(RES / "summary_by_family.csv", index=False)

    # 1b. Per-setting summary table (read by generate_report.py)
    sett = df.groupby(["suite", "family", "param_name", "param_val"], sort=False).agg(
        n_runs=("ari_R", "size"),
        n_nodes=("n", "median"),
        ari_L=("ari_L", "mean"),
        ari_Lsym=("ari_Lsym", "mean"),
        ari_R=("ari_R", "mean"),
        ari_Rsym=("ari_Rsym", "mean"),
        nmi_L=("nmi_L", "mean"),
        nmi_Lsym=("nmi_Lsym", "mean"),
        nmi_R=("nmi_R", "mean"),
        nmi_Rsym=("nmi_Rsym", "mean"),
        small_L=("small_L", "median"),
        small_Lsym=("small_Lsym", "median"),
        small_R=("small_R", "median"),
        small_Rsym=("small_Rsym", "median"),
        smooth_cap=("smooth_cap", "median"),
        dev_cap=("dev_cap", "median"),
        ratio=("ratio", "median"),
        top_weight=("top_weight", "median"),
        overlap=("overlap", "median"),
    ).reset_index()
    sett.to_csv(RES / "summary_by_setting.csv", index=False)

    print("\n1. MEAN ARI BY TOPOLOGY FAMILY:")
    print(f"  {'Suite':5s} {'Family':40s} {'N':>4s} {'L':>6s} {'Lsym':>6s} {'R':>6s} {'Rsym':>6s} {'ratio':>8s} {'top_w':>6s} {'smR':>4s}")
    print("  " + "-" * 96)
    for _, r in fam.iterrows():
        print(f"  {r['suite']:5s} {r['family'][:40]:40s} {int(r['n_graphs']):4d} "
              f"{r['L']:6.2f} {r['Lsym']:6.2f} {r['R']:6.2f} {r['Rsym']:6.2f} "
              f"{r['med_ratio']:8.2f} {r['med_topw']:6.2f} {int(r['med_smallR']):4d}")

    # 2. Two-Caps Model Evaluation (Compare against Report's Section 8 claims!)
    print("\n2. STRESS-TESTING THE TWO-CAPS MODEL (Report Claim A):")
    bands = pd.cut(df["ratio"], [0, 1, 3, np.inf], labels=["< 1", "1 to 3", "> 3"])
    band_tbl = df.groupby(bands, observed=True).agg(
        graphs=("ari_R", "size"),
        mean_ARI_R=("ari_R", "mean"),
        share_perfect=("ari_R", lambda s: (s > 0.95).mean()),
        share_good=("ari_R", lambda s: (s > 0.80).mean()),
        share_failed=("ari_R", lambda s: (s < 0.10).mean()),
        median_top_weight=("top_weight", "median"),
    )
    print(band_tbl.to_string())

    # False positives: ratio < 1 yet R fails (ARI < 0.5)
    fp = df[(df["ratio"] < 1.0) & (df["ari_R"] < 0.5)]
    print(f"\n  FALSE POSITIVES (ratio < 1 yet ARI_R < 0.5): {len(fp)} / {(df['ratio'] < 1.0).sum()} graphs ({100*len(fp)/max(1,(df['ratio']<1).sum()):.1f}%)")
    if len(fp) > 0:
        fp_g = fp.groupby(["family", "param_val"]).agg(
            cnt=("ari_R", "size"), ari_R=("ari_R", "mean"), ari_L=("ari_L", "mean"),
            ari_Lsym=("ari_Lsym", "mean"), ratio=("ratio", "median"), overlap=("overlap", "median")
        ).sort_values("cnt", ascending=False)
        print(fp_g.head(15).to_string())

    # False negatives: ratio > 3 yet R succeeds (ARI > 0.8)
    fn = df[(df["ratio"] > 3.0) & (df["ari_R"] > 0.8)]
    print(f"\n  FALSE NEGATIVES (ratio > 3 yet ARI_R > 0.8): {len(fn)} / {(df['ratio'] > 3.0).sum()} graphs ({100*len(fn)/max(1,(df['ratio']>3).sum()):.1f}%)")
    if len(fn) > 0:
        fn_g = fn.groupby(["family", "param_val"]).agg(
            cnt=("ari_R", "size"), ari_R=("ari_R", "mean"), ari_L=("ari_L", "mean"),
            ari_Lsym=("ari_Lsym", "mean"), ratio=("ratio", "median"), top_w=("top_weight", "median"),
            small_R=("small_R", "median")
        ).sort_values("cnt", ascending=False)
        print(fn_g.head(15).to_string())

    # 3. Testing Claim B: Do R or Rsym EVER beat Lsym or L?
    print("\n3. TESTING CLAIM B: CASES WHERE R OR Rsym BEATS Lsym (margin > 0.05):")
    for m_res in ["R", "Rsym"]:
        for m_lap in ["Lsym", "L"]:
            wins = df[df[f"ari_{m_res}"] > df[f"ari_{m_lap}"] + 0.05]
            big_wins = df[df[f"ari_{m_res}"] > df[f"ari_{m_lap}"] + 0.20]
            print(f"  {m_res:4s} beats {m_lap:4s} by >0.05 on {len(wins):4d}/{len(df)} graphs ({100*len(wins)/len(df):.1f}%); by >0.20 on {len(big_wins):4d} graphs")
            if len(wins) > 0:
                wg = wins.groupby(["family", "param_val"]).agg(
                    wins=("ari_R", "size"),
                    m_res_ari=(f"ari_{m_res}", "mean"),
                    m_lap_ari=(f"ari_{m_lap}", "mean"),
                    gain=(f"ari_{m_res}", lambda s: float(np.mean(s - df.loc[s.index, f"ari_{m_lap}"]))),
                    ratio=("ratio", "median"),
                ).sort_values("gain", ascending=False)
                print(wg.head(10).to_string())
                print()

    # 4. Testing Claim C: Where does Rsym catastrophically underperform Lsym?
    print("\n4. TESTING CLAIM C: WHERE Rsym TRAILS Lsym MOST (mean ARI gap > 0.15):")
    set_g = df.groupby(["suite", "family", "param_val"]).agg(
        L=("ari_L", "mean"), Lsym=("ari_Lsym", "mean"),
        R=("ari_R", "mean"), Rsym=("ari_Rsym", "mean"),
        small_Rsym=("small_Rsym", "median"), ratio=("ratio", "median")
    )
    set_g["Lsym_minus_Rsym"] = set_g["Lsym"] - set_g["Rsym"]
    worst_rsym = set_g[set_g["Lsym_minus_Rsym"] > 0.15].sort_values("Lsym_minus_Rsym", ascending=False)
    print(worst_rsym.head(20).to_string())

    # 5. Real dataset k-NN sweep table
    print("\n5. REAL DATASET k-NN PARAMETER SWEEP:")
    real_df = df[df["family"].str.startswith("Real kNN:")][
        ["family", "param_val", "n", "ari_L", "ari_Lsym", "ari_R", "ari_Rsym", "small_R", "small_Rsym", "ratio"]
    ]
    print(real_df.to_string(index=False))

    # 6. Long-tail lollipop sweep table
    print("\n6. LONG-TAIL LOLLIPOP CROSSOVER (Extending Report E3a):")
    lol_df = df[df["family"] == "Two blocks + long tail (lollipop)"].copy()
    lol_df["tail_len"] = lol_df["param_val"].astype(int)
    lol_g = lol_df.groupby("tail_len").agg(
        L=("ari_L", "mean"), Lsym=("ari_Lsym", "mean"), R=("ari_R", "mean"), Rsym=("ari_Rsym", "mean"),
        smooth_cap=("smooth_cap", "median"), dev_cap=("dev_cap", "median"), ratio=("ratio", "median"),
        top_weight=("top_weight", "median"), overlap=("overlap", "median")
    )
    print(lol_g.to_string())

    # -----------------------------------------------------------------------
    # Generate Diagnostic Figures
    # -----------------------------------------------------------------------
    plt.rcParams.update({
        "figure.dpi": 130, "savefig.dpi": 200, "font.size": 9.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.35, "legend.frameon": False,
    })

    # Figure 1: Two-Caps Breakdown (FP & FN regimes)
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))
    # Categorize points
    def regime_tag(row):
        if row["ratio"] < 1.0 and row["ari_R"] < 0.5:
            return "False Positive (ratio<1, ARI<0.5)"
        if row["ratio"] > 3.0 and row["ari_R"] > 0.8:
            return "False Negative (ratio>3, ARI>0.8)"
        return "Matches Two-Caps Heuristic"
    df["tag"] = df.apply(regime_tag, axis=1)
    palette = {
        "Matches Two-Caps Heuristic": ("#8c96a0", 0.25, 14),
        "False Positive (ratio<1, ARI<0.5)": ("#d62728", 0.65, 22),
        "False Negative (ratio>3, ARI>0.8)": ("#1f77b4", 0.65, 22),
    }
    for ax, col, ylab in [(axes[0], "ari_R", "ARI of R"), (axes[1], "top_weight", "max w(v)² (localization)")]:
        for tag, (c, a, s) in palette.items():
            sub = df[df["tag"] == tag]
            ax.scatter(sub["ratio"], sub[col], c=c, alpha=a, s=s, linewidths=0, label=f"{tag} (n={len(sub)})")
        ax.axvline(1.0, color="#222", ls="--", lw=1.1)
        ax.axvline(3.0, color="#222", ls=":", lw=1.1)
        ax.set_xscale("log")
        ax.set_xlabel("deviation cap ÷ smoothness cap  (log scale)")
        ax.set_ylabel(ylab)
    axes[0].set_title("Two-Caps Model Stress Test: False Positives & False Negatives")
    axes[1].set_title("Eigenvector Localization Across All Topologies")
    axes[0].legend(loc="lower left", fontsize=8)
    plt.tight_layout()
    plt.savefig(FIG / "stress_two_caps_breakdown.png", bbox_inches="tight")
    plt.close()

    # Figure 2: Method comparison heatmap across key topologies
    key_fams = fam.sort_values(["suite", "Lsym"], ascending=[True, False])
    fig, ax = plt.subplots(figsize=(10.5, max(6.0, 0.34 * len(key_fams))))
    mat = key_fams[["L", "Lsym", "R", "Rsym"]].values
    im = ax.imshow(mat, aspect="auto", cmap="RdYlGn", vmin=0.0, vmax=1.0)
    ax.set_xticks(range(4))
    ax.set_xticklabels(["L (Fiedler)", "Lsym (Norm. Cut)", "R (Res. Lap.)", "Rsym (Norm. Res.)"], fontsize=10)
    ax.set_yticks(range(len(key_fams)))
    ax.set_yticklabels([f"[{r['suite']}] {r['family']}" for _, r in key_fams.iterrows()], fontsize=8.5)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    color="black" if 0.25 < val < 0.85 else "white", fontsize=8)
    cbar = plt.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("Mean ARI")
    ax.set_title("Mean Clustering ARI Across Stress-Test Graph Families", fontweight="bold")
    ax.grid(False)
    plt.tight_layout()
    plt.savefig(FIG / "stress_method_heatmap.png", bbox_inches="tight")
    plt.close()

    # Figure 3: Lollipop crossover + Scaling benchmark
    scaling = pd.read_csv(RES / "scaling_benchmark.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4))
    # Panel A: Lollipop crossover
    ax = axes[0]
    ax2 = ax.twinx()
    ax.plot(lol_g.index, lol_g["L"], "o-", color="#257de0", label="ARI L", lw=2)
    ax.plot(lol_g.index, lol_g["Lsym"], "s--", color="#f47230", label="ARI Lsym", lw=2)
    ax.plot(lol_g.index, lol_g["R"], "^-", color="#00b894", label="ARI R", lw=2)
    ax.plot(lol_g.index, lol_g["Rsym"], "D--", color="#f2a600", label="ARI Rsym", lw=1.8)
    ax2.plot(lol_g.index, lol_g["ratio"], "k:", lw=2, marker="x", label="dev_cap / smooth_cap")
    ax2.axhline(1.0, color="gray", ls=":", lw=1)
    ax2.set_yscale("log")
    ax.set_xlabel("Attached tail length (vertices)")
    ax.set_ylabel("Mean ARI")
    ax2.set_ylabel("dev_cap / smooth_cap (log scale)")
    ax.set_ylim(-0.05, 1.1)
    ax.set_title("Lollipop Trap: ratio drops < 1 at long tails while R & L fail")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="center right", fontsize=8)

    # Panel B: Scaling
    ax = axes[1]
    ax.plot(scaling["n"], scaling["t_resistance_s"], "o-", label="resistance(A)", lw=2)
    ax.plot(scaling["n"], scaling["t_embeddings_s"], "s-", label="embeddings(q)", lw=2)
    ax.plot(scaling["n"], scaling["t_total_s"], "^-", color="#111", label="total time", lw=2)
    ax.set_xlabel("Number of vertices n")
    ax.set_ylabel("Wall time (seconds)")
    ax.set_title("Dense O(n³) Scaling of reslap.py (BA m=3)")
    ax.legend(loc="upper left", fontsize=8.5)
    ax_m = ax.twinx()
    ax_m.plot(scaling["n"], scaling["peak_mem_mb"], "r--", lw=1.5, label="peak RAM (MB)")
    ax_m.set_ylabel("Peak traced memory (MB)", color="#c0392b")
    ax_m.tick_params(axis="y", colors="#c0392b")
    plt.tight_layout()
    plt.savefig(FIG / "stress_lollipop_and_scaling.png", bbox_inches="tight")
    plt.close()

    print(f"\nSaved diagnostic plots to {FIG}")


if __name__ == "__main__":
    inspect_davis_bug()
    analyze_clustering()
