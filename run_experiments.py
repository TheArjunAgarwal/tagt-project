"""Runs the focused deep-dive experiments E1-E5 and writes one CSV per experiment to results/.

Run:  python run_experiments.py        (takes about 1-2 minutes)

Every setting is repeated on independent random graphs with deterministic integer seeds,
making every figure and table in Report.ipynb 100% reproducible.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from reslap import analyse
from graphs import (
    two_blocks,
    add_cross_edges,
    add_tail,
    regular_two_blocks,
    ba_two_blocks,
    asymmetric_sbm,
)

HALF = 100      # baseline vertices per community
OUT = Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)


def run(exp_id, name, knob, values, make, seeds=40, extra_cols=None):
    """For every value of the knob, draw `seeds` graphs with make(value, rng) and analyse them."""
    rows = []
    for i, value in enumerate(values):
        for seed in range(seeds):
            rng = np.random.default_rng([exp_id, i, seed])
            A, y = make(value, rng)
            row = {knob: value, "seed": seed, **analyse(A, y)}
            if extra_cols:
                row.update(extra_cols)
            rows.append(row)
        print(f"{name}: {knob} = {value} done", flush=True)
    return pd.DataFrame(rows)


def main():
    P_IN = 0.30
    RATIO = 0.01
    BASE_CROSS = 5

    # E1 - community separation on balanced SBM (p_in = 0.30, p_out varies)
    e1 = run(
        1, "E1_separation", "p_out",
        [0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3],
        lambda p_out, rng: two_blocks(HALF, P_IN, p_out, rng),
        seeds=40,
    )
    e1.to_csv(OUT / "E1_separation.csv", index=False)

    # E1b - degree regularity vs heterogeneous ER degrees (same avg internal degree = 10)
    k_reg_vals = [5, 15, 30, 60, 100, 150, 220, 300]
    e1b_reg = run(
        11, "E1b_regular (10-regular)", "k_cross", k_reg_vals,
        lambda k, rng: regular_two_blocks(HALF, 10, k, rng),
        seeds=30, extra_cols={"topology": "10-regular"},
    )
    e1b_sbm = run(
        12, "E1b_regular (SBM deg=10)", "k_cross", k_reg_vals,
        lambda k, rng: two_blocks(HALF, 10.0 / (HALF - 1), 0.0, rng, cross=k),
        seeds=30, extra_cols={"topology": "SBM (avg deg 10)"},
    )
    pd.concat([e1b_reg, e1b_sbm], ignore_index=True).to_csv(OUT / "E1b_regular.csv", index=False)

    # E2 - density sweep with fixed p_out / p_in = 0.01
    def density_graph(c, rng):
        p_in = c / (HALF * (1 + RATIO))
        return two_blocks(HALF, p_in, RATIO * p_in, rng)

    e2 = run(2, "E2_density", "avg_degree", [6, 8, 12, 16, 24, 32, 48, 64, 96], density_graph, seeds=40)
    e2.to_csv(OUT / "E2_density.csv", index=False)

    # E3 - local perturbations on two G(100, 0.30) blocks joined by 5 edges
    def base_graph(rng):
        return two_blocks(HALF, P_IN, 0.0, rng, cross=BASE_CROSS)

    def with_tail(length, rng):
        A, y = base_graph(rng)
        return add_tail(A, y, length, rng)

    def with_shortcuts(k, rng):
        A, y = base_graph(rng)
        return add_cross_edges(A, y, k, rng), y

    e3a = run(3, "E3a_tail", "tail_length", [0, 1, 2, 4, 6, 8, 16, 32, 64], with_tail, seeds=30)
    e3a.to_csv(OUT / "E3a_tail.csv", index=False)

    e3b = run(4, "E3b_shortcuts", "extra_edges", [0, 5, 10, 15, 20, 30, 40, 60, 80, 100], with_shortcuts, seeds=30)
    e3b.to_csv(OUT / "E3b_shortcuts.csv", index=False)

    # E4 - scale-free Barabasi-Albert (m=3) with bridges placed on hubs, random nodes, or periphery
    ba_frames = []
    for b_idx, mode in enumerate(["hubs", "random", "periphery"]):
        df_m = run(
            40 + b_idx, f"E4_ba_bridges ({mode})", "k_cross", [5, 10, 20, 35, 50],
            lambda k, rng, m=mode: ba_two_blocks(HALF, 3, k, m, rng),
            seeds=30, extra_cols={"bridge_mode": mode},
        )
        ba_frames.append(df_m)
    pd.concat(ba_frames, ignore_index=True).to_csv(OUT / "E4_ba_bridges.csv", index=False)

    # E5 - asymmetric regimes where Rsym outperforms Lsym: size imbalance, core-periphery, density imbalance
    imb_frames = [
        run(50, "E5 size_imbalance (p_out=0.05)", "param", [10, 15, 20, 30, 45, 60, 100],
            lambda n1, rng: asymmetric_sbm(200 - int(n1), int(n1), 0.30, 0.30, 0.05, rng),
            seeds=30, extra_cols={"regime": "size_imbalance", "param_name": "n_small"}),
        run(51, "E5 size_imbalance (p_out=0.01)", "param", [10, 20, 40, 60, 100],
            lambda n1, rng: asymmetric_sbm(200 - int(n1), int(n1), 0.30, 0.30, 0.01, rng),
            seeds=30, extra_cols={"regime": "size_imbalance_p001", "param_name": "n_small"}),
        run(52, "E5 core_periphery", "param", [0.01, 0.03, 0.05, 0.08, 0.10],
            lambda po, rng: asymmetric_sbm(60, 140, 0.50, 0.05, float(po), rng),
            seeds=30, extra_cols={"regime": "core_periphery", "param_name": "p_out"}),
        run(53, "E5 density_imbalance", "param", [0.04, 0.08, 0.15, 0.25, 0.40],
            lambda p1, rng: asymmetric_sbm(100, 100, 0.40, float(p1), 0.04, rng),
            seeds=30, extra_cols={"regime": "density_imbalance", "param_name": "p1"}),
    ]
    pd.concat(imb_frames, ignore_index=True).to_csv(OUT / "E5_imbalance.csv", index=False)


if __name__ == "__main__":
    main()
