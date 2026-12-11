"""Runs the synthetic experiments E1-E3 and writes one CSV per experiment to results/.

Run:  python run_experiments.py        (takes a few minutes)

Every setting is repeated on SEEDS independent random graphs. The random generator is
seeded from (experiment number, setting number, repetition), so the results are reproducible.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from reslap import analyse
from graphs import two_blocks, add_cross_edges, add_tail

HALF = 100      # vertices per community
SEEDS = 50      # random graphs per setting
OUT = Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)


def run(exp_id, name, knob, values, make):
    """For every value of the knob, draw SEEDS graphs with make(value, rng) and analyse them."""
    rows = []
    for i, value in enumerate(values):
        for seed in range(SEEDS):
            rng = np.random.default_rng([exp_id, i, seed])
            A, y = make(value, rng)
            rows.append({knob: value, "seed": seed, **analyse(A, y)})
        print(f"{name}: {knob} = {value} done", flush=True)
    pd.DataFrame(rows).to_csv(OUT / f"{name}.csv", index=False)


# E1 - community separation: p_in fixed, p_out grows until the communities disappear.
P_IN = 0.3
run(1, "E1_separation", "p_out",
    [0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3],
    lambda p_out, rng: two_blocks(HALF, P_IN, p_out, rng))


# E2 - density: the ratio p_out / p_in stays at 0.01 and the average degree c changes.
RATIO = 0.01
def density_graph(c, rng):
    p_in = c / (HALF * (1 + RATIO))          # average degree = HALF * (p_in + p_out)
    return two_blocks(HALF, p_in, RATIO * p_in, rng)

run(2, "E2_density", "avg_degree", [6, 8, 12, 16, 24, 32, 48, 64, 96], density_graph)


# E3 - a small number of unusual edges, added to a base graph on which every method is perfect:
#      two G(100, 0.3) communities joined by exactly 5 edges.
BASE_CROSS = 5
def base_graph(rng):
    return two_blocks(HALF, P_IN, 0.0, rng, cross=BASE_CROSS)

def with_tail(length, rng):                  # (a) a path of `length` vertices hanging off one vertex
    A, y = base_graph(rng)
    return add_tail(A, y, length, rng)

def with_shortcuts(k, rng):                  # (b) k extra edges between the communities
    A, y = base_graph(rng)
    return add_cross_edges(A, y, k, rng), y

run(3, "E3a_tail", "tail_length", [0, 1, 2, 3, 4, 5, 6, 8], with_tail)
run(4, "E3b_shortcuts", "extra_edges", [0, 5, 10, 15, 20, 30, 40, 60, 80, 100], with_shortcuts)
