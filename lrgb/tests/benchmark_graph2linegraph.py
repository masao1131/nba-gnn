# Benchmark: dense (upstream) vs sparse line-graph construction.
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch

from graphgps.loader.dataset.graph2linegraph import graph2LineGraph
from test_graph2linegraph import graph2LineGraph_reference, make_undirected


def random_regularish_pairs(n, avg_deg, seed=0):
    g = torch.Generator().manual_seed(seed)
    m = n * avg_deg // 2
    pairs = set()
    while len(pairs) < m:
        u = torch.randint(0, n, (m,), generator=g).tolist()
        v = torch.randint(0, n, (m,), generator=g).tolist()
        for a, b in zip(u, v):
            if a != b:
                pairs.add((min(a, b), max(a, b)))
    return sorted(pairs)[:m]


def bench(fn, x, edge_index, edge_attr, repeats=3):
    best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn(x, edge_index, edge_attr)
        best = min(best, time.perf_counter() - t0)
    return best


def main():
    for n in [150, 500, 2000, 5000]:
        pairs = random_regularish_pairs(n, avg_deg=4)
        x, edge_index, edge_attr = make_undirected(n, pairs)
        t_old = bench(graph2LineGraph_reference, x, edge_index, edge_attr)
        t_new = bench(graph2LineGraph, x, edge_index, edge_attr)
        mask_mb = (edge_index.shape[1] ** 2) / 1e6
        print(
            f"n={n} directed_edges={edge_index.shape[1]} "
            f"dense_mask={mask_mb:.1f}MB old={t_old*1000:.1f}ms "
            f"new={t_new*1000:.1f}ms speedup={t_old/t_new:.1f}x"
        )


if __name__ == "__main__":
    main()
