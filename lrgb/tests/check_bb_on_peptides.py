# Compare old (dense) vs new (sparse) line-graph construction on real
# Peptides-func graphs, to see whether the bb-edge pairing differs.
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd
import torch
from ogb.utils import smiles2graph

from graphgps.loader.dataset.graph2linegraph import graph2LineGraph
from test_graph2linegraph import graph2LineGraph_reference

CSV = os.path.join(
    os.path.dirname(__file__), "..", "datasets",
    "peptides-functional_lg_bb", "raw", "peptide_multi_class_dataset.csv.gz",
)


def main(n=1000):
    df = pd.read_csv(CSV, nrows=n)
    differ = 0
    total_bb = 0
    differ_bb = 0
    for smiles in df["smiles"]:
        graph = smiles2graph(smiles)
        x = torch.tensor(graph["node_feat"])
        edge_index = torch.tensor(graph["edge_index"])
        edge_attr = torch.tensor(graph["edge_feat"])
        expected = graph2LineGraph_reference(x, edge_index, edge_attr)
        actual = graph2LineGraph(x, edge_index, edge_attr)
        if not torch.equal(expected[1], actual[1]):
            differ += 1
            exp_set = set(map(tuple, expected[1].tolist()))
            act_set = set(map(tuple, actual[1].tolist()))
            differ_bb += len(exp_set.symmetric_difference(act_set)) // 2
        # bb edges are the tail rows added after non-backtracking pairs;
        # count dangling nodes as their number.
        src = edge_index[0]
        _, counts = torch.unique(src, return_counts=True)
        total_bb += int((counts == 1).sum())
    print(f"graphs checked: {n}")
    print(f"graphs where lg_edge_idx_mask differs: {differ}")
    print(f"total bb edges: {total_bb}, differing bb pairs: {differ_bb}")


if __name__ == "__main__":
    main()
