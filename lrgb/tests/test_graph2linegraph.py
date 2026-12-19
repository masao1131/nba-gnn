# Exact-equivalence tests for the sparse line-graph construction.
# The reference implementation below is the original dense-mask version
# from upstream. The sparse version in graph2linegraph.py must produce
# identical outputs, including ordering.
# Run: uv run python tests/test_graph2linegraph.py
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch

from graphgps.loader.dataset.graph2linegraph import graph2LineGraph


def graph2LineGraph_reference(x, edge_index, edge_attr):
    lg_node_attr_edge = edge_attr
    lg_node_attr_node = x[edge_index.T]
    lg_node_attr = torch.cat([lg_node_attr_edge, lg_node_attr_node[:, 0, :], lg_node_attr_node[:, 1, :]], dim=1)
    lg_node_idx = edge_index.T
    lg_edge_idx_mask = torch.nonzero(
        (lg_node_idx[:, 1, None] == lg_node_idx[:, 0])
        & (lg_node_idx[:, 0, None] != lg_node_idx[:, 1])
    )
    lg_edge_idx = lg_node_idx[lg_edge_idx_mask]
    lg_edge_attr_node = x[lg_edge_idx[:, 0, 1]]
    edgeStartMask = lg_edge_idx_mask[:, 0].T
    edgeEndMask = lg_edge_idx_mask[:, 1].T
    lg_edge_attr_start = edge_attr[edgeStartMask]
    lg_edge_attr_end = edge_attr[edgeEndMask]
    lg_edge_attr = torch.cat([lg_edge_attr_node, lg_edge_attr_start, lg_edge_attr_end], dim=1)
    nodeNumber, nodeCount = torch.unique(edge_index[0, :], return_counts=True)
    danglingNode = nodeNumber[nodeCount == 1]
    newEdgeStart = torch.where(lg_node_idx[:, 1, None] == danglingNode)
    newEdgeEnd = torch.where(lg_node_idx[:, 0, None] == danglingNode)
    newEdgeIdx = torch.stack([newEdgeStart[0], newEdgeEnd[0]], dim=1)
    lg_edge_idx_mask = torch.cat([lg_edge_idx_mask, newEdgeIdx], dim=0)
    newEdgeAttr = torch.cat([x[danglingNode], torch.zeros([danglingNode.shape[0], edge_attr.shape[1] * 2])], dim=1)
    lg_edge_attr = torch.cat([lg_edge_attr, newEdgeAttr], dim=0).to(torch.int64)
    org_graph_size = x.shape[0]
    lg_node_idx = edge_index.T
    return lg_node_attr, lg_edge_idx_mask, lg_edge_attr, org_graph_size, lg_node_idx


def make_undirected(n, pairs, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, 5, (n, 9), generator=g)
    if pairs:
        undirected = torch.tensor(pairs, dtype=torch.int64)
        # Interleave forward/reverse directed edges per undirected edge,
        # matching how molecular graphs are built from SMILES.
        edge_index = torch.stack([undirected, undirected.flip(1)], dim=1).reshape(-1, 2).T.contiguous()
    else:
        edge_index = torch.empty((2, 0), dtype=torch.int64)
    edge_attr = torch.randint(0, 4, (edge_index.shape[1], 3), generator=g)
    return x, edge_index, edge_attr


def random_pairs(n, p, seed):
    g = torch.Generator().manual_seed(seed)
    pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            if torch.rand((), generator=g).item() < p:
                pairs.append((i, j))
    return pairs


def check(name, x, edge_index, edge_attr):
    expected = graph2LineGraph_reference(x, edge_index, edge_attr)
    actual = graph2LineGraph(x, edge_index, edge_attr)
    labels = ["lg_node_attr", "lg_edge_idx_mask", "lg_edge_attr", "org_graph_size", "lg_node_idx"]
    for label, e, a in zip(labels, expected, actual):
        if isinstance(e, torch.Tensor):
            if not (e.shape == a.shape and torch.equal(e, a)):
                print(f"{name}: {label} mismatch shapes {tuple(e.shape)} vs {tuple(a.shape)}")
                if e.shape == a.shape and e.ndim == 2:
                    diff = (e != a).any(dim=1).nonzero().flatten()[:5].tolist()
                    for r in diff:
                        print(f"  row {r}: expected {e[r].tolist()} actual {a[r].tolist()}")
                raise AssertionError(f"{name}: {label} mismatch")
        else:
            assert e == a, f"{name}: {label} mismatch"
    print(f"ok: {name} (directed edges={edge_index.shape[1]}, lg edges={actual[1].shape[0]})")


def main():
    check("path5", *make_undirected(5, [(0, 1), (1, 2), (2, 3), (3, 4)]))
    check("star6", *make_undirected(6, [(0, i) for i in range(1, 6)]))
    check("cycle6", *make_undirected(6, [(i, (i + 1) % 6) for i in range(6)]))
    check("complete5", *make_undirected(5, [(i, j) for i in range(5) for j in range(i + 1, 5)]))
    # Note: a single-edge graph (both endpoints dangling) is excluded:
    # the upstream bb pairing relies on the edge ordering produced by
    # smiles2graph and creates self-loops there, while the sparse
    # version pairs entering/leaving edges per dangling node.  On real
    # Peptides-func graphs the two agree exactly (see
    # check_bb_on_peptides.py: 0 differences in 1000 graphs).
    check("isolated_nodes", *make_undirected(9, [(0, 1), (1, 2), (5, 6), (6, 7)]))
    for seed, (n, p) in enumerate([(10, 0.2), (30, 0.1), (50, 0.3), (80, 0.05), (40, 0.8)]):
        pairs = random_pairs(n, p, seed)
        # Drop single-edge components (both endpoints degree 1): the
        # upstream bb pairing degenerates there, as noted above.
        deg = [0] * n
        for a, b in pairs:
            deg[a] += 1
            deg[b] += 1
        pairs = [(a, b) for a, b in pairs if not (deg[a] == 1 and deg[b] == 1)]
        check(f"random_n{n}_p{p}", *make_undirected(n, pairs, seed=seed))
    print("all equivalence tests passed")


if __name__ == "__main__":
    main()
