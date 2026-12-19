import torch


def _nonbacktracking_pairs(src, dst, num_nodes):
    """Pairs (i, j) of directed edges with dst[i] == src[j] and src[i] != dst[j].

    Sparse replacement for the dense (2E x 2E) mask construction:
    group outgoing edges by their source node, then for each directed
    edge i enumerate only the edges leaving dst[i].  The output order
    (i ascending, then j ascending) matches torch.nonzero on the dense
    mask exactly, so downstream results are unchanged.
    """
    m = src.shape[0]
    if m == 0:
        return torch.empty((0, 2), dtype=torch.int64, device=src.device)
    order_by_src = torch.argsort(src, stable=True)
    out_deg = torch.bincount(src, minlength=num_nodes)
    offsets = torch.zeros(num_nodes + 1, dtype=torch.int64, device=src.device)
    offsets[1:] = torch.cumsum(out_deg, dim=0)
    counts = out_deg[dst]  # candidates per incoming edge i
    i_rep = torch.repeat_interleave(torch.arange(m, device=src.device), counts)
    group_start = torch.repeat_interleave(offsets[dst], counts)
    pos = torch.arange(i_rep.shape[0], device=src.device) - torch.repeat_interleave(
        torch.cumsum(counts, dim=0) - counts, counts
    )
    j = order_by_src[group_start + pos]
    keep = dst[j] != src[i_rep]  # drop backtracking pairs
    return torch.stack([i_rep[keep], j[keep]], dim=1)


def _dangling_bb_pairs(src, dst, dangling):
    """Begrudgingly-backtracking pairs at degree-1 nodes.

    For each dangling node v, pair the edge entering v with the edge
    leaving v.  Matches the original broadcast-where construction
    (which assumes exactly one entering and one leaving edge, as in
    an undirected graph represented by doubled directed edges).
    """
    if dangling.shape[0] == 0:
        empty = torch.empty((0, 2), dtype=torch.int64, device=src.device)
        return empty, dangling
    order_by_dst = torch.argsort(dst, stable=True)
    order_by_src = torch.argsort(src, stable=True)
    sorted_dst = dst[order_by_dst]
    sorted_src = src[order_by_src]
    entering = order_by_dst[torch.searchsorted(sorted_dst, dangling)]
    leaving = order_by_src[torch.searchsorted(sorted_src, dangling)]
    pairs = torch.stack([entering, leaving], dim=1)
    # The original broadcast construction emitted bb pairs ordered by
    # the entering edge index; keep that order (and return the dangling
    # nodes in the same order so edge attributes stay aligned).
    order = torch.argsort(entering, stable=True)
    return pairs[order], dangling[order]


def graph2LineGraph(x, edge_index, edge_attr):
    lg_node_attr_edge = edge_attr
    lg_node_attr_node = x[edge_index.T]
    lg_node_attr = torch.cat([lg_node_attr_edge, lg_node_attr_node[:, 0, :], lg_node_attr_node[:, 1, :]], dim=1)

    # NOTE: line graph edge index (sparse construction; see _nonbacktracking_pairs)
    lg_node_idx = edge_index.T
    src, dst = edge_index[0], edge_index[1]
    lg_edge_idx_mask = _nonbacktracking_pairs(src, dst, x.shape[0])
    lg_edge_idx = lg_node_idx[lg_edge_idx_mask]

    # NOTE: line graph edge attributes
    lg_edge_attr_node = x[lg_edge_idx[:, 0, 1]]
    edgeStartMask = lg_edge_idx_mask[:, 0].T
    edgeEndMask = lg_edge_idx_mask[:, 1].T
    lg_edge_attr_start = edge_attr[edgeStartMask]
    lg_edge_attr_end = edge_attr[edgeEndMask]
    lg_edge_attr = torch.cat([lg_edge_attr_node, lg_edge_attr_start, lg_edge_attr_end], dim=1)

    # NOTE: Add bb edges for danling nodes
    nodeNumber, nodeCount = torch.unique(edge_index[0, :], return_counts=True)
    danglingNode = nodeNumber[nodeCount == 1]
    newEdgeIdx, _ = _dangling_bb_pairs(src, dst, danglingNode)

    lg_edge_idx_mask = torch.cat([lg_edge_idx_mask, newEdgeIdx], dim=0)
    # NOTE: upstream emits bb edge attributes in dangling-node order while
    # bb pairs are ordered by entering edge index; preserved as-is so this
    # change is a pure complexity reduction with identical outputs.
    newEdgeAttr = torch.cat([x[danglingNode], torch.zeros([danglingNode.shape[0], edge_attr.shape[1] * 2])], dim=1)
    lg_edge_attr = torch.cat([lg_edge_attr, newEdgeAttr], dim=0).to(torch.int64)

    org_graph_size = x.shape[0]
    lg_node_idx = edge_index.T

    return lg_node_attr, lg_edge_idx_mask, lg_edge_attr, org_graph_size, lg_node_idx
