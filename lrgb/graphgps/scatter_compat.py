"""Compatibility shim for torch_scatter (Windows porting patch).

The official code imports scatter / scatter_add / scatter_mean /
scatter_max from torch_scatter, which has no wheel for
Windows + Python 3.14 + PyTorch 2.12. PyTorch Geometric ships an
equivalent scatter implementation (torch_geometric.utils.scatter)
that does not need torch_scatter, so this module re-exports the
torch_scatter API on top of it with identical semantics.
"""
import torch
from torch_geometric.utils import scatter as _pyg_scatter


def scatter(src, index, dim=-1, out=None, dim_size=None, reduce='sum'):
    if dim < 0:
        dim = src.dim() + dim
    if out is not None and dim_size is None:
        dim_size = out.size(dim)
    result = _pyg_scatter(src, index, dim=dim, dim_size=dim_size,
                           reduce=reduce)
    if out is None:
        return result
    if reduce in ('add', 'sum'):
        out.add_(result)
    else:
        out.copy_(result)
    return out


def scatter_add(src, index, dim=-1, out=None, dim_size=None):
    return scatter(src, index, dim=dim, out=out, dim_size=dim_size,
                   reduce='add')


def scatter_mean(src, index, dim=-1, out=None, dim_size=None):
    return scatter(src, index, dim=dim, out=out, dim_size=dim_size,
                   reduce='mean')


def scatter_max(src, index, dim=-1, out=None, dim_size=None):
    if dim < 0:
        dim = src.dim() + dim
    if out is not None and dim_size is None:
        dim_size = out.size(dim)
    values = _pyg_scatter(src, index, dim=dim, dim_size=dim_size,
                           reduce='max')
    # Reconstruct argmax (torch_scatter returns (values, argmax)).
    src_m = src.movedim(dim, 0)
    val_m = values.movedim(dim, 0)
    idx = index.view(-1, *([1] * (src.dim() - 1))).expand_as(src_m)
    gathered = torch.gather(val_m, 0, idx)
    is_max = src_m == gathered
    pos = torch.arange(src_m.size(0), device=src.device)
    pos = pos.view(-1, *([1] * (src.dim() - 1))).expand_as(src_m)
    pos_masked = torch.where(is_max, pos,
                             torch.full_like(pos, src_m.size(0)))
    argmax = _pyg_scatter(pos_masked, index, dim=0,
                           dim_size=values.size(dim), reduce='min')
    argmax = argmax.movedim(0, dim)
    if out is not None:
        out.copy_(values)
        values = out
    return values, argmax
