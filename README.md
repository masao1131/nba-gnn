# Non-Backtracking Graph Neural Network (fork)

This is a fork of the official implementation of "Non-backtracking Graph Neural Networks" (Park et al., TMLR 2024, arXiv:2310.07430): https://github.com/seonghyun26/nba-gnn

The goal of this fork is to reproduce the official Peptides-func result on a modern stack and then explore improvements informed by graph zeta function theory (closed-walk counts, learnable backtracking weight, resolvent propagation).

## Changes from upstream

1. **Compatibility patches** (no change to model, hyperparameters, splits, or preprocessing semantics):
   - Runs on Windows 11 / Python 3.14 / PyTorch 2.12 (CUDA 13.2) / PyG 2.8, instead of the original Linux conda environment (Python 3.9 / CUDA 11.1).
   - `graphgps/scatter_compat.py`: shim replacing `torch_scatter` (no wheels for this stack) with PyG's built-in scatter ops.
   - GraphGym / torchmetrics API updates, `torch.load(..., weights_only=False)` for locally generated caches, etc.
2. **Bug fix**: `peptides_functional_lg_bb.py` never called the line-graph conversion (`graph2LineGraph`), so a fresh clone crashed during training. The conversion is now wired into `process()`, mirroring `peptides_functional_lg.py`. (The upstream authors likely had a correctly converted local cache, so the missing call never surfaced.)

## Reproduction result (Peptides-func)

Official config `lrgb/configs/NBA/best/peptides-func_lg_bb-GCN.yaml`, run as-is except `wandb.use False` and `num_workers 0`:

| | Test AP |
|---|---|
| Paper (NBA-GCN + LapPE) | 0.7207 |
| This fork (single seed, best epoch 255, val AP 0.7204) | 0.7183 |

Hardware: RTX 4050 Laptop GPU (6 GB), about 1.44 h for 300 epochs.

## How to run

```powershell
cd lrgb
uv venv --python 3.14
.venv\Scripts\Activate.ps1
uv pip install torch --index-url https://download.pytorch.org/whl/cu132
uv pip install torch_geometric numpy pandas scikit-learn scipy tqdm yacs einops torchmetrics performer-pytorch ogb rdkit wandb tensorboardX
python -u main.py --cfg configs/NBA/best/peptides-func_lg_bb-GCN.yaml wandb.use False num_workers 0
```

---

## Original README

This repository contains the official implementation of the 'Non-Backtracking Graph Neural Network.'
Our code evaluates the performance of NBA-GNNs on various benchmarks, including graph classification, graph regression, and node classification tasks.
We have organized the code into two parts: one for the Long-Range Graph Benchmark (LRGB) and the other for citation networks and heterophilic datasets.
Please be aware that different environment requirements apply to each dataset.

This codebase is written for python3. To install requirements, you need to choose one of the folders and run:

```setup
conda env create --file env.yaml
```

## Training

To train the model please run:

```
python main.py
```

## Contributing

This project is licensed under the terms of the MIT license.
