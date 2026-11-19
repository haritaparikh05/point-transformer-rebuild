# Point Transformer — Rebuild

Rebuilding the codebase for "Comprehensive Study and Analysis of Point Transformer for Point Cloud Data"
(Tuijin Jishu/Journal of Propulsion Technology, Vol. 44 No. 5, 2023) from scratch, since the original
codebase was lost. Only the paper survived.

## What this is

The paper's architecture (Figure 6) is implemented using the **offset-attention / neighbor-embedding**
design (PCT-style, Guo et al. 2021) as the technical reference:

- Input embedding (shared MLP on raw x,y,z)
- Neighbor embedding backbone (local kNN-based aggregation)
- 4 stacked offset-attention layers
- Concatenation + shared-MLP residual backbone
- Global max-pool feature
- Classification decoder: MLP(1024 → 512 → 256 → Nc), dropout 0.5, LeakyReLU, batchnorm

## Dataset

ModelNet10 (OFF CAD models), 3,991 train / 908 test, 10 classes.

## Target results (from the paper)

- ~92.40% test accuracy
- ~3.46% test loss

## Status

Work in progress — rebuilding step by step.