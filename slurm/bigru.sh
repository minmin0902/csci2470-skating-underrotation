#!/bin/bash
#SBATCH -J bigru
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --exclude=gpu1503,gpu1505
#SBATCH -c 6
#SBATCH --mem=32G
#SBATCH -t 4:00:00
#SBATCH -o logs/%x_%j.out
# BiGRU, the whole protocol on one GPU (scripts/models/bigru_sweep.py): val screen (6 settings x 2 inputs x 3 seeds,
# test not used), then the best val setting per input with 5 seeds on test, plus a matched plain-TCN rerun.
# Up to 6 runs share the GPU at once. If the job stops, sbatch it again: finished seeds are kept
# (so to run everything again from scratch, move results/bigru/ away first, or use --out).
# Results: results/bigru/ + results/preds/bigru_{2d,3d}.csv, summary at the end of this log (~15 min).
# From the repo root:
#   mkdir -p logs && sbatch slurm/bigru.sh
#   sbatch slurm/bigru.sh --out results/bigru_try2        # another output folder (predictions: bigru_try2_*.csv)
source slurm/env.sh
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python -c "import torch; print('torch', torch.__version__, '| CUDA available:', torch.cuda.is_available())"
python scripts/models/bigru_sweep.py all --workers "${SLURM_CPUS_PER_TASK:-6}" "$@"
