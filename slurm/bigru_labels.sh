#!/bin/bash
#SBATCH -J bigru_labels
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --exclude=gpu1503,gpu1505
#SBATCH -c 10
#SBATCH --mem=48G
#SBATCH -t 3:00:00
#SBATCH -o logs/%x_%j.out
# Finer labels for BiGRU (scripts/models/bigru_labels.py): binary vs ordinal target vs binary + ordinal head,
# 2D and 3D, 5 seeds each; two runs (5 seeds each) share the GPU at once. Summary at the end of this log (~15 min).
# Results: results/bigru_labels/. If the job stops, sbatch it again: finished runs are kept.
# From the repo root:
#   mkdir -p logs && sbatch slurm/bigru_labels.sh
source slurm/env.sh
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python -c "import torch; print('torch', torch.__version__, '| CUDA available:', torch.cuda.is_available())"
python scripts/models/bigru_labels.py --workers "${SLURM_CPUS_PER_TASK:-10}" "$@"
