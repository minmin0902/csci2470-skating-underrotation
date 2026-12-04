#!/bin/bash
#SBATCH -J bigru_augment
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --exclude=gpu1503,gpu1505
#SBATCH -c 10
#SBATCH --mem=32G
#SBATCH -t 2:00:00
#SBATCH -o logs/%x_%j.out
# More augmentation for BiGRU (scripts/models/bigru_augment.py): mirror only vs + time stretch vs + rotation vs both,
# 2D and 3D, 5 seeds each; 10 seeds train at once on the one GPU. Summary at the end of this log (~10-15 min).
# Results: results/bigru_augment/. If the job stops, sbatch it again: finished variants are kept.
# From the repo root:
#   mkdir -p logs && sbatch slurm/bigru_augment.sh
source slurm/env.sh
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python -c "import torch; print('torch', torch.__version__, '| CUDA available:', torch.cuda.is_available())"
python scripts/models/bigru_augment.py --workers "${SLURM_CPUS_PER_TASK:-10}" "$@"
