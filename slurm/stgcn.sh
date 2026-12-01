#!/bin/bash
#SBATCH -J stgcn
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --exclude=gpu1503,gpu1505
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 3:00:00
#SBATCH -o logs/%x_%j.out
# ST-GCN++ (scripts/models/stgcn.py): final 2D joints, 5 seeds, team clip set.
# Results: results/stgcn_<joints>_<options>.json + results/preds/stgcn_<joints>_<options>.csv, summary at the end of this log.
# From the repo root:
#   mkdir -p logs && sbatch slurm/stgcn.sh                                # default run (the README row)
#   sbatch slurm/stgcn.sh --seeds 1 --feats j,b                           # extra options go straight to the script
#   sbatch slurm/stgcn.sh --seeds 1 --opt sgd --lr 0.1 --wd 5e-4 --cosine # PYSKL's optimizer
source slurm/env.sh
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python -c "import torch; print('torch', torch.__version__, '| CUDA available:', torch.cuda.is_available())"
python scripts/models/stgcn.py "$@"
