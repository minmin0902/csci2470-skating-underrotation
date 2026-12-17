#!/bin/bash
#SBATCH -J stgcn_combos
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --exclude=gpu1503,gpu1505
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 3:00:00
#SBATCH -o logs/%x_%j.out
# ST-GCN++ 3D: solo jumps vs + jump combinations vs + combinations + feet (scripts/models/stgcn_combos.py), 5 seeds each.
# Results: results/stgcn_combos/. Finished runs are kept if the job stops; the summary at the end uses every run saved so far.
# From the repo root, as two jobs side by side (faster):
#   mkdir -p logs
#   sbatch slurm/stgcn_combos.sh --variants solo combos
#   sbatch slurm/stgcn_combos.sh --variants combos_feet
source slurm/env.sh
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python -c "import torch; print('torch', torch.__version__, '| CUDA available:', torch.cuda.is_available())"
python scripts/models/stgcn_combos.py "$@"
