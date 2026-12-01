#!/bin/bash
#SBATCH --job-name=ctr3d
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=ctr3d-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
# Submit after activating the same CUDA Python environment used for TCN.
# Pin the activated interpreter before sbatch via CTR_PYTHON.
: "${CTR_PYTHON:?Set CTR_PYTHON to the activated Python executable before sbatch}"
"$CTR_PYTHON" -c 'import torch; print(torch.__version__,torch.cuda.is_available()); assert torch.cuda.is_available(), "CUDA PyTorch required"'
"$CTR_PYTHON" gpu_preflight.py
"$CTR_PYTHON" run.py --device cuda --batch 64 --extend-if-promising --resume
