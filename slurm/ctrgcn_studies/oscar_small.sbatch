#!/bin/bash
#SBATCH --job-name=ctrsmall
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=ctrsmall-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
: "${CTR_PYTHON:?Set CTR_PYTHON to your activated Python executable before sbatch}"
"$CTR_PYTHON" -c 'import torch,numpy,pandas,sklearn; print(torch.__version__,torch.cuda.is_available()); assert torch.cuda.is_available(); print(torch.cuda.get_device_name())'
"$CTR_PYTHON" gpu_preflight.py
"$CTR_PYTHON" run_small_only.py --device cuda
