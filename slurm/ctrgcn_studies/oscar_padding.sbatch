#!/bin/bash
#SBATCH --job-name=ctrpad
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=ctrpad-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
: "${CTR_PYTHON:?Set CTR_PYTHON to your activated Python executable}"
"$CTR_PYTHON" padding_probe.py --device cuda
