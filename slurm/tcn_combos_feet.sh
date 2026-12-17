#!/bin/bash
#SBATCH --job-name=tcn_combos_feet
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit this job from the project repository root}"

# Use the Python environment you already use for TCN/BiGRU.
# Example: export TCN_ENV="$HOME/your_env/bin/activate" before sbatch.
# If unset, use the repository's existing slurm/env.sh unchanged.
if [[ -n "${TCN_PYTHON:-}" ]]; then
    : # Explicit interpreter from the already activated TCN/CTR environment.
elif [[ -n "${TCN_ENV:-}" ]]; then
    source "$TCN_ENV"
    TCN_PYTHON="$(command -v python)"
else
    source slurm/env.sh
    TCN_PYTHON="$(command -v python)"
fi
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export PYTHONUNBUFFERED=1
"$TCN_PYTHON" -c 'import torch, numpy, pandas, sklearn; assert torch.cuda.is_available(), "This interpreter cannot use the assigned GPU"; print(torch.__version__, torch.cuda.get_device_name())'
"$TCN_PYTHON" scripts/models/tcn_combos_feet.py --stage all --device cuda --seeds 5 \
    --out results/tcn_combos_feet
