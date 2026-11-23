#!/bin/bash
#SBATCH -J rife_test
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --exclude=gpu1505
#SBATCH --mem=32G
#SBATCH -t 24:00:00
#SBATCH --array=0-3
#SBATCH -o logs/%x_%A_%a.out
# RIFE 25 -> 100 fps for the TEST split only, split over 4 GPUs. Re-submit to resume.
source slurm/env.sh
D=~/skate/data
python scripts/rife_interp.py --csv $D/clips.csv --split test --src $D/clips --out $D/clips_rife \
       --shard ${SLURM_ARRAY_TASK_ID}/4
