#!/bin/bash
#SBATCH -J pose25
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --exclude=gpu1505
#SBATCH --mem=32G
#SBATCH -t 03:00:00
#SBATCH -o logs/%x_%j.out
# 2D pose + rotation count on the original 25 fps clips
source slurm/env.sh
python pilots/scripts/pilot_v4.py --clips clips.csv --clip_dir clips --out results_v4_25
