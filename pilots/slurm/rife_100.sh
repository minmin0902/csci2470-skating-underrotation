#!/bin/bash
#SBATCH -J rife
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --exclude=gpu1505
#SBATCH --mem=32G
#SBATCH -t 08:00:00
#SBATCH -o logs/%x_%j.out
# RIFE 25 -> 100 fps, then pose + count on the interpolated clips
source slurm/env.sh
python pilots/scripts/rife_interp.py --src clips --names_from clips --out clips_rife
python pilots/scripts/pilot_v4.py --clips clips.csv --clip_dir clips_rife --out results_v4_rife
