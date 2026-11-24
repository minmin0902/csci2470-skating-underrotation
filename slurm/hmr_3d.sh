#!/bin/bash
#SBATCH -J hmr_3d
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --exclude=gpu1505
#SBATCH --mem=32G
#SBATCH -t 06:00:00
#SBATCH -o logs/%x_%j.out
# 3D body from the video (4DHumans / HMR 2.0). Pilot: first 200 clips. Use "--limit 0" for all.
# Needs its own env (see scripts/data/extract_3d_hmr.py and README):  ~/hmr_env + ~/4D-Humans
module load python/3.11.11-5e66
source ~/hmr_env/bin/activate
cd ~/csci2470-skating-underrotation
python scripts/data/extract_3d_hmr.py --limit ${LIMIT:-200}
