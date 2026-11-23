#!/bin/bash
#SBATCH -J joints_rife
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --exclude=gpu1505
#SBATCH --mem=32G
#SBATCH -t 24:00:00
#SBATCH -o logs/%x_%j.out
# 17 joints per frame on the RIFE 100 fps test clips, then pack them for GitHub.
source slurm/env.sh
D=~/skate/data
python scripts/extract_joints.py --csv $D/clips.csv --split test --clip_dir $D/clips_rife --out $D/joints_rife
python scripts/pack_joints.py --joints $D/joints_rife --split test --name joints_rife100_test.npz
