#!/bin/bash
#SBATCH -J joints
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --exclude=gpu1505
#SBATCH --mem=32G
#SBATCH -t 12:00:00
#SBATCH -o logs/%x_%j.out
# 17 joints per frame for every clip. Safe to re-submit: finished clips are skipped.
source slurm/env.sh
python scripts/data/extract_joints.py
