#!/bin/bash
#SBATCH -J cut_all
#SBATCH -c 4
#SBATCH --mem=8G
#SBATCH -t 06:00:00
#SBATCH -o logs/%x_%j.out
# Cut every solo jump (CPU only). Safe to re-submit: finished clips are skipped.
source slurm/env.sh
python scripts/data/make_clips_finefs.py
