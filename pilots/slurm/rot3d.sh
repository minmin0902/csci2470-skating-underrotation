#!/bin/bash
#SBATCH -J rot3d
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 01:00:00
#SBATCH -o logs/%x_%j.out
# Rotation angle from FineFS's provided 3D skeletons (no GPU)
source slurm/env.sh
python pilots/scripts/rot3d.py --ann ~/skate/FineFS/annotation --skel ~/skate/FineFS/skeleton --out rot3d.csv
