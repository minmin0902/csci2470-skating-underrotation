#!/bin/bash
#SBATCH -J sam3d_3d
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --exclude=gpu1505
#SBATCH --mem=32G
#SBATCH -t 08:00:00
#SBATCH -o logs/%x_%j.out
# 3D body from the video with SAM 3D Body. Pilot: first 200 clips. "LIMIT=0 sbatch ..." for all.
# Needs its own env (~/sam3d_env) and the sam-3d-body repo (~/sam-3d-body), see README.
module load python/3.11.11-5e66
source ~/sam3d_env/bin/activate
REPO=~/csci2470-skating-underrotation
cd ~/sam-3d-body
export SAM3D_REPO=~/sam-3d-body PYTHONPATH=~/sam-3d-body:$PYTHONPATH
python $REPO/scripts/data/extract_3d_sam3db.py --limit ${LIMIT:-200}
