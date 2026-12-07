#!/bin/bash
#SBATCH -J land100_sam3d
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --exclude=gpu1503,gpu1505
#SBATCH --mem=32G
#SBATCH -t 10:00:00
#SBATCH --array=0-7
#SBATCH -o logs/%x_%A_%a.out
# SAM 3D Body on the 100 fps landing crops, 8 jobs (~360 clips, ~3 h each). PHASE=1: every second frame (50 fps),
# PHASE=2: the rest (100 fps). Started by slurm/land100_all.sh. If a job dies, sbatch it again: finished frames are skipped.
module load python/3.11.11-5e66
source ~/sam3d_env/bin/activate
REPO=~/csci2470-skating-underrotation
cd ~/sam-3d-body
export SAM3D_REPO=~/sam-3d-body PYTHONPATH=~/sam-3d-body:$PYTHONPATH
python $REPO/scripts/data/extract_3d_landing.py --phase ${PHASE:-1} --shard $SLURM_ARRAY_TASK_ID --nshards 8
