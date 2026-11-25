#!/bin/bash
#SBATCH -J sam3d_all
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --exclude=gpu1505
#SBATCH --mem=32G
#SBATCH -t 10:00:00
#SBATCH --array=0-14
#SBATCH -o logs/%x_%A_%a.out
# SAM 3D Body on ALL clips, split into 15 jobs that run at the same time (~200 clips, ~4 h each).
# Clips already done (the 200-clip pilot) are skipped. If a job dies, just sbatch this again: it continues.
# After all 15 finish:  python scripts/data/pack_sam3d.py
module load python/3.11.11-5e66
source ~/sam3d_env/bin/activate
REPO=~/csci2470-skating-underrotation
cd ~/sam-3d-body
export SAM3D_REPO=~/sam-3d-body PYTHONPATH=~/sam-3d-body:$PYTHONPATH
python $REPO/scripts/data/extract_3d_sam3db.py --shard $SLURM_ARRAY_TASK_ID --nshards 15
