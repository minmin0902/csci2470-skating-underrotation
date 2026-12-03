#!/bin/bash
#SBATCH -J combos_sam3d
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --exclude=gpu1503,gpu1505
#SBATCH --mem=32G
#SBATCH -t 10:00:00
#SBATCH --array=0-11
#SBATCH -o logs/%x_%A_%a.out
# SAM 3D Body on the combination clips, 12 jobs (~105 clips, ~3 h each). Started by slurm/combos_all.sh.
# Under-rotated combinations are first in every job. If a job dies, sbatch this again: finished clips are skipped.
module load python/3.11.11-5e66
source ~/sam3d_env/bin/activate
REPO=~/csci2470-skating-underrotation; D=~/skate/data
cd ~/sam-3d-body
export SAM3D_REPO=~/sam-3d-body PYTHONPATH=~/sam-3d-body:$PYTHONPATH
python $REPO/scripts/data/extract_3d_sam3db.py --csv $D/clips_combos.csv --clip_dir $D/clips_combos \
    --joints2d $D/joints_combos --out $D/joints3d_sam3db_combos --shard $SLURM_ARRAY_TASK_ID --nshards 12
