#!/bin/bash
#SBATCH -J rtmpose_all
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --exclude=gpu1503,gpu1505
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 4:00:00
#SBATCH --array=0-14
#SBATCH -o logs/%x_%A_%a.out
# RTMPose-x on every frame of every clip, 15 jobs at once (~200 clips each).
# Uses the .venv + models from Judy's pose-recovery package (~/skating_project/skating_pose_batch).
# Clips already done are skipped, so if a job dies just sbatch this again (the whole thing).
# After all 15 finish:  python scripts/data/pack_joints.py --joints ~/skate/data/joints_rtm --name joints_25fps_rtm.npz   # -> dataset/ours/ablation/
module load python/3.11.11-5e66
POSE=~/skating_project/skating_pose_batch
export LD_LIBRARY_PATH="$(ls -d $POSE/.venv/lib/python3*/site-packages/nvidia/*/lib | paste -sd:):${LD_LIBRARY_PATH:-}"
cd ~/csci2470-skating-underrotation
$POSE/.venv/bin/python scripts/data/extract_rtmpose_all.py --shard $SLURM_ARRAY_TASK_ID --nshards 15
