#!/bin/bash
# More frames in the FIRST half of the flight (the landing window only starts 6 frames before the flight peak).
# Run with bash:   bash slurm/flight100_all.sh [job id of the 50 fps landing step, default 10113217] [job id of the 100 fps landing step, default 10113218]
#   1. RIFE on frames peak-14 ... peak-6 of every solo jump      -> ~/skate/data/clips_flight100   (starts when the 50 fps landing step is done)
#   2. SAM 3D Body on every second frame (50 fps), 8 jobs        -> ~/skate/data/joints3d_flight100
# The 100 fps landing step is moved behind step 2, so this goes first on the 2 GPUs.
cd ~/csci2470-skating-underrotation; mkdir -p logs
A=${1:-10113217}; B=${2:-10113218}
j1=$(sbatch --parsable -d afterany:$A -J flight100_rife -p gpu --gres=gpu:1 --exclude=gpu1503,gpu1505 --mem=32G -t 4:00:00 --array=0-1 -o logs/%x_%A_%a.out \
     --wrap "source slurm/env.sh; python scripts/data/rife_landing.py --before 14 --after -5 --out ~/skate/data/clips_flight100 --shard \$SLURM_ARRAY_TASK_ID/2")
j2=$(sbatch --parsable -d afterok:$j1 --export=ALL,PHASE=1 slurm/flight100_sam3d.sh)
echo "submitted: rife (first half of the flight) $j1 -> sam3d 50 fps $j2"
scontrol update JobId=$B Dependency=afterany:$j2 && echo "100 fps landing step $B now waits for $j2" \
  || { scontrol hold $B && echo "could not change the order, so $B is on hold (start it later with: scontrol release $B)"; }
