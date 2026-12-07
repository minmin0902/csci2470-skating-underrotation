#!/bin/bash
# More frames around the landing (25 -> 100 fps with RIFE). Run with bash, not sbatch:   bash slurm/land100_all.sh
# It submits a short test and then 3 steps, each one starts when the one before has finished:
#   1. RIFE: flight + landing of every solo jump, cropped to the skater, 100 fps  -> ~/skate/data/clips_land100
#   2. SAM 3D Body on every second frame (50 fps), 8 jobs                         -> ~/skate/data/joints3d_land100
#   3. SAM 3D Body on the frames in between (100 fps), 8 jobs
# Pack any time (frames not done yet are left empty):   python scripts/data/pack_landing.py
mkdir -p logs
# step 0: the whole chain on 4 clips (~5 min), so a mistake shows up now and not after hours.  Look at logs/land100_test_*.out
j0=$(sbatch --parsable -J land100_test -p gpu --gres=gpu:1 --exclude=gpu1503,gpu1505 --mem=32G -t 0:30:00 -o logs/%x_%j.out \
     --wrap "set -e; source slurm/env.sh; python scripts/data/rife_landing.py --limit 4; deactivate; source ~/sam3d_env/bin/activate; export SAM3D_REPO=~/sam-3d-body PYTHONPATH=~/sam-3d-body:\$PYTHONPATH; cd ~/sam-3d-body; python ~/csci2470-skating-underrotation/scripts/data/extract_3d_landing.py --phase 1; python ~/csci2470-skating-underrotation/scripts/data/extract_3d_landing.py --phase 2 --limit 1; ls ~/skate/data/joints3d_land100 | wc -l")
j1=$(sbatch --parsable -d afterok:$j0 -J land100_rife -p gpu --gres=gpu:1 --exclude=gpu1503,gpu1505 --mem=32G -t 8:00:00 --array=0-1 -o logs/%x_%A_%a.out \
     --wrap "source slurm/env.sh; python scripts/data/rife_landing.py --shard \$SLURM_ARRAY_TASK_ID/2")
j2=$(sbatch --parsable -d afterok:$j1 --export=ALL,PHASE=1 slurm/land100_sam3d.sh)
j3=$(sbatch --parsable -d afterany:$j2 --export=ALL,PHASE=2 slurm/land100_sam3d.sh)
echo "submitted: test $j0 -> rife $j1 -> sam3d 50 fps $j2 -> sam3d 100 fps $j3"
