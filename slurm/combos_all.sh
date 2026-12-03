#!/bin/bash
# Add the jump combinations (more under-rotated examples). Run with bash, not sbatch:   bash slurm/combos_all.sh
# It submits 3 steps, each one starts when the one before has finished:
#   1. cut the combination clips (train programs only)   -> ~/skate/data/clips_combos + clips_combos.csv
#   2. YOLO: skater box on every frame                    -> ~/skate/data/joints_combos
#   3. SAM 3D Body: 3D joints, 12 jobs                    -> ~/skate/data/joints3d_sam3db_combos
# When step 3 is done (it is fine to pack earlier, clips not finished yet are just left out):
#   source ~/sam3d_env/bin/activate
#   python scripts/data/pack_sam3d.py --csv ~/skate/data/clips_combos.csv --src ~/skate/data/joints3d_sam3db_combos \
#          --out dataset/ours/joints3d_sam3db_combos.npz
mkdir -p logs; D=~/skate/data
j1=$(sbatch --parsable -J combos_cut -c 4 --mem=8G -t 4:00:00 -o logs/%x_%j.out \
     --wrap "source slurm/env.sh; python scripts/data/make_clips_combos.py")
j2=$(sbatch --parsable -d afterok:$j1 -J combos_yolo -p gpu --gres=gpu:1 --exclude=gpu1503,gpu1505 --mem=32G -t 12:00:00 -o logs/%x_%j.out \
     --wrap "source slurm/env.sh; python scripts/data/extract_joints.py --csv $D/clips_combos.csv --clip_dir $D/clips_combos --out $D/joints_combos")
j3=$(sbatch --parsable -d afterok:$j2 slurm/combos_sam3d.sh)
echo "submitted: cut $j1 -> yolo $j2 -> sam3d $j3"
