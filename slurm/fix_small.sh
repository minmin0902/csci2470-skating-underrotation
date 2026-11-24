#!/bin/bash
#SBATCH -J fix_small
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --exclude=gpu1505
#SBATCH --mem=32G
#SBATCH -t 04:00:00
#SBATCH -o logs/%x_%j.out
# Re-extract joints for clips where the skater was too small (no person in >20% of frames):
# bigger input (1280), then a 2x zoom pass on frames still missing. Then re-pack dataset/ours/.
source slurm/env.sh
D=~/skate/data
python - <<'PY' > $D/bad_clips.txt
import glob, os, numpy as np
for f in sorted(glob.glob(os.path.expanduser("~/skate/data/joints/*.npz"))):
    if np.isnan(np.load(f)["kpts"][:, 0, 0]).mean() > 0.2: print(os.path.basename(f)[:-4])
PY
echo "$(wc -l < $D/bad_clips.txt) clips to redo"
python scripts/data/extract_joints.py --names_file $D/bad_clips.txt --overwrite --imgsz 1280 --zoom
python scripts/data/pack_joints.py
