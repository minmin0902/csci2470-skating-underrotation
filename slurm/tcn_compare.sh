#!/bin/bash
#SBATCH -J tcn_compare
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --exclude=gpu1503,gpu1505
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 3:00:00
#SBATCH -o logs/%x_%j.out
# Same TCN on every joints file (final + ablation/), all trained/tested on the clips that exist in all of them.
# Results: results/cmp/tcn_<file>.json, summary at the end of this log.
source slurm/env.sh
mkdir -p results/cmp
ALL=$(cd dataset/ours && ls joints_25fps_final.npz joints3d_sam3db.npz ablation/joints_25fps.npz ablation/joints_25fps_fixed.npz ablation/joints_25fps_rtm.npz ablation/joints3d_finefs.npz 2>/dev/null | xargs -n1 basename)
echo "files: $ALL"
for J in $ALL; do
  python scripts/models/tcn.py --joints $J --same_clips_as $ALL --out results/cmp/tcn_${J%.npz}.json > results/cmp/log_${J%.npz}.txt 2>&1
done
echo; echo "=== summary (PR-AUC is the main number) ==="
for J in $ALL; do echo "--- $J"; grep -A1 "TCN (mean" results/cmp/log_${J%.npz}.txt; done
grep -h "always ok\|jump-type" results/cmp/log_joints_25fps.txt
