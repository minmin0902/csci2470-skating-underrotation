#!/bin/bash
# Reserve the checks for when the 50 fps joints are done (job 10113217). CPU only, so it does not wait for a GPU.
#   bash slurm/after_50fps.sh [job id of the 50 fps step]
#   1. pack the landing joints   2. turn_check.py (25 vs 50 fps turn count)   3. bigru_fps.py with 17 and with 23 joints
cd ~/csci2470-skating-underrotation
J=${1:-10113217}
sbatch -d afterany:$J -p batch -c 16 --mem=32G -t 8:00:00 -J after50 -o logs/%x_%j.out --wrap "source slurm/env.sh; \
cd scripts/data && python pack_landing.py && python turn_check.py; cd ../..; \
python scripts/models/bigru_fps.py --variants '25 fps' '25 fps, stretched' '50 fps'; \
python scripts/models/bigru_fps.py --variants '25 fps' '25 fps, stretched' '50 fps' --joints_n 23 --out results/fps_feet"
