#!/bin/bash
#SBATCH -J ffinterp
#SBATCH -c 12
#SBATCH --mem=64G
#SBATCH -t 03:00:00
#SBATCH -o logs/%x_%j.out
# Non-AI baseline: ffmpeg motion-compensated interpolation 25 -> 100 fps (CPU only).
# NOTE: filter settings here are the standard minterpolate defaults; check against the
#       original Oscar job script before reporting numbers from a re-run.
source slurm/env.sh
FF=$(python -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())")
mkdir -p clips_100
ls clips/*.mp4 | xargs -P 12 -I{} sh -c \
  'o=clips_100/$(basename {}); [ -s "$o" ] || "'"$FF"'" -loglevel error -y -i {} -vf "minterpolate=fps=100:mi_mode=mci" -c:v libx264 -an "$o"'
