#!/bin/bash
#SBATCH -J small_clips
#SBATCH -c 8
#SBATCH --mem=8G
#SBATCH -t 03:00:00
#SBATCH -o logs/%x_%j.out
# Small 480p copies of the test clips + one zip, so teammates can watch jumps for error analysis.
source slurm/env.sh
D=~/skate/data
FF=$(python -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())")
mkdir -p $D/test_clips_small
python -c "import pandas as pd; c=pd.read_csv('$D/clips.csv'); print('\n'.join(c[c.split=='test'].name))" > $D/test_names.txt
cat $D/test_names.txt | xargs -P 8 -I{} sh -c \
  'o='$D'/test_clips_small/{}.mp4; [ -s "$o" ] || "'"$FF"'" -loglevel error -y -i '$D'/clips/{}.mp4 -vf scale=-2:480 -c:v libx264 -preset veryfast -crf 28 -an "$o"'
cp $D/clips.csv $D/test_clips_small/
cd $D && rm -f test_clips_small.zip && python -c "import shutil; shutil.make_archive('test_clips_small','zip','.','test_clips_small')"
ls $D/test_clips_small/*.mp4 | wc -l; du -sh $D/test_clips_small.zip
