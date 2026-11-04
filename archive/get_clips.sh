#!/bin/bash
# Cut each jump in clips.csv out of its YouTube video -> clips/<name>.mp4 (H.264, 720p max)
mkdir -p clips
FF=$(python -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())")
grep -v '^#' clips.csv | tail -n +2 | while IFS=, read -r name url start end jump rot; do
  [ -z "$name" ] && continue
  yt-dlp -q -f "bv*[height<=720][ext=mp4]/b[height<=720]" --ffmpeg-location "$FF" \
    --download-sections "*${start}-${end}" --force-keyframes-at-cuts \
    -o "clips/${name}_raw.%(ext)s" "$url" \
  && "$FF" -loglevel error -y -i clips/${name}_raw.* -c:v libx264 -an "clips/${name}.mp4" \
  && rm -f clips/${name}_raw.* && echo "ok   $name" || echo "FAIL $name"
done
ls clips
