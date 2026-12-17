# Fine-tuning RTMPose-x on 80 clips

Run the commands from the repository root. The [experiment summary](../../results/README.md#fine-tuning-rtmpose-x) reports a TCN comparison before and after fine-tuning, plus BiGRU and ST-GCN++ on the fine-tuned coordinates.

## Check the recorded results

This command reads [20 rows of saved scores](../../results/pose_ft80/scores.csv) using only the Python standard library. It checks the five seeds for each condition and prints the means, test AP standard deviations and paired change in TCN AP.

```bash
python scripts/pose_ft/compare.py --summary
```

## Rebuild the 2D predictions

The [reviewed data](../../dataset/ours/pose_ft80/) contains the final labels used in this run. Each line in `labels.jsonl` gives a clip, a one-based frame number, a review flag and 17 COCO points. A point is either an `[x, y]` pair in original image pixels or `null` for an ignored joint. On partially reviewed frames, only individually checked points have coordinates. The [pose split](../../dataset/ours/pose_ft80/pose_split.csv) records the expected counts per clip.

The full run used a CUDA GPU and Python 3.11. The pose steps require OpenCV, NumPy, PyTorch, torchvision, `onnx`, `onnx2torch`, `onnxruntime-gpu` and `rtmlib`. The classifier steps also use pandas and scikit-learn. Use the project's [data preparation steps](../../README.md#dataset-for-training) for the original clips and tracking outputs.

The videos, per-clip boxes and pretrained ONNX weights live outside the repository. The example below uses the original Oscar directory layout. Set the paths to your local copies and choose a fresh output directory. The RTMPose-x model uses 17 COCO joints and a 288 × 384 input.

```bash
DATA="$HOME/skate/data"
POSE="$HOME/skating_project/skating_pose_batch"
OUT="$HOME/skate/pose_ft80"
CSV=dataset/ours/clips.csv

python scripts/pose_ft/train.py --clips "$DATA/clips" --rtm "$DATA/joints_rtm" \
  --model "$POSE/models/rtmpose-x.onnx" --out "$OUT/model"

python scripts/data/extract_rtmpose_all.py --csv "$CSV" --clips "$DATA/clips" \
  --yolo "$DATA/joints" --judy "$POSE/results/clips" \
  --model "$OUT/model/rtmpose-x-ft.onnx" --out "$OUT/joints"

python scripts/data/pack_joints.py --csv "$CSV" --joints "$OUT/joints" \
  --out "$OUT" --name joints_25fps_rtmft.npz
```

The training script reads `box` and `kpts` from each pretrained per-clip NPZ. It saves the checkpoint with the lowest validation pixel error and exports the model to ONNX. Extraction can run in one process as shown, or in 15 separate jobs using `--nshards 15 --shard N` for N from 0 to 14. Finish every shard before packing. The recorded run packed 2,934 clips and 367,950 frames.

## Compare the classifiers

```bash
python scripts/pose_ft/compare.py --joints "$OUT/joints_25fps_rtmft.npz" --out "$OUT/scores.csv"
```

The script uses the [saved jump order and seeds](../../dataset/ours/pose_ft80/jump_split.json), the pretrained predictions in `dataset/ours/ablation/joints_25fps_rtm.npz` and the new predictions. It checks that pose training and validation programs do not appear in classifier validation or testing.

The [TCN](../models/tcn.py) uses batch size 64. [BiGRU and ST-GCN++](networks.py) use the implementations from this experiment, with gradient clipping at 1.0 and batch sizes 64 and 32 respectively. All runs use AdamW, learning rate 0.001, dropout 0.2, a maximum of 60 epochs and early stopping after 12 epochs without improvement in validation AP. Scores can vary across GPUs and library versions.
