Frozen-model padding diagnostic, no training

Upload ONLY padding_probe.py and oscar_padding.sbatch beside run.py in:
/oscar/home/yluo122/ctrgcn_3d/
Keep all original files, runs/pilot/, and runs/init_xavier/ unchanged.
The test_padding_probe.py file is optional local wiring verification, not needed
for GPU inference. Do not overwrite your original README with this file.

Models: saved original raw TCN and saved64-channel Xavier CTR-GCN, seeds0/1.
Data: exact original validation clips only. No test arrays or test metrics.
For each model/seed: evaluate original225-frame padded input twice as a repeat
control, then append32 or64 zero frames and zero mask entries. All original
valid coordinates, masks and lengths remain identical; no temporal resampling.
Multiples of4 preserve the stride alignment of the two temporal downsamplers.

No optimizer, backward pass or parameter updates. Eval mode and no_grad are used.
Weights/BatchNorm buffers are checked unchanged after inference. Baseline
probabilities must match the previously saved val.csv within numerical tolerance.
References/source/data/weight hashes and exact val IDs are verified.
If any check fails, send the log rather than bypassing checks or deleting results.

In the currently activated (ctrgcn3d) Oscar terminal:
cd /oscar/home/yluo122/ctrgcn_3d
export CTR_PYTHON="$(command -v python)"
sbatch oscar_padding.sbatch

This requests1GPU,4CPUs,24GB host RAM,1hour LIMIT; it is not a predicted runtime.
No memory-training preflight or new training is needed. Submit only once.
Log:ctrpad-JOB_ID.log. Output:runs/padding_probe/.

Monitor (replace JOB_ID):
squeue -j JOB_ID
tail -n40 ctrpad-JOB_ID.log

After completion:
cat runs/padding_probe/summary.json
Download sensitivity.csv (compact per-model/seed/condition statistics) and
predictions.csv (per-clip probabilities/logits and effective lengths) to inspect.
Default output may not already exist; original training outputs are read-only.

Interpretation:
- mean/max absolute probability/logit shifts quantify sensitivity, not accuracy.
- fractions above0.01/0.05 are descriptive probability changes, not significance
  tests or universal failure thresholds. Compare against repeat-inference noise.
- TCN is a comparison model, not assumed padding-invariant.
- Additional padding changes tensor length beyond the original training layout.
  Sensitivity demonstrates a structural dependence on padded input length; it
  does not establish the impact within the original fixed225-frame training
  layout, prove the cause of poor val AP, or isolate BatchNorm from temporal
  relations/convolution boundary effects. A small shift does not exonerate
  training-time BatchNorm statistics either.
- No AP is computed or used to select a padding length/model here. No fix is
  applied automatically. Decide the next experiment only after seeing results.

Local status:3CPU unit checks and Slurm shell syntax passed. These used synthetic
inputs and untrained local weights, not your saved GPU checkpoints. Actual
trained-model diagnostic results are pending Oscar execution.
