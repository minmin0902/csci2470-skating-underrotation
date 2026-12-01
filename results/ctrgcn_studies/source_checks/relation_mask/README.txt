CTR-GCN temporal-relation masked mean: diagnostic then fresh two-seed pilot

STATUS:4 local CPU checks passed; no actual GPU diagnostic or real-data training
result from this modified model has been produced. Synthetic scores are wiring
checks only, not performance. No improvement is guaranteed.

Upload these FIVE NEW files beside the ORIGINAL run.py on Oscar:
ctrgcn_relation_core.py
model_relation_adapter.py
probe_relation_mask.py
run_relation_mask.py
oscar_relation_mask.sbatch
Destination:/oscar/home/yluo122/ctrgcn_3d/
Do not replace run.py, model_adapter.py, coco_graph.py, vendor/, project/, old
patch files or old results. Do not replace your package README with this file.
The optional test_relation_mask.py and validation.json need not be uploaded.

ONE experimental change vs64-channel Xavier CTR:
conv1/conv2 time means inside CTRGC graph-relation calculation now exclude
invalid temporal positions. The mask is passed through each block; valid prefix
lengths are rounded up after strides at blocks5/8. All parameter names/shapes,
64-channel width, depth, graph, BatchNorm, temporal convolution, final pooling,
dropout0, Xavier classifier+zero bias, AdamW lr0.001/wd0.001, batch64,
max60epochs, patience12 and mirror augmentation are unchanged.
This is not a full padding-aware backbone. BatchNorm statistics and temporal
convolution boundary effects can still depend on padding.

One GPU job performs these stages IN ORDER:
1. Frozen checkpoint diagnostic on val only. Reads saved64-channel Xavier CTR
   seeds0/1 and saved TCN references. Reports original and modified CTR using
   EXACTLY THE SAME saved weights, not a new checkpoint. Base225-frame input,
   plus32/64 zero frames with zero mask; all valid input values remain intact.
   Repeat baseline predictions test numerical noise; weights/buffers stay frozen.
   Modified-operation baseline probabilities are expected to differ from old
   saved probabilities; only unchanged original models must reproduce val.csv.
   Output:runs/padding_relation_mask/summary.json and sensitivity.csv.
2. Train modified64-channel Xavier CTR FROM SCRATCH for seeds0/1. Do not load
   old weights as a training starting point. Existing64-channel Xavier and TCN
   scores are read from runs/init_xavier and runs/pilot as references. Best val
   weights are saved and prediction-verified as in original run.py.
   Output:runs/relation_mask_xavier/summary.json, comparison.csv and per-seed
   curves/checkpoints. No automatic extension or test evaluation.

The diagnosis is not a selection gate: after functional checks pass, training
runs regardless of whether padding sensitivity improves. Report both seeds and
all diagnostic conditions, including worse results. No threshold chosen on test.

In the current activated (ctrgcn3d) Oscar terminal:
cd /oscar/home/yluo122/ctrgcn_3d
export CTR_PYTHON="$(command -v python)"
sbatch oscar_relation_mask.sbatch

Monitor the NEW job (replace JOB_ID):
squeue -j JOB_ID
tail -n50 ctrmask-JOB_ID.log
Submit ONCE. If an output already exists or another check fails, send the log;
do not delete original references or overwrite results to bypass validation.
If the diagnostic fails, the shell stops before training.12hours is the limit,
not an estimate of training duration. No preflight model retraining is performed.

Interpretation:
- Smaller padding sensitivity is structural evidence, not proof of better val
  classification or of the original overfitting cause. Probability saturation
  can hide sensitivity, so logit changes are reported too.
- Added zero frames extend beyond the fixed225-frame training layout; this is
  not direct evidence about accuracy under the original fixed layout.
- Reduced sensitivity with old weights does not guarantee newly trained weights
  will behave identically. Val AP of fresh training is a separate measurement.
- GPU model/version are recorded; originals' source/checkpoint/data hashes and
  validation identities are verified. Shared val was previously used for model
  selection, so the new pilot is exploratory, not an independent confirmation.

Local checks:
1. Non-head initialization and RNG preserved; identical parameter names/count;
   all-valid masked forward matches old forward with same Xavier weights.
2. Single graph-relation block ignores arbitrary invalid-tail values; empty
   relation mask rejected.
3. Odd valid lengths correctly propagate through both temporal downsamplers.
4. Synthetic two-epoch training, backward pass, best-checkpoint/prediction
   roundtrip passes. Also Slurm shell syntax and both entrypoint imports pass.
