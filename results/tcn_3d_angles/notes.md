## Completed 3D experiment

Input: SAM 3D Body, COCO17 XYZ. Shared `common.py` preprocessing and program-level
`val_split`. Intersection of `joints_25fps_final.npz` and `joints3d_sam3db.npz`:
2063 train,238 val,555 test clips. Exact identities are in `split_ids.json`.
Check identities, not only counts, before comparing runs from other versions.

The frozen configuration is angles-only TCN+, lr0.001, no metadata/velocity,
hidden64, levels6, dropout0.2, batch64, AdamW weight_decay0.001, max60epochs,
patience12. Seeds0-4 were all retained. Same mirror augmentation as upstream.

Plain TCN vs angles: mean test AP0.374273 +/-0.016410 vs0.378831 +/-0.022455;
five-model ensemble AP0.381915 vs0.387634. Std is descriptive ddof=0, not a
confidence interval. Ensemble F1 uses separate val-selected thresholds and is
not the mean per-seed F1. `comparison.json` contains all metrics.

Validation screening included meta, velocity, angles, and their combination at
seed0. Baseline and angles received five-seed evaluation. One attention pilot
and two lower-learning-rate pilots (seeds0/1) failed their predeclared validation
extension gates. No additional augmentation or dropout experiment was run.
The final test was evaluated only after freezing settings/checkpoints and
val-selected thresholds. No test-based setting/seed selection was performed.
The small test improvement does not support a claim of stable superiority.

The launcher reuses the existing `tcn_plus.py`; it does not add a new architecture.
Actual recorded training used the upstream code with a validation-only runner,
saved selected checkpoints, then performed the frozen final evaluation. The
launcher reproduces the selected configuration in the existing team workflow,
including its final test reporting, rather than reproducing exploration.

Upstream tcn_plus source commit:60eb3a0147575dc0339383b2e85984c43580dd3b.
Other source/data were from the project archive available at that time; exact
hashes are in `frozen_config.json`/`evaluation_protocol.json`. The original runs
used CPU, torch2.15.0,2threads. Re-training on another device/version may differ.
Use the submitted CSV for comparisons of the recorded results.

The older six-archive intersection in slurm/tcn_compare.sh differs from this
two-archive intersection. Do not claim exact comparability with older published
numbers without checking the clip identities and validation program split.

The frozen_config/evaluation_protocol files preserve their pre-inference state;
their false test flags describe that snapshot. comparison.json and
verification.json record the subsequently completed test evaluation. Artifact
paths inside those provenance JSONs refer to the original experiment workspace,
not additional files expected in this GitHub submission.

Predictions use the team's schema: name,split,jump,label,under,seed,prob.
label is the original ok/q/</<< label; under is the binary target. Seeds0-4 and
mean are included for both val/test. The mean rows contain793 clips (238val,
555test); all4758 CSV rows preserve the actual saved probabilities exactly.
For fusion join by name AND split, check binary labels match, use mean rows,
and select weights/thresholds on val only. No fusion result is included here.
