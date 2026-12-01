SAM3D TCN joint-input ablation, completed2026-11-30

Input A: original17 COCO XYZ coordinates.
Input B: original indices0,5-16 (13 joints, dropping eyes/ears).
Input C: B coordinates plus13 deterministic bone vectors. Parent definitions
are fixed in protocol.json. Midshoulder/midhip are computed centers, not new
measured joints. No meta,angles,vel or new augmentation.

Use unchanged common.normalize on17 joints first, including the same NaN
interpolation,hip centering and torso scale. Original COCO17 mirror is applied
before selecting13 joints and recomputing bones, so left/right identity stays
consistent. Hidden64/levels6/dropout0.2,AdamW lr0.001/wd0.001,batch64,
max60epochs,patience12; same exact2063train/238val/555test identity lists.
Test arrays are never inferred in this study. CPU/PyTorch2.15/2threads matches
the reused17-point reference. Its checkpoint predictions were reloaded/verified.

Matched seeds0/1 mean val AP: A0.557201, B0.610267, C0.586909.
Ensemble AP on those two seeds: A0.566931,B0.616662,C0.590018.
C-B paired differences:-0.009788,-0.036928. Bone addition did not help in
these two pilots. It was not expanded to five seeds under the predeclared gate.

B qualified and was expanded to seeds0-4. Matched five-seed results:
A mean+/-std0.567622+/-0.014505; ensemble0.560449.
B mean+/-std0.588058+/-0.029165; ensemble0.640442.
Std is descriptive ddof=0. B wins3/5 paired seeds; newly trained seeds2-4
average delta is-0.001318. Thus the early single-model gain did not persist
on average in the added seeds; the strong ensemble validation result should
not be presented as stable generalization evidence. The same small validation
set was used for prior choices and these pilots; no independent holdout here.

Layers/hidden width are unchanged, but first-layer capacity changes:
A150721 parameters,B147649,C157633. Effects cannot be attributed exclusively
to removing noisy face measurements. Bone vectors add representation, not
new underlying information about foot/skate direction.

Checks:4feature unit checks,2selection edge cases,12saved weight/prediction
pairs reloaded (5reference+7new), exported ensemble metrics independently
recomputed, learning curves visually inspected. verification.json records this.

Results: report/index.html, report/results.json, report/val_predictions.csv,
report/val_ensemble_predictions.csv, report/pilot_per_seed.csv and curvePNG/PDF.
No test scores, no 2D+3D fusion rerun, no GitHub push. CTR-GCN artifacts were
not changed. Its Oscar training submission/results remain unconfirmed.

Code lives one level above: joint_inputs.py,run_joint_inputs.py,joint_decision.py,
report_joint_ablation.py,test_joint_inputs.py. This is the local experiment
harness, using the existing project/reference artifacts in tcn_3d_experiments;
it is not a standalone Oscar or GitHub upload package.

To repeat from tcn_3d_experiments in an installed torch/numpy/sklearn environment:
python run_joint_inputs.py --mode j13 --seeds 0 1 --out joint_ablation/fresh_j13
python run_joint_inputs.py --mode j13_bones --seeds 0 1 --out joint_ablation/fresh_bones
Use fresh output directories. Source hashes and exact split compatibility are
checked before reuse of historical reference artifacts.
