13-joint follow-up completed2026-11-30

1) Grouped development reassessment:
Original train+val2301 clips,861programs. Original555test clips excluded.
StratifiedGroupKFold3 with seed247031. In each outer training portion,common
val_split holds out10% of programs using seed247100+fold for early stopping
and F1 thresholds. Three-way group separation is asserted. Every outer clip
is assessed in exactly one fold. Arrays normalized per clip using unchanged
common.py. Both17 and13 models train from scratch,seeds0/1,one fixed setup.
No outer input is passed to fit_inner; selection.json is saved before outer
inference. No hyperparameter decisions depend on these outer scores.

Outer ensemble AP (each ensemble averages TWO models):
Fold0:17point0.417752,13point0.354203,delta-0.063549.
Fold1:17point0.374914,13point0.406215,delta+0.031301.
Fold2:17point0.341979,13point0.388847,delta+0.046868.
Macro mean:17point0.378215,13point0.383088,delta+0.004873.
13 wins2/3 ensemble folds,but one fold worsens substantially. Mean individual
seed AP across folds is0.366524 for17 vs0.357527 for13. Ensemble averaging and
individual-seed scores tell different stories; no stable superiority claim.

This is not directly comparable to the original val ensemble0.640: fewer
training clips (1383-1391 each fold vs2063),different early-stop sets,different
assessment programs,and only two models per ensemble. Compare paired methods
WITHIN these folds. Prior feature design already used development data,so this
is not a fresh blind holdout. Overlapping outer training sets mean fold/seed
observations are not independent significance-test repeats.

2) Separate original-split13+angles pilot:
39coordinate channels +10existing shoulder/hip direction features. Angles
computed after mirror using only retained shoulders/hips; eyes/ears remain
excluded. No meta,vel or new augmentation. Backbone width/depth unchanged;
first-layer parameter count changes with input dimensions as before.
Seed0:13point0.629828 ->angles0.607645,delta-0.022183.
Seed1:13point0.590705 ->angles0.618715,delta+0.028010.
Mean0.610267->0.613180,gain+0.002914. Two-model ensemble0.616662->0.642273.
One seed declined and mean gain<0.01,so the predeclared gate did not trigger
the five-seed extension. The ensemble gain is reported but did not override
the gate after seeing results. No claim of robust improvement.

Outputs:report/index.html,results.json,assessment_runs.csv,
assessment_predictions.csv,angles_runs.csv,grouped_ap.png/pdf.
Assessment prediction seed='mean2' explicitly means two-model ensemble; these
are grouped-assessment rows,not ordinary val/test fusion inputs.

Checks:2angle-feature tests,2group/inner-fit tests,12inner checkpoint/threshold
rechecks,4angles/reference checkpoint prediction checks,13806unique exported
assessment rows,CSV ensemble scores independently recomputed,chart inspected.
verification.json records coverage. No test evaluation,no fusion rerun,no
CTR-GCN modifications,no GitHub push. CTR results are still pending from user.

Code one folder above:group_cv.py,j13_angles.py,run_j13_angles.py,
decide_j13_angles.py,report_joint_followup.py,test_group_cv.py,test_j13_angles.py.
Plan and caches under group_cv/. The plan stores source/data signatures and
exact train/inner/outer indices. Existing outputs are preserved; completed
CV runs may be resumed only under matching configuration/environment.
