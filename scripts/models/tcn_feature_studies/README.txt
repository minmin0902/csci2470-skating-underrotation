Archived local TCN feature-study harness. Main files: run_joint_inputs.py,
group_cv.py, run_j13_angles.py. Frozen upstream project scripts are included
under project/ so original preprocessing/data-loading behavior is preserved.
Do not overwrite the team's current common.py with these snapshots.

First link repository data (no copying videos or NPZ into this code folder):
python scripts/models/tcn_feature_studies/link_data.py

Training examples from the repo root in a torch/numpy/scikit-learn environment:
python scripts/models/tcn_feature_studies/run_joint_inputs.py --mode j13 --seeds 0 1 --out results/new_j13_pilot
python scripts/models/tcn_feature_studies/group_cv.py prepare
python scripts/models/tcn_feature_studies/group_cv.py run --folds 0 1 2

The CV runner writes beneath this harness's joint_followup/group_cv/; keep that
output untracked. Data/source hashes deliberately reject a changed snapshot.
Original saved checkpoints are not part of this GitHub submission. Report
reconstruction scripts rely on those original checkpoints/result layouts for
weight audits; use the already exported results in results/joint_* to review
the completed experiment. This package does not claim that report rebuilding
works from source+CSV alone. Reference-path fields in JSON refer to the original
workspace. Model checkpoints remain available in the original local workspace.

Dependencies:torch,numpy,pandas,scikit-learn;matplotlib for reports. Old GPU references/checkpoints are required for diagnostic jobs and full report rebuilding.
