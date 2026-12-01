CTR-GCN width-only diagnostic:64->32, keep Xavier head and zero bias.
STATUS: CPU checks passed; no real-data or CUDA training score produced yet.
Parameter counts:1421231 ->368095. Local synthetic scores are not performance.

Upload these FOUR files beside the ORIGINAL run.py on Oscar:
run_small_only.py
model_small_adapter.py
ctrgcn_small_core.py
oscar_small.sbatch
Destination:/oscar/home/yluo122/ctrgcn_3d/
Do not overwrite original sources or the prior Xavier patch. Do not upload this
README over your old README. The small core copies the uploaded official core
with exactly one change:base_channel =64 becomes32. Same10blocks/stride/graph.
The small adapter reuses the original masked forward. Dropout remains0;
Xavier initialization naturally scales with the new fc input dimension128.
Different widths consume different constructor RNG draws; this is a matched
seed architecture ablation, not a promise of identical training random draws.

Only new CTR-GCN seeds0/1 train. Saved references: runs/pilot (TCN) and
runs/init_xavier (original64-channel Xavier CTR). Old weights/predictions/source
hashes are checked. New output:runs/small32_xavier/. No automatic five-seed
extension, test inference, change to augmentation/learning rate or extra tuning.
The existing gpu_preflight.py checks the original larger batch64 model before
the small-model training. Its memory number is not the small model's memory use.

In the existing activated (ctrgcn3d) Oscar terminal:
cd /oscar/home/yluo122/ctrgcn_3d
export CTR_PYTHON="$(command -v python)"
sbatch oscar_small.sbatch

Then (replace JOB_ID):
squeue -j JOB_ID
tail -n40 ctrsmall-JOB_ID.log

Completion:
cat runs/small32_xavier/summary.json

Keep original results. No overwrites or old checkpoint reuse for new training.
If a source/environment check fails, send the log instead of deleting results.
CPU checks: optional test_small_only.py, needs files in the same Oscar folder.
