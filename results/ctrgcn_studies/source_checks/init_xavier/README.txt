CTR-GCN classification-head initialization diagnostic

STATUS: local CPU wiring checks passed. No real-data training or GPU result for
this new setting has been produced. Synthetic smoke scores are not performance.

Upload run_init_only.py and oscar_init.sbatch into the EXISTING Oscar folder:
/oscar/home/yluo122/ctrgcn_3d/
Do not replace run.py, model_adapter.py, coco_graph.py, vendor/, project/ or runs/.
The two new files must be beside run.py, not inside a nested patch directory.
test_init_only.py is optional; README.txt is for reading, do not replace your
existing package README.txt. No new videos/data/dependencies are needed.

Change: only the final CTR-GCN classifier weight uses Xavier uniform and bias
uses zero. Original backbone, graph, padding behavior, dropout0, AdamW lr0.001,
weight_decay0.001, batch64, max60epochs, patience12 and mirror augmentation stay
unchanged. The additional initialization preserves subsequent CPU/CUDA RNG
streams. The old official classifier initialization is a hypothesis to test,
not an established bug or a guaranteed explanation of poor validation scores.

Train ONLY new CTR-GCN seeds0/1; no automatic extension or test evaluation.
References are read from runs/pilot/{tcn,ctrgcn}/seed{0,1}/. Checks verify original
source/checkpoint/prediction hashes, data/split references and torch/config.
New outputs go to runs/init_xavier/. Never delete or overwrite runs/pilot/.
TCN is not re-trained; same-environment previous scores are reused.
GPU model may vary across allocations and is recorded as a limitation.

In the Oscar terminal, after uploading:
cd /oscar/home/yluo122/ctrgcn_3d
module load miniforge3/25.3.0-3
source "${MAMBA_ROOT_PREFIX}/etc/profile.d/conda.sh"
conda activate "$HOME/.conda/envs/ctrgcn3d"
export CTR_PYTHON="$(command -v python)"
sbatch oscar_init.sbatch

Monitor (replace JOB_ID with the NEW submitted number):
squeue -j JOB_ID
tail -n 40 ctrinit-JOB_ID.log

After completion:
cat runs/init_xavier/summary.json
This includes matched original CTR, Xavier CTR and TCN validation metrics.

The script rejects an existing output directory unless --resume is explicitly
used for an identical experiment. Do not resubmit while the job is running.
If it reports an error, send the log; do not delete old results to bypass checks.

Optional CPU wiring check from this folder:
python test_init_only.py
This checks backbone/parameter/RNG invariance and a synthetic two-epoch training
plus checkpoint/prediction roundtrip. It is not model evaluation.
