CTR-GCN vs raw-joint TCN: self-contained Oscar pilot package

STATUS: implementation and local CPU smoke checks passed. No complete CTR-GCN
training run or test score has been produced. Local smoke crops are only wiring
checks and must not be reported as model performance.

1. Upload ctrgcn_3d_oscar.zip to your Oscar home/project directory via OOD Files
   or scp. Extract and enter:
   unzip ctrgcn_3d_oscar.zip
   cd ctrgcn_3d

2. Activate your existing CUDA PyTorch environment, preferably the team's TCN
   environment. Required packages: torch, numpy, scikit-learn. The script uses
   common.py from the INCLUDED source snapshot; it does not depend on a separate
   git checkout, Drive, videos, or model downloads.

   If there is no existing environment, one option on Oscar is a fresh Python
   3.10-3.12 virtual environment (select an appropriate installed Python first):
   python3 -m venv ~/venvs/ctr3d
   source ~/venvs/ctr3d/bin/activate
   python -m pip install --upgrade pip
   python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
   python -m pip install 'numpy<2' scikit-learn

   CUDA availability is checked INSIDE the allocated GPU job. Login nodes may
   report CUDA unavailable. Do not run training directly on a login node.
   PyTorch install reference: https://pytorch.org/get-started/previous-versions/

3. While the environment is activated, submit from the extracted folder:
   export CTR_PYTHON="$(command -v python)"
   sbatch oscar.sbatch

   The job requests one GPU,4CPU cores,24GB host RAM and up to12hours. It first
   checks batch64 forward/backward fits on the allocated GPU. If it fails, send
   the log back; no training setting is silently changed. Allocation limits and
   GPU hardware depend on your account; requests may need adjustment before run.
   Brown GPU submission reference:
   https://docs.ccv.brown.edu/oscar/gpu-computing/submit-gpu

4. Check status (replace JOB_ID with the number returned by sbatch):
   squeue -u "$USER"
   tail -n 30 ctr3d-JOB_ID.log

5. What the job does:
   - Verify hashes and exact2063train/238val/555test clip identities against the
     earlier experiment snapshot; check program-level split separation.
   - Train raw-joint TCN and COCO17 CTR-GCN, seeds0/1, in the SAME environment.
     No meta/angles/velocity inputs. Both use existing mirror augmentation.
   - AdamW lr0.001,weight_decay0.001,batch64,max60epochs,patience12. TCN uses
     its original dropout0.2. CTR uses official dropout0; no dropout search.
   - Log train/val AP and weighted BCE each epoch; select weights by val AP.
   - If CTR wins/ties both pilot seeds and gains >=0.01 mean val AP, automatically
     add seeds2/3/4 FOR BOTH MODELS. Otherwise stop after the two-seed pilot.
     This is a fixed resource gate, not a significance test.
   - Report all completed seeds and ensemble separately; no seed cherry-picking.
   - NEVER infer test predictions in this job. Existing test scores have already
     been seen; future test scoring is a previously used benchmark, not a fresh
     independent blind evaluation. No extra hyperparameter search is automatic.

6. Resume after time limit/preemption: activate the SAME environment and submit
   the same command. Completed seeds are checksum-verified and skipped;
   interrupted seeds restart FROM THE BEGINNING, not from a mid-epoch checkpoint.
   Source/config/environment changes are refused. A changed GPU model may trigger
   the environment check; send the log rather than editing manifests.

7. When finished, send back:
   tar -czf ctr3d_results.tar.gz runs ctr3d-*.log
   Download ctr3d_results.tar.gz and attach it in this chat. Includes curves,
   selected weights, val predictions, manifest, decision and summary. Do not edit
   the summary based on test or manually change the gate.

MODEL / LIMITATIONS:
Official core retained at commit e13d7582e281d06711eeecb380a472b278ae1663.
Adaptations: COCO17 graph,one person,one binary logit,masked final temporal pool.
Upstream graph temporal averages and BatchNorm are retained, so final masking
does not remove every indirect padding effect. The earlier TCN also uses
BatchNorm on padded arrays. This is a documented adaptation, not paper-level
reproduction. It has1,421,231 parameters. Official source/license retained in
vendor/ (CC-BY-NC4.0, appropriate attribution in SOURCE.json); research use here.

Local checks: graph connectivity, valid-prefix masks, input layout, finite
forward/backward, pool ignoring padding, padded input values ignored, restored
weights matching predictions, full-valid forward matching official, actual data
hash/split checks,10-step real-clip overfit smoke, both runner branches tested.
CUDA/full-size GPU execution has NOT been tested on this local environment.

GPU results may differ from earlier CPU/PyTorch2.15 runs. New matched TCN runs
are therefore the primary control. Use the recorded manifests for provenance.
