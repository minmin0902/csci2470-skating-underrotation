"""Single-variable CTR-GCN pilot: masked temporal relation means, keep Xavier64, seeds0/1.

Place beside the ORIGINAL run.py. Reuse its data, trainer and saved references.
Never edit the original sources or load an old model as the new training model.
"""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
import run as base
from model_relation_adapter import RelationMaskedCTR

HERE = Path(base.__file__).resolve().parent
ORIGINAL_FACTORY = base.make_model


def xavier_factory(kind, device):
    model = RelationMaskedCTR().to(device) if kind == 'ctrgcn' else ORIGINAL_FACTORY(kind, device)
    if kind == 'ctrgcn':
        # Draw on CPU and restore its RNG state. No extra CUDA random draws:
        # preserve original subsequent shuffle/mirror RNG streams.
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            weight = torch.empty(model.fc.weight.shape, dtype=model.fc.weight.dtype, device='cpu')
            torch.nn.init.xavier_uniform_(weight)
            model.fc.weight.copy_(weight.to(model.fc.weight.device))
            torch.nn.init.zeros_(model.fc.bias)
        print(f'HEAD Xavier: std={model.fc.weight.detach().std().item():.5f}; bias=0; dropout unchanged', flush=True)
    return model


def load_verified(folder):
    r = json.loads((folder/'result.json').read_text())
    assert r['checkpoint_predictions_verified'] and not r['test_evaluated']
    assert base.sha(folder/'best.pt') == r['checkpoint_sha256']
    assert base.sha(folder/'val.csv') == r['prediction_sha256']
    with (folder/'val.csv').open() as f: rows = list(csv.DictReader(f))
    by = {v['name']: v for v in rows}
    assert len(by) == len(rows) and all(v['split'] == 'val' for v in rows)
    return r, by


def compare(reference, output):
    records = []; probabilities = {}; labels = None; names = None
    for label, root, kind in [('tcn_reference',reference.parent/'pilot','tcn'),
                              ('ctrgcn64_xavier',reference,'ctrgcn'),
                              ('ctrgcn64_masked_relation',output,'ctrgcn')]:
        probabilities[label] = []
        for seed in (0,1):
            r, by = load_verified(root/kind/f'seed{seed}')
            assert r['seed'] == seed and r['kind'] == kind
            if names is None: names = sorted(by)
            assert set(by) == set(names)
            y = np.array([int(by[n]['under']) for n in names])
            if labels is None: labels = y
            np.testing.assert_array_equal(labels,y)
            p = np.array([float(by[n]['prob']) for n in names])
            ap = float(base.common.scores(y,p,.5)['pr_auc'])
            assert abs(ap-r['val_ap']) < 1e-12
            probabilities[label].append(p)
            records.append(dict(model=label,seed=seed,val_ap=ap,best_epoch=r['best_epoch'],epochs=r['epochs']))
    summary = {}
    for label, P in probabilities.items():
        values = [r['val_ap'] for r in records if r['model'] == label]
        summary[label] = dict(seeds=[0,1],mean_val_ap=float(np.mean(values)),std_ddof0=float(np.std(values)),
                             ensemble_val_ap=float(base.common.scores(labels,np.mean(P,0),.5)['pr_auc']))
    gains = [next(r['val_ap'] for r in records if r['model']=='ctrgcn64_masked_relation' and r['seed']==s)
             - next(r['val_ap'] for r in records if r['model']=='ctrgcn64_xavier' and r['seed']==s) for s in (0,1)]
    result = dict(models=summary,per_seed=records,paired_gain_vs_original_ctr=gains,
                  mean_gain_vs_original_ctr=float(np.mean(gains)),test_evaluated=False,
                  automatic_extension=False,
                  limitation='Exploratory two-seed comparison on the same val split; initialization cause and stable superiority are not established.')
    base.write(output/'summary.json',result)
    with (output/'comparison.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=records[0]);w.writeheader();w.writerows(records)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference',type=Path,default=HERE/'runs/init_xavier')
    p.add_argument('--out',type=Path,default=HERE/'runs/relation_mask_xavier')
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    assert a.out.resolve()!=a.reference.resolve(),'New results must be separate'
    torch.set_num_threads(4);torch.backends.cudnn.benchmark=False
    if a.device=='cuda' and not torch.cuda.is_available(): raise SystemExit('CUDA required on allocated GPU; no CPU fallback')
    old=json.loads((a.reference/'manifest.json').read_text())
    config=dict(batch=64,epochs=60,patience=12,lr=.001,weight_decay=.001)
    assert old['config']==config,'Reference hyperparameters differ'
    assert old['torch']==torch.__version__ and old['device']==a.device,'Reference torch/device differ'
    pilot_manifest=json.loads((a.reference.parent/'pilot/manifest.json').read_text())
    assert pilot_manifest['reference_manifest_sha256']==base.sha(HERE/'reference_manifest.json')
    for name,h in old['original_source_hashes'].items(): assert base.sha(HERE/name)==h,'Original source changed: '+name
    for seed in (0,1):
        load_verified(a.reference/'ctrgcn'/f'seed{seed}')
        load_verified(a.reference.parent/'pilot'/'tcn'/f'seed{seed}')
    tr_rows,va_rows,tr,va=base.prepare()
    manifest=dict(experiment='Temporal relation masked means ONLY vs Xavier64 reference',config=config,seeds=[0,1],threads=4,
                  reference=str(a.reference.resolve()),reference_manifest_sha256=base.sha(a.reference/'manifest.json'),
                  original_source_hashes=old['original_source_hashes'],runner_sha256=base.sha(Path(__file__)),
                  relation_source_hashes={n:base.sha(HERE/n) for n in ('ctrgcn_relation_core.py','model_relation_adapter.py')},
                  torch=torch.__version__,device=a.device,gpu=torch.cuda.get_device_name() if a.device=='cuda' else None,
                  reference_gpu=old.get('gpu'),train_clips=len(tr_rows),val_clips=len(va_rows),test_inference=False,
                  unchanged='Same64-channel width, depth, graph, Xavier head, dropout0, augmentation, optimizer, lr, batch, epochs, patience; only relation temporal means read per-layer valid lengths. BN/convolutions unchanged. Extra initialization RNG preserved.')
    if a.out.exists():
        if not a.resume: raise SystemExit('New output already exists; use --resume only for this identical experiment')
        assert json.loads((a.out/'manifest.json').read_text())==manifest,'Resume source/environment mismatch'
    else:
        a.out.mkdir(parents=True);base.write(a.out/'manifest.json',manifest)
        base.write(a.out/'protocol.json',dict(primary_comparison='Masked-relation Xavier64 CTR vs original Xavier64 CTR on matched seeds0/1; prior TCN contextual reference',
                   changed='Temporal means in graph relations exclude padding; retain Xavier64 and zero bias',seeds=[0,1],test_evaluated=False,
                   extra_training='None automatically; report both seeds even if worse.'))
    if manifest['gpu']!=manifest['reference_gpu']:
        print('NOTE: GPU model differs from reference; record this reproducibility limitation.',flush=True)
    base.make_model=xavier_factory
    runs=[]
    try:
        for seed in (0,1):
            runs.append(base.fit('ctrgcn',seed,tr,va,va_rows,argparse.Namespace(device=a.device,batch=64,epochs=60,patience=12),a.out))
            base.write(a.out/'progress.json',dict(status='running',runs=runs))
    finally: base.make_model=ORIGINAL_FACTORY
    result=compare(a.reference,a.out)
    base.write(a.out/'progress.json',dict(status='complete',runs=runs))
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__': main()
