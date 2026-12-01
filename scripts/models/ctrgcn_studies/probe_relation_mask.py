"""Frozen-model val-only padding sensitivity diagnostic. No training/AP tuning.

Add32/64 zero frames (multiples of both temporal downsampling strides), keeping
every original input and mask value intact. Test TCN and Xavier64 CTR, seeds0/1.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import run as base
from model_relation_adapter import RelationMaskedCTR

HERE = Path(base.__file__).resolve().parent


def append_padding(x, mask, extra):
    if extra < 0: raise ValueError('Cannot remove valid frames')
    return np.pad(x, ((0,0),(0,extra),(0,0))), np.pad(mask, ((0,0),(0,extra)))


@torch.no_grad()
def infer(model, x, mask, kind, device, batch=64):
    model.eval(); outputs=[]
    for i in range(0,len(x),batch):
        xx=torch.from_numpy(x[i:i+batch]).to(device)
        mm=torch.from_numpy(mask[i:i+batch]).to(device)
        outputs.append(base.forward(model,xx,mm,kind).cpu().numpy())
    logits=np.concatenate(outputs)
    if not np.isfinite(logits).all(): raise ValueError('Nonfinite logits')
    # Same stable sigmoid as original runner.
    prob=torch.from_numpy(logits).sigmoid().numpy()
    return logits,prob


def statistics(original, changed, logit0, logit1):
    delta=changed-original; absolute=np.abs(delta)
    return dict(mean_abs_probability_change=float(absolute.mean()),
                median_abs_probability_change=float(np.median(absolute)),
                p95_abs_probability_change=float(np.quantile(absolute,.95)),
                max_abs_probability_change=float(absolute.max()),
                mean_signed_probability_change=float(delta.mean()),
                fraction_abs_change_gt_0_01=float((absolute>.01).mean()),
                fraction_abs_change_gt_0_05=float((absolute>.05).mean()),
                mean_abs_logit_change=float(np.abs(logit1-logit0).mean()),
                max_abs_logit_change=float(np.abs(logit1-logit0).max()))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    p.add_argument('--out',type=Path,default=HERE/'runs/padding_relation_mask')
    a=p.parse_args()
    if a.out.exists(): raise SystemExit('Output exists; inspect existing diagnostic instead of overwriting')
    if a.device=='cuda' and not torch.cuda.is_available(): raise SystemExit('Run on allocated GPU, not login node')
    torch.set_num_threads(4);torch.set_grad_enabled(False);torch.backends.cudnn.benchmark=False
    anchor=json.loads((HERE/'reference_manifest.json').read_text())
    old=json.loads((HERE/'runs/pilot/manifest.json').read_text())
    newer=json.loads((HERE/'runs/init_xavier/manifest.json').read_text())
    assert old['config']['batch']==64 and newer['config']==old['config']
    assert old['torch']==newer['torch']==torch.__version__,'Torch version differs from reference'
    assert old['reference_manifest_sha256']==base.sha(HERE/'reference_manifest.json')
    assert old['source_hashes']==newer['original_source_hashes']
    for n,h in old['source_hashes'].items(): assert base.sha(HERE/n)==h,'Source changed: '+n
    for n,h in anchor['data_hashes'].items(): assert base.sha(HERE/'project/dataset/ours'/n)==h
    for n,h in anchor['upstream_hashes'].items(): assert base.sha(HERE/'project/scripts/models'/n)==h
    other={r['name'] for r in base.common.load_dataset(joints='joints_25fps_final.npz')}
    train,val=base.common.val_split([r for r in base.common.load_dataset('train',joints='joints3d_sam3db.npz') if r['name'] in other])
    assert [{'name':r['name'],'sample':r['sample']} for r in val]==anchor['split_ids']['val']
    assert not {r['sample'] for r in train}&{r['sample'] for r in val}
    X,M,_=base.common.make_arrays(val,'coco3d'); names=[r['name'] for r in val]
    assert np.all(X[M==0]==0)
    lengths=M.sum(1).astype(int);assert np.all(lengths>0)
    conditions=[0,32,64]
    manifest=dict(mode='inference-only eval, gradients disabled',val_clips=len(val),base_frames=X.shape[1],
                  additional_zero_frames=conditions,seeds=[0,1],batch=64,device=a.device,torch=torch.__version__,
                  gpu=torch.cuda.get_device_name() if a.device=='cuda' else None,
                  source_hashes=old['source_hashes'],relation_source_hashes={n:base.sha(HERE/n) for n in ('ctrgcn_relation_core.py','model_relation_adapter.py')},probe_sha256=base.sha(Path(__file__)),
                  reference_manifest_sha256=base.sha(HERE/'reference_manifest.json'),test_evaluated=False,
                  interpretation='Sensitivity diagnostic only. Does not isolate BatchNorm as a cause, measure padding during training, or establish why val AP is low. No padding length selected for performance.')
    a.out.mkdir(parents=True);base.write(a.out/'manifest.json',manifest)
    records=[];summaries=[];checks=[]
    for kind,root,label in [('tcn',HERE/'runs/pilot','tcn_reference'),
                            ('ctrgcn',HERE/'runs/init_xavier','ctrgcn64_xavier'),
                            ('ctrgcn',HERE/'runs/init_xavier','ctrgcn64_masked_relation')]:
        for seed in (0,1):
            folder=root/kind/f'seed{seed}'
            result=json.loads((folder/'result.json').read_text())
            assert result['checkpoint_predictions_verified'] and not result['test_evaluated']
            assert result['checkpoint_sha256']==base.sha(folder/'best.pt')
            assert result['prediction_sha256']==base.sha(folder/'val.csv')
            with (folder/'val.csv').open() as f: saved={r['name']:r for r in csv.DictReader(f)}
            assert set(saved)==set(names) and all(r['split']=='val' and int(r['seed'])==seed for r in saved.values())
            model=RelationMaskedCTR().to(a.device) if label=='ctrgcn64_masked_relation' else base.make_model(kind,a.device)
            model.load_state_dict(torch.load(folder/'best.pt',map_location=a.device,weights_only=True));model.eval()
            frozen={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            logit0,p0=infer(model,X,M,kind,a.device)
            stored=np.array([float(saved[n]['prob']) for n in names])
            if label!='ctrgcn64_masked_relation': np.testing.assert_allclose(p0,stored,atol=2e-5,rtol=1e-4)
            # Modified relation operation intentionally changes even base-length predictions.
            repeat_logit,repeat_p=infer(model,X,M,kind,a.device)
            repeat_max=float(np.abs(repeat_p-p0).max())
            assert repeat_max<1e-5,'Repeat inference noise too large for this diagnostic'
            for extra in conditions:
                if extra==0: logits,prob=logit0,p0
                else:
                    xx,mm=append_padding(X,M,extra)
                    np.testing.assert_array_equal(xx[:,:X.shape[1]],X)
                    np.testing.assert_array_equal(mm[:,:M.shape[1]],M)
                    np.testing.assert_array_equal(mm.sum(1),M.sum(1))
                    logits,prob=infer(model,xx,mm,kind,a.device)
                stats=statistics(p0,prob,logit0,logits)
                summaries.append(dict(model=label,seed=seed,extra_zero_frames=extra,total_frames=X.shape[1]+extra,**stats))
                for i,n in enumerate(names):
                    records.append(dict(name=n,split='val',seed=seed,model=label,valid_frames=int(lengths[i]),
                       extra_zero_frames=extra,total_frames=X.shape[1]+extra,base_prob=float(p0[i]),prob=float(prob[i]),
                       prob_delta=float(prob[i]-p0[i]),base_logit=float(logit0[i]),logit=float(logits[i])))
                print(f'{label} seed={seed} extra={extra} mean_abs_dp={stats["mean_abs_probability_change"]:.6f} max_abs_dp={stats["max_abs_probability_change"]:.6f}',flush=True)
            for k,v in frozen.items(): assert torch.equal(v,model.state_dict()[k].detach().cpu()),'Model state changed: '+k
            checks.append(dict(model=label,seed=seed,checkpoint_sha256=base.sha(folder/'best.pt'),
                        max_baseline_difference_vs_saved=float(np.abs(p0-stored).max()),repeat_max_abs_delta=repeat_max,
                        weights_and_buffers_unchanged=True,baseline_diff_expected_due_to_modified_operation=label=='ctrgcn64_masked_relation'))
            del model
    for name,rows in [('predictions.csv',records),('sensitivity.csv',summaries)]:
        with (a.out/name).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    report=dict(status='complete',val_clips=len(val),conditions=conditions,summary=summaries,checks=checks,
                training_performed=False,test_evaluated=False,valid_frames_and_masks_preserved=True,
                scope=manifest['interpretation'])
    base.write(a.out/'summary.json',report)
    print('DONE: inference-only; no model/buffer updates. Results: '+str(a.out/'summary.json'),flush=True)


if __name__=='__main__': main()
