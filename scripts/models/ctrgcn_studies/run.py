"""Matched TCN/CTR-GCN pilot, optional predeclared five-seed extension.

Self-contained package: original project snapshot under project/, official CTR
core under vendor/. Training/validation only; never predict on test here.
"""
import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'project/scripts/models'))
import common
import tcn_plus as plus
from model_adapter import CTRGCN17


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def write(path,value):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2));tmp.replace(path)


def prepare():
    other={r['name'] for r in common.load_dataset(joints='joints_25fps_final.npz')}
    train,val=common.val_split([r for r in common.load_dataset('train',joints='joints3d_sam3db.npz') if r['name'] in other])
    test=[r for r in common.load_dataset('test',joints='joints3d_sam3db.npz') if r['name'] in other]
    groups={'train':train,'val':val,'test':test}
    expected=json.loads((HERE/'reference_manifest.json').read_text())
    assert {k:[{'name':r['name'],'sample':r['sample']} for r in v] for k,v in groups.items()}==expected['split_ids']
    for a,b in [('train','val'),('train','test'),('val','test')]:
        assert not {r['sample'] for r in groups[a]}&{r['sample'] for r in groups[b]}
    assert common.guess_format('joints3d_sam3db.npz')=='coco3d'
    for name,h in expected['data_hashes'].items():assert sha(HERE/'project/dataset/ours'/name)==h
    for name,h in expected['upstream_hashes'].items():assert sha(HERE/'project/scripts/models'/name)==h
    # Test identities checked above. No test arrays or predictions constructed.
    return train,val,common.make_arrays(train,'coco3d'),common.make_arrays(val,'coco3d')


def forward(model,x,m,kind):
    return model(x,m) if kind=='ctrgcn' else model(x,m,torch.zeros(len(x),0,device=x.device))


@torch.no_grad()
def predict(model,arrays,kind,device,batch,lossf):
    model.eval(); X,M,y=arrays; pp=[]; total=0.
    for i in range(0,len(y),batch):
        x,m,yy=[torch.from_numpy(v[i:i+batch]).to(device) for v in (X,M,y)]
        logits=forward(model,x,m,kind);total+=float(lossf(logits,yy))*len(yy)
        pp.append(logits.sigmoid().cpu().numpy())
    p=np.concatenate(pp)
    return p,float(common.scores(y,p,.5)['pr_auc']),total/len(y)


def make_model(kind,device):
    return (CTRGCN17() if kind=='ctrgcn' else plus.TCNPlus(['coco3d'],False,False,0)).to(device)


def fit(kind,seed,tr,va,val_rows,a,out):
    folder=out/kind/f'seed{seed}';folder.mkdir(parents=True,exist_ok=True)
    done=folder/'result.json'
    if done.exists():
        result=json.loads(done.read_text());assert result['checkpoint_sha256']==sha(folder/'best.pt')
        assert result['prediction_sha256']==sha(folder/'val.csv')
        print(f'REUSE {kind} seed={seed}',flush=True);return result
    torch.manual_seed(seed);np.random.seed(seed)
    if a.device=='cuda':torch.cuda.manual_seed_all(seed)
    model=make_model(kind,a.device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
    lossf=torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1-tr[2].mean())/tr[2].mean(),device=a.device))
    best=-1.;wait=0;curve=[];start=time.monotonic();best_epoch=None
    print(f'START {kind} seed={seed}',flush=True)
    for epoch in range(1,a.epochs+1):
        model.train();online=0.
        for indices in torch.randperm(len(tr[2])).split(a.batch):
            x,m,y=[torch.from_numpy(v[indices.numpy()]).to(a.device) for v in tr]
            # Same existing mirror augmentation; raw coordinates only.
            logits=forward(model,plus.augment(x,1),m,kind)
            loss=lossf(logits,y)
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite training loss')
            optimizer.zero_grad();loss.backward();optimizer.step();online+=float(loss.detach())*len(y)
        pv,ap,vloss=predict(model,va,kind,a.device,a.batch,lossf)
        _,tap,tloss=predict(model,tr,kind,a.device,a.batch,lossf)
        if ap>best:
            best=ap;best_epoch=epoch;wait=0
            best_predictions=pv.copy()
            torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},folder/'best.pt')
        else:wait+=1
        row=dict(epoch=epoch,train_augmented_bce=online/len(tr[2]),train_eval_ap=tap,
                 train_eval_bce=tloss,val_ap=ap,val_bce=vloss,best_val_ap=best,
                 best_epoch=best_epoch,patience_used=wait,seconds=time.monotonic()-start)
        curve.append(row)
        with (folder/'curve.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=row);w.writeheader();w.writerows(curve)
        print(f'{kind} seed={seed} epoch={epoch} train_AP={tap:.4f} val_AP={ap:.4f} best={best:.4f}',flush=True)
        if wait>=a.patience:break
    restored=make_model(kind,a.device)
    restored.load_state_dict(torch.load(folder/'best.pt',map_location=a.device,weights_only=True))
    pv,ap,_=predict(restored,va,kind,a.device,a.batch,lossf)
    assert abs(ap-best)<1e-12
    np.testing.assert_allclose(pv,best_predictions,atol=1e-6,rtol=1e-6)
    with (folder/'val.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['name','split','jump','label','under','seed','prob']);w.writeheader()
        for r,y,p in zip(val_rows,va[2],pv):w.writerow(dict(name=r['name'],split='val',jump=r['jump'],label=r['label'],under=int(y),seed=seed,prob=float(p)))
    result=dict(kind=kind,seed=seed,val_ap=ap,epochs=len(curve),best_epoch=best_epoch,
                seconds=time.monotonic()-start,parameters=sum(p.numel() for p in model.parameters()),
                checkpoint_sha256=sha(folder/'best.pt'),prediction_sha256=sha(folder/'val.csv'),
                checkpoint_predictions_verified=True,test_evaluated=False)
    write(done,result);return result


def summarize(out,runs):
    result={}
    for kind in ('tcn','ctrgcn'):
        subset=sorted([r for r in runs if r['kind']==kind],key=lambda r:r['seed'])
        ap=np.array([r['val_ap'] for r in subset]);preds=[];names=None;labels=None
        for r in subset:
            with (out/kind/f'seed{r["seed"]}'/'val.csv').open() as f:rows=list(csv.DictReader(f))
            now=[r['name'] for r in rows]
            if names is None:names=now;labels=np.array([int(r['under']) for r in rows])
            assert names==now;preds.append([float(r['prob']) for r in rows])
        result[kind]=dict(seeds=[r['seed'] for r in subset],mean_val_ap=float(ap.mean()),
                          std_ddof0=float(ap.std()),ensemble_val_ap=float(common.scores(labels,np.mean(preds,0),.5)['pr_auc']))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=HERE/'runs/pilot')
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    p.add_argument('--batch',type=int,default=64);p.add_argument('--threads',type=int,default=4)
    p.add_argument('--epochs',type=int,default=60);p.add_argument('--patience',type=int,default=12)
    p.add_argument('--extend-if-promising',action='store_true');p.add_argument('--resume',action='store_true')
    a=p.parse_args();torch.set_num_threads(a.threads)
    if a.device=='cuda' and not torch.cuda.is_available():raise SystemExit('CUDA unavailable: activate a CUDA-enabled PyTorch environment on a GPU node. No CPU fallback.')
    torch.backends.cudnn.benchmark=False
    tr_rows,va_rows,tr,va=prepare()
    source_paths=[HERE/'run.py',HERE/'model_adapter.py',HERE/'coco_graph.py',HERE/'vendor/ctrgcn.py']
    manifest=dict(source_hashes={str(f.relative_to(HERE)):sha(f) for f in source_paths},
                  reference_manifest_sha256=sha(HERE/'reference_manifest.json'),torch=torch.__version__,
                  device=a.device,gpu=torch.cuda.get_device_name() if a.device=='cuda' else None,
                  config=dict(batch=a.batch,epochs=a.epochs,patience=a.patience,lr=.001,weight_decay=.001),
                  train_clips=len(tr_rows),val_clips=len(va_rows),test_inference=False,
                  note='Both models rerun in this environment; GPU random arithmetic may differ from earlier CPU runs. Padding-aware final pool only; official CTR temporal means and BatchNorm retained.')
    if a.out.exists():
        if not a.resume:raise SystemExit('Output exists; use --resume for the identical experiment.')
        assert json.loads((a.out/'manifest.json').read_text())==manifest,'Resume configuration/source/environment mismatch'
    else:
        a.out.mkdir(parents=True);write(a.out/'manifest.json',manifest)
        write(a.out/'protocol.json',dict(pilot_seeds=[0,1],primary_reference='Raw-joint TCN rerun in same environment',
            extension='CTR >= TCN for both pilot seeds and mean val AP gain >=0.01; extend both to seeds2/3/4 only if requested.',
            extension_min_mean_gain=.01,test_used_for_selection=False,extra_features=False,
            reporting='Pilot and five-seed confirmation reuse the same val split; descriptive std, no significance claim. Test remains a previously used benchmark, not a new blind holdout.'))
    runs=[]
    for seed in (0,1):
        for kind in ('tcn','ctrgcn'):
            runs.append(fit(kind,seed,tr,va,va_rows,a,a.out));write(a.out/'progress.json',dict(status='running',runs=runs))
    delta=[next(r['val_ap'] for r in runs if r['kind']=='ctrgcn' and r['seed']==s)-next(r['val_ap'] for r in runs if r['kind']=='tcn' and r['seed']==s) for s in (0,1)]
    qualifies=bool(min(delta)>=0 and np.mean(delta)>=.01)
    decision=dict(paired_pilot_gains=delta,mean_gain=float(np.mean(delta)),eligible=qualifies,
                  extended=qualifies and a.extend_if_promising,test_used_for_selection=False)
    write(a.out/'decision.json',decision)
    if decision['extended']:
        for seed in (2,3,4):
            for kind in ('tcn','ctrgcn'):
                runs.append(fit(kind,seed,tr,va,va_rows,a,a.out));write(a.out/'progress.json',dict(status='running',runs=runs))
    summary=summarize(a.out,runs);write(a.out/'summary.json',dict(models=summary,decision=decision,test_evaluated=False))
    write(a.out/'progress.json',dict(status='complete',runs=runs))
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
