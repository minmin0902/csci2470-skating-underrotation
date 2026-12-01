"""Run the teammate's TCN+ on train/val only; save best weights and val predictions.

The upstream run() evaluates its third dataset at the end. We pass validation
again in that slot, so screening never produces held-out test scores.
"""
import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'project/scripts/models'))
import tcn
import tcn_plus as plus
from common import load_dataset,val_split,guess_format,scores


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path,data):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(data,indent=2,default=float));tmp.replace(path)


def prepare():
    rows=load_dataset('train',joints='joints3d_sam3db.npz')
    other={r['name'] for r in load_dataset(joints='joints_25fps_final.npz')}
    rows=[r for r in rows if r['name'] in other]
    train,val=val_split(rows)
    test=load_dataset('test',joints='joints3d_sam3db.npz')
    test=[r for r in test if r['name'] in other]
    for a,b in ((train,val),(train,test),(val,test)):
        assert not {r['sample'] for r in a}&{r['sample'] for r in b}
    assert guess_format('joints3d_sam3db.npz')=='coco3d'
    return train,val,test


def parity():
    torch.manual_seed(2470);plain=tcn.TCN().eval()
    torch.manual_seed(2470);enhanced=plus.TCNPlus(['coco3d'],False,False,0).eval()
    a=plain.state_dict();b=enhanced.state_dict()
    assert set(a)==set(b)
    assert all(torch.equal(a[k],b[k]) for k in a)
    x=torch.randn(2,32,51);mask=torch.ones(2,32);mask[1,25:]=0
    with torch.no_grad():torch.testing.assert_close(plain(x,mask),enhanced(x,mask,torch.zeros(2,0)),rtol=0,atol=0)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--settings',nargs='+',choices=['baseline','meta','vel','angles','full'],default=['baseline','meta','vel','angles'])
    parser.add_argument('--seeds',nargs='+',type=int,default=[0]);parser.add_argument('--epochs',type=int,default=60)
    parser.add_argument('--patience',type=int,default=12);parser.add_argument('--threads',type=int,default=2)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    if args.out.exists():raise SystemExit('Use a fresh output directory')
    torch.set_num_threads(args.threads);parity();train,val,test=prepare()
    args.out.mkdir(parents=True)
    manifest={'source_commit_tcn_plus':'60eb3a0147575dc0339383b2e85984c43580dd3b',
      'upstream_hashes':{n:sha(ROOT/'project/scripts/models'/n) for n in ('tcn.py','tcn_plus.py','common.py')},
      'data_hashes':{n:sha(ROOT/'project/dataset/ours'/n) for n in ('clips.csv','joints3d_sam3db.npz','joints_25fps_final.npz')},
      'split_ids':{split:[{'name':r['name'],'sample':r['sample']} for r in rows] for split,rows in [('train',train),('val',val),('test',test)]},
      'program_disjoint':True,'baseline_plus_parity':'exact weights and forward output',
      'device':str(tcn.DEV),'torch':torch.__version__,'settings':args.settings,'seeds':args.seeds,
      'test_scores_computed':False,'same_clips_filter':['joints3d_sam3db.npz','joints_25fps_final.npz'],
      'metadata_note':'jump/rotations are dataset annotation fields, not independently verified pre-performance plans; vocabulary includes combinations and +REP.',
      'preprocessing_note':'Upstream common.normalize interpolates missing coordinates. Velocity/angles inherit this behavior; no new mask-aware preprocessing is introduced in this matched ablation.'}
    write(args.out/'manifest.json',manifest)
    results=[];original_predict=plus.predict
    for setting in args.settings:
        meta=setting in ('meta','full');vel=setting in ('vel','full');angles=setting in ('angles','full')
        vocab={j:i for i,j in enumerate(sorted({r['jump'] for r in train}))} if meta else {}
        arrays=[plus.build(rows,['joints3d_sam3db.npz'],['coco3d'],vocab) for rows in (train,val)]
        if not meta:arrays=[(x,m,z[:,:0],y) for x,m,z,y in arrays]
        tr,va=arrays;val_probs=[]
        for seed in args.seeds:
            start=time.monotonic();capture={};calls=[0]
            def tracked_predict(model,X,M,Z,bs=256):
                p=original_predict(model,X,M,Z,bs);capture['model']=model;calls[0]+=1
                if calls[0]%5==0:
                    print(f'{setting} seed={seed} validation_call={calls[0]} val_AP={scores(va[3],p,.5)["pr_auc"]:.4f} elapsed={time.monotonic()-start:.0f}s',flush=True)
                return p
            plus.predict=tracked_predict
            config=SimpleNamespace(vel=vel,angles=angles,hidden=64,levels=6,drop=.2,lr=.001,bs=64,epochs=args.epochs,patience=args.patience)
            print(f'START {setting} seed={seed}',flush=True)
            try:
                res,pv,_=plus.run(seed,tr,va,va,config,['coco3d'],tr[2].shape[1])
            finally:plus.predict=original_predict
            target=args.out/setting;target.mkdir(exist_ok=True)
            torch.save({k:v.detach().cpu() for k,v in capture['model'].state_dict().items()},target/f'seed{seed}.pt')
            with (target/f'val_seed{seed}.csv').open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=['clip_name','split','label','seed','predicted_probability']);writer.writeheader()
                for row,y,p in zip(val,va[3],pv):writer.writerow({'clip_name':row['name'],'split':'val','label':int(y),'seed':seed,'predicted_probability':float(p)})
            row={'setting':setting,'seed':seed,'val_ap':float(scores(va[3],pv,.5)['pr_auc']),
                 'epochs':res['epochs'],'seconds':time.monotonic()-start,'vocab':vocab,'test_evaluated':False}
            results.append(row);val_probs.append(pv);write(args.out/'progress.json',{'status':'running','runs':results})
            print('DONE '+json.dumps(row),flush=True)
        ensemble=float(scores(va[3],np.mean(val_probs,axis=0),.5)['pr_auc'])
        write(target/'summary.json',{'setting':setting,'seed_mean_val_ap':float(np.mean([r['val_ap'] for r in results if r['setting']==setting])),
              'ensemble_val_ap':ensemble,'num_seeds':len(args.seeds),'vocab':vocab,'config':vars(config),'test_evaluated':False})
    write(args.out/'progress.json',{'status':'complete','runs':results})


if __name__=='__main__':main()
