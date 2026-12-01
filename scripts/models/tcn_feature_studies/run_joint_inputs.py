"""Match original TCN training, changing only the input features; val only."""
import argparse
import csv
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from run_screen import ROOT,plus,tcn,prepare,sha,write,scores
from joint_inputs import JointTCN,KEEP


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['j13','j13_bones'],required=True)
    p.add_argument('--seeds',nargs='+',type=int,default=[0,1]);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if a.out.exists():raise SystemExit('Use a fresh output directory')
    torch.set_num_threads(2);train,val,test=prepare()
    anchor=json.loads((ROOT/'screen_seed0/manifest.json').read_text())
    config=SimpleNamespace(vel=False,angles=False,hidden=64,levels=6,drop=.2,lr=.001,bs=64,epochs=60,patience=12)
    manifest={'upstream_hashes':{n:sha(ROOT/'project/scripts/models'/n) for n in ('tcn.py','tcn_plus.py','common.py')},
        'data_hashes':{n:sha(ROOT/'project/dataset/ours'/n) for n in ('clips.csv','joints3d_sam3db.npz','joints_25fps_final.npz')},
        'split_ids':{s:[{'name':r['name'],'sample':r['sample']} for r in rows] for s,rows in [('train',train),('val',val),('test',test)]},
        'device':str(tcn.DEV),'torch':torch.__version__,'config':vars(config),'mode':a.mode,'seeds':a.seeds,
        'local_source_hashes':{n:sha(ROOT/n) for n in ('joint_inputs.py','run_joint_inputs.py')},
        'kept_original_joint_indices':list(KEEP),'test_scores_computed':False,
        'notes':['Same torso/hip normalization,NaN interpolation,padding and mirror as reference.',
                 'Mirror acts on full COCO17; selection and bone differences computed afterward.',
                 'B/C change first-layer parameter count. Bone vectors are deterministic functions of13 retained coordinates, not new measurements.']}
    for field in ('upstream_hashes','data_hashes','split_ids','device','torch'):assert manifest[field]==anchor[field],field
    assert manifest['config']==json.loads((ROOT/'confirm5/reused_seed0/baseline/summary.json').read_text())['config']
    a.out.mkdir(parents=True);write(a.out/'manifest.json',manifest)
    arrays=[plus.build(rows,['joints3d_sam3db.npz'],['coco3d'],{}) for rows in (train,val)]
    tr,va=[(x,m,z[:,:0],y) for x,m,z,y in arrays]
    original_model,original_predict=plus.TCNPlus,plus.predict;results=[]
    try:
        def factory(parts,vel,angles,n_meta,hidden=64,levels=6,drop=.2):
            assert parts==['coco3d'] and not vel and not angles and n_meta==0
            return JointTCN(a.mode,hidden,levels,drop)
        plus.TCNPlus=factory
        for seed in a.seeds:
            capture={};calls=[0];curve=[];start=time.monotonic()
            def tracked(model,X,M,Z,bs=256):
                pred=original_predict(model,X,M,Z,bs);capture['model']=model;calls[0]+=1
                ap=float(scores(va[3],pred,.5)['pr_auc'])
                curve.append(dict(validation_call=calls[0],val_ap=ap,seconds=time.monotonic()-start))
                write(a.out/f'validation_calls_seed{seed}.json',curve)
                if calls[0]%5==0:print(f'{a.mode} seed={seed} validation_call={calls[0]} val_AP={ap:.4f} elapsed={time.monotonic()-start:.0f}s',flush=True)
                return pred
            plus.predict=tracked;print(f'START {a.mode} seed={seed}',flush=True)
            # Validation supplied in BOTH evaluation slots; no test inference.
            res,pv,_=plus.run(seed,tr,va,va,config,['coco3d'],0)
            plus.predict=original_predict
            checkpoint=a.out/f'seed{seed}.pt'
            torch.save({k:v.detach().cpu() for k,v in capture['model'].state_dict().items()},checkpoint)
            restored=JointTCN(a.mode).to(tcn.DEV)
            restored.load_state_dict(torch.load(checkpoint,map_location=tcn.DEV,weights_only=True))
            np.testing.assert_allclose(original_predict(restored,*va[:3]),pv,atol=1e-6,rtol=1e-6)
            with (a.out/f'val_seed{seed}.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=['name','split','label','under','seed','prob']);w.writeheader()
                for r,y,prob in zip(val,va[3],pv):w.writerow(dict(name=r['name'],split='val',label=r['label'],under=int(y),seed=seed,prob=float(prob)))
            row=dict(mode=a.mode,seed=seed,val_ap=float(scores(va[3],pv,.5)['pr_auc']),epochs=res['epochs'],
                     parameters=sum(p.numel() for p in restored.parameters()),seconds=time.monotonic()-start,
                     checkpoint_predictions_verified=True,test_evaluated=False)
            results.append(row);write(a.out/'progress.json',dict(status='running',runs=results))
            print('DONE '+json.dumps(row),flush=True)
    finally:plus.TCNPlus,plus.predict=original_model,original_predict
    write(a.out/'progress.json',dict(status='complete',runs=results))


if __name__=='__main__':main()
