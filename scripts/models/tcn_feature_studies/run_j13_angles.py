"""Original split,13+angles versus existing13-only matched seeds; val only."""
import argparse,csv,json,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from run_screen import ROOT,plus,tcn,prepare,scores,sha,write
from j13_angles import Joint13Angles


def main():
    p=argparse.ArgumentParser();p.add_argument('--seeds',nargs='+',type=int,default=[0,1]);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    if a.out.exists():raise SystemExit('Use a fresh output directory')
    torch.set_num_threads(2);trr,var,ter=prepare();anchor=json.loads((ROOT/'screen_seed0/manifest.json').read_text())
    manifest=dict(source_hashes={n:sha(ROOT/n) for n in ['j13_angles.py','run_j13_angles.py','joint_inputs.py']},
        upstream_hashes={n:sha(ROOT/'project/scripts/models'/n) for n in ('tcn.py','tcn_plus.py','common.py')},
        data_hashes={n:sha(ROOT/'project/dataset/ours'/n) for n in ('clips.csv','joints3d_sam3db.npz','joints_25fps_final.npz')},
        split_ids={s:[{'name':r['name'],'sample':r['sample']} for r in rr] for s,rr in [('train',trr),('val',var),('test',ter)]},
        device=str(tcn.DEV),torch=torch.__version__,seeds=a.seeds,test_evaluated=False)
    for f in ('upstream_hashes','data_hashes','split_ids','device','torch'):assert manifest[f]==anchor[f],f
    a.out.mkdir(parents=True);write(a.out/'manifest.json',manifest)
    arrays=[plus.build(rr,['joints3d_sam3db.npz'],['coco3d'],{}) for rr in (trr,var)]
    tr,va=[(x,m,z[:,:0],y) for x,m,z,y in arrays]
    cfg=SimpleNamespace(vel=False,angles=True,hidden=64,levels=6,drop=.2,lr=.001,bs=64,epochs=60,patience=12)
    write(a.out/'config.json',vars(cfg));old_model,old_pred=plus.TCNPlus,plus.predict;done=[]
    try:
        def constructor(parts,vel,angles,n_meta,hidden,levels,drop):
            assert parts==['coco3d'] and not vel and angles and not n_meta
            return Joint13Angles(hidden,levels,drop)
        plus.TCNPlus=constructor
        for seed in a.seeds:
            captured={};calls=[];start=time.monotonic()
            def tracked(model,X,M,Z,bs=256):
                pred=old_pred(model,X,M,Z,bs);captured['model']=model
                calls.append(dict(call=len(calls)+1,inner_val_ap=float(scores(va[3],pred,.5)['pr_auc'])))
                if len(calls)%5==0:print(f'j13_angles seed={seed} call={len(calls)} val_AP={calls[-1]["inner_val_ap"]:.4f} elapsed={time.monotonic()-start:.0f}s',flush=True)
                return pred
            plus.predict=tracked;print(f'START j13_angles seed={seed}',flush=True)
            res,pv,_=plus.run(seed,tr,va,va,cfg,['coco3d'],0);plus.predict=old_pred
            torch.save({k:v.detach().cpu() for k,v in captured['model'].state_dict().items()},a.out/f'seed{seed}.pt')
            restored=Joint13Angles().to(tcn.DEV);restored.load_state_dict(torch.load(a.out/f'seed{seed}.pt',map_location=tcn.DEV,weights_only=True))
            np.testing.assert_allclose(old_pred(restored,*va[:3]),pv,atol=1e-6,rtol=1e-6)
            with (a.out/f'val_seed{seed}.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=['name','split','under','seed','prob']);w.writeheader()
                for r,y,prob in zip(var,va[3],pv):w.writerow(dict(name=r['name'],split='val',under=int(y),seed=seed,prob=float(prob)))
            write(a.out/f'curve_seed{seed}.json',calls[:res['epochs']])
            row=dict(seed=seed,val_ap=float(scores(va[3],pv,.5)['pr_auc']),epochs=res['epochs'],seconds=time.monotonic()-start,
                     checkpoint_predictions_verified=True,test_evaluated=False)
            done.append(row);write(a.out/'progress.json',dict(status='running',runs=done));print('DONE '+json.dumps(row),flush=True)
    finally:plus.TCNPlus,plus.predict=old_model,old_pred
    write(a.out/'progress.json',dict(status='complete',runs=done))


if __name__=='__main__':main()
