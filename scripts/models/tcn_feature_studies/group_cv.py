"""Program-grouped development reassessment with strictly separate early stop.

Three fixed outer folds assess17/13 models. Within each outer training set,
10% of programs form an inner early-stopping/threshold set. Outer predictions
are computed only after a selected checkpoint/threshold has been serialized.
No test arrays, model search or outer-score-dependent choices.
"""
import argparse,csv,hashlib,json,time
from pathlib import Path
import numpy as np
import torch
from sklearn.model_selection import StratifiedGroupKFold
from run_screen import ROOT,plus,tcn,prepare,sha,write,scores
from common import make_arrays,val_split,best_threshold
from joint_inputs import JointTCN

BASE=ROOT/'joint_followup/group_cv'
CONFIG=dict(hidden=64,levels=6,drop=.2,lr=.001,weight_decay=.001,batch=64,epochs=60,patience=12)


def signature(v):return hashlib.sha256(json.dumps(v,sort_keys=True).encode()).hexdigest()


def split_plan(rows):
    y=np.array([int(r['label']!='ok') for r in rows]);groups=np.array([r['sample'] for r in rows])
    splitter=StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=247031)
    by_name={r['name']:i for i,r in enumerate(rows)};folds=[]
    for fold,(fit,assessment) in enumerate(splitter.split(np.zeros(len(rows)),y,groups)):
        tr,inner=val_split([rows[i] for i in fit],frac=.1,seed=247100+fold)
        train=[by_name[r['name']] for r in tr];early=[by_name[r['name']] for r in inner]
        parts={'train':train,'inner_stop':early,'outer_assessment':assessment.tolist()}
        for a,b in [('train','inner_stop'),('train','outer_assessment'),('inner_stop','outer_assessment')]:
            assert not set(groups[parts[a]])&set(groups[parts[b]])
            assert not set(parts[a])&set(parts[b])
        assert set(sum(parts.values(),[]))==set(range(len(rows)))
        assert all(len(set(y[idx]))==2 for idx in parts.values())
        folds.append(dict(fold=fold,indices=parts,counts={k:dict(clips=len(ix),programs=len(set(groups[ix])),positives=int(y[ix].sum())) for k,ix in parts.items()}))
    outer=[i for f in folds for i in f['indices']['outer_assessment']]
    assert sorted(outer)==list(range(len(rows)))
    return dict(rows=[dict(name=r['name'],sample=r['sample'],label=r['label']) for r in rows],folds=folds,
                group_key='sample/program',outer_seed=247031,inner_seeds=[247100,247101,247102])


def source_hashes():
    return {n:sha(ROOT/n) for n in ['group_cv.py','joint_inputs.py','run_screen.py']}


def prepare_plan():
    if BASE.exists():raise SystemExit('CV plan already exists; reuse it without regenerating splits')
    tr,va,te=prepare();rows=sorted(tr+va,key=lambda r:(r['sample'],r['name']))
    assert not {r['sample'] for r in rows}&{r['sample'] for r in te}
    anchor=json.loads((ROOT/'screen_seed0/manifest.json').read_text())
    for n,h in anchor['data_hashes'].items():assert sha(ROOT/'project/dataset/ours'/n)==h
    for n,h in anchor['upstream_hashes'].items():assert sha(ROOT/'project/scripts/models'/n)==h
    plan=split_plan(rows);plan.update(config=CONFIG,source_hashes=source_hashes(),reference_manifest_sha256=sha(ROOT/'screen_seed0/manifest.json'),
                                    test_evaluated=False,original_test_programs_excluded=True)
    BASE.mkdir(parents=True)
    x,m,y=make_arrays(rows,'coco3d');np.savez_compressed(BASE/'development_arrays.npz',X=x,M=m,y=y)
    plan['array_sha256']=sha(BASE/'development_arrays.npz');plan['plan_id']=signature(plan)
    write(BASE/'plan.json',plan)
    print(json.dumps([f['counts'] for f in plan['folds']],indent=2))


@torch.no_grad()
def predict(model,arrays,lossf,batch=256):
    model.eval();X,M,y=arrays;pp=[];total=0.
    for i in range(0,len(y),batch):
        x,m,yy=[torch.from_numpy(v[i:i+batch]).to(tcn.DEV) for v in (X,M,y)]
        logits=model(x,m);pp.append(logits.sigmoid().cpu().numpy());total+=float(lossf(logits,yy))*len(yy)
    p=np.concatenate(pp);return p,float(scores(y,p,.5)['pr_auc']),total/len(y)


def fit_inner(mode,seed,tr,inner,folder,config=CONFIG):
    torch.manual_seed(seed);np.random.seed(seed)
    model=JointTCN(mode,config['hidden'],config['levels'],config['drop']).to(tcn.DEV)
    optimizer=torch.optim.AdamW(model.parameters(),lr=config['lr'],weight_decay=config['weight_decay'])
    lossf=torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1-tr[2].mean())/tr[2].mean(),device=tcn.DEV))
    X,M,y=[torch.from_numpy(v).to(tcn.DEV) for v in tr]
    best=-1.;wait=0;history=[];start=time.monotonic();best_epoch=None
    for epoch in range(1,config['epochs']+1):
        model.train();total=0.
        for ix in torch.randperm(len(y),device=tcn.DEV).split(config['batch']):
            loss=lossf(model(plus.augment(X[ix],1),M[ix]),y[ix]);optimizer.zero_grad();loss.backward();optimizer.step()
            total+=float(loss.detach())*len(ix)
        p,ap,vloss=predict(model,inner,lossf)
        if ap>best:
            best=ap;wait=0;best_epoch=epoch;best_p=p.copy()
            torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},folder/'best.pt')
        else:wait+=1
        history.append(dict(epoch=epoch,train_augmented_bce=total/len(y),inner_stop_ap=ap,inner_stop_bce=vloss,
                            best_inner_ap=best,best_epoch=best_epoch,patience_used=wait,seconds=time.monotonic()-start))
        write(folder/'curve.json',history)
        if epoch%5==0:print(f'{folder.name} epoch={epoch} inner_AP={ap:.4f} best_inner_AP={best:.4f}',flush=True)
        if wait>=config['patience']:break
    restored=JointTCN(mode,config['hidden'],config['levels'],config['drop']).to(tcn.DEV)
    restored.load_state_dict(torch.load(folder/'best.pt',map_location=tcn.DEV,weights_only=True))
    p,ap,_=predict(restored,inner,lossf);np.testing.assert_allclose(p,best_p,atol=1e-6,rtol=1e-6)
    selection=dict(best_epoch=best_epoch,epochs=len(history),best_inner_ap=best,threshold=best_threshold(inner[2],p),
                   checkpoint_sha256=sha(folder/'best.pt'),checkpoint_predictions_verified=True,
                   selection_data='inner_stop ONLY; no outer-assessment input passed to fit_inner',test_evaluated=False)
    # This file must exist before any outer-assessment inference.
    write(folder/'selection.json',selection)
    return restored,lossf,selection


def run(folds):
    torch.set_num_threads(2);plan=json.loads((BASE/'plan.json').read_text())
    copy=dict(plan);pid=copy.pop('plan_id');assert signature(copy)==pid
    assert plan['source_hashes']==source_hashes()
    assert sha(BASE/'development_arrays.npz')==plan['array_sha256']
    data=np.load(BASE/'development_arrays.npz');arrays=(data['X'],data['M'],data['y'])
    runtime=dict(torch=torch.__version__,device=str(tcn.DEV),threads=2,plan_id=pid)
    for fold in folds:
        f=plan['folds'][fold];indices=f['indices']
        tr=tuple(v[indices['train']] for v in arrays);inner=tuple(v[indices['inner_stop']] for v in arrays)
        outer=tuple(v[indices['outer_assessment']] for v in arrays)
        for seed in (0,1):
            for mode in ('j17','j13'):
                folder=BASE/f'fold{fold}'/f'{mode}_seed{seed}';folder.mkdir(parents=True,exist_ok=True)
                if (folder/'result.json').exists():
                    old=json.loads((folder/'result.json').read_text());assert old['runtime']==runtime
                    assert old['checkpoint_sha256']==sha(folder/'best.pt') and old['prediction_sha256']==sha(folder/'assessment.csv')
                    print(f'REUSE fold{fold} {mode} seed{seed}',flush=True);continue
                print(f'START fold{fold} {mode} seed{seed}',flush=True);start=time.monotonic()
                model,lossf,selection=fit_inner(mode,seed,tr,inner,folder)
                assert (folder/'selection.json').is_file()
                p,ap,loss=predict(model,outer,lossf)
                with (folder/'assessment.csv').open('w',newline='') as stream:
                    w=csv.DictWriter(stream,fieldnames=['name','program','fold','role','under','mode','seed','prob']);w.writeheader()
                    for index,y,prob in zip(indices['outer_assessment'],outer[2],p):
                        r=plan['rows'][index];w.writerow(dict(name=r['name'],program=r['sample'],fold=fold,role='outer_assessment',under=int(y),mode=mode,seed=seed,prob=float(prob)))
                result=dict(fold=fold,mode=mode,seed=seed,assessment_metrics={k:float(v) for k,v in scores(outer[2],p,selection['threshold']).items()},
                            assessment_bce=loss,selection=selection,seconds=time.monotonic()-start,
                            checkpoint_sha256=sha(folder/'best.pt'),prediction_sha256=sha(folder/'assessment.csv'),runtime=runtime,
                            outer_used_for_selection=False,test_evaluated=False)
                write(folder/'result.json',result)
                print('DONE '+json.dumps(dict(fold=fold,mode=mode,seed=seed,outer_AP=ap,epochs=selection['epochs'],seconds=result['seconds'])),flush=True)
    write(BASE/('worker_'+'_'.join(map(str,folds))+'.json'),dict(status='complete',folds=folds,runtime=runtime))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','run']);p.add_argument('--folds',nargs='+',type=int,choices=[0,1,2],default=[0,1,2]);a=p.parse_args()
    if a.command=='prepare':prepare_plan()
    else:run(a.folds)
