"""Tune 2D/3D probability fusion on validation; evaluate a frozen plan on test."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score,roc_auc_score,precision_recall_fscore_support

ALIASES={'clip':['clip_name','clip name','clip','name'],
         'p':['predicted_probability','predicted probability','probability','prob','pred_prob'],
         'split':['split'],'seed':['seed'],'label':['label']}


def read(path,split,seed_mode='individual'):
    result={}
    with Path(path).open(encoding='utf-8-sig',newline='') as stream:
        reader=csv.DictReader(stream)
        columns={c.strip().lower():c for c in reader.fieldnames or []}
        keys={k:next((columns[a] for a in names if a in columns),None) for k,names in ALIASES.items()}
        if not all(keys.values()):raise ValueError('Required CSV columns: clip_name, split, label, seed, predicted_probability')
        for row in reader:
            # Do not inspect test labels/probabilities while selecting a val plan.
            if row[keys['split']].strip().lower()!=split:continue
            clip=row[keys['clip']].strip();seed=row[keys['seed']].strip()
            if seed_mode=='mean' and seed!='mean':continue
            if seed_mode=='individual' and seed=='mean':continue
            label=row[keys['label']].strip().lower()
            if label in ('0','0.0','ok'):y=0
            elif label in ('1','1.0','q','<','<<'):y=1
            else:raise ValueError('Unknown target label: '+label)
            if 'under' in columns and int(row[columns['under']])!=y:raise ValueError('under disagrees with label')
            p=float(row[keys['p']])
            if not clip or not seed or not np.isfinite(p) or not 0<=p<=1:raise ValueError('Invalid clip/seed/probability')
            key=(clip,seed)
            if key in result:raise ValueError('Duplicate clip/seed: '+str(key))
            result[key]=(y,p)
    if not result:raise ValueError('No '+split+' rows')
    return result


def align(a,b,expected_seeds):
    if set(a)!=set(b):raise ValueError('2D/3D clip+seed keys differ; refusing a silent intersection')
    clips=sorted({c for c,s in a});seeds=sorted({s for c,s in a})
    if len(seeds)!=expected_seeds:raise ValueError('Unexpected number of seeds')
    y=[];pa=[];pb=[]
    for c in clips:
        if {s for cc,s in a if cc==c}!=set(seeds):raise ValueError('A clip is missing a seed')
        labels={a[c,s][0] for s in seeds}|{b[c,s][0] for s in seeds}
        if len(labels)!=1:raise ValueError('Label mismatch between seeds or modalities')
        y.append(labels.pop());pa.append(np.mean([a[c,s][1] for s in seeds]));pb.append(np.mean([b[c,s][1] for s in seeds]))
    if len(set(y))!=2:raise ValueError('Both target classes must be present')
    return clips,seeds,np.array(y),np.array(pa),np.array(pb)


def threshold(y,p):
    values=np.unique(p)
    # common.best_threshold uses ascending unique candidates and first max F1.
    return float(max(values,key=lambda t:precision_recall_fscore_support(y,p>=t,average='binary',zero_division=0)[2]))


def metrics(y,p,t):
    precision,recall,f1,_=precision_recall_fscore_support(y,p>=t,average='binary',zero_division=0)
    return {'pr_auc_ap':float(average_precision_score(y,p)),'roc_auc':float(roc_auc_score(y,p)),
            'precision':float(precision),'recall':float(recall),'f1':float(f1),'threshold_from_val':t}


def checksum(value):return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


def tune(two_d,three_d,expected_seeds=5,seed_mode='individual'):
    a=read(two_d,'val',seed_mode);b=read(three_d,'val',seed_mode)
    clips,seeds,y,p2,p3=align(a,b,1 if seed_mode=='mean' else expected_seeds)
    grid=[{'weight_2d':i/20,'val_ap':float(average_precision_score(y,i/20*p2+(1-i/20)*p3))} for i in range(21)]
    best=max(grid,key=lambda r:(r['val_ap'],-abs(r['weight_2d']-.5)))
    w=best['weight_2d'];ps={'2d':p2,'3d':p3,'fusion':w*p2+(1-w)*p3}
    plan={'schema':'frozen-score-fusion-v1','seed_mode':seed_mode,'method':'Use supplied mean rows, then weighted probability fusion.' if seed_mode=='mean' else 'Average seeds within each modality, then weighted probability fusion.',
          'weight_2d':w,'weight_3d':1-w,'seeds':seeds,'val_clips':clips,'val_labels':y.tolist(),
          'selection_metric':'sklearn average_precision_score; same as inspected local common.py snapshot',
          'thresholds':{k:threshold(y,p) for k,p in ps.items()},
          'val_results':{k:metrics(y,p,threshold(y,p)) for k,p in ps.items()},'val_weight_grid':grid,
          'val_predictions_sha256':checksum({'2d':sorted((c,s,*v) for (c,s),v in a.items()),'3d':sorted((c,s,*v) for (c,s),v in b.items())}),
          'test_used_for_selection':False}
    plan['plan_id']=checksum(plan)
    return plan


def evaluate(plan,two_d,three_d):
    copy=dict(plan);plan_id=copy.pop('plan_id')
    if plan.get('schema')!='frozen-score-fusion-v1' or checksum(copy)!=plan_id:raise ValueError('Plan was changed after tuning')
    mode=plan.get('seed_mode','individual')
    a,b=read(two_d,'val',mode),read(three_d,'val',mode)
    signature=checksum({'2d':sorted((c,s,*v) for (c,s),v in a.items()),'3d':sorted((c,s,*v) for (c,s),v in b.items())})
    if signature!=plan['val_predictions_sha256']:raise ValueError('Validation input changed after tuning')
    clips,seeds,y,p2,p3=align(read(two_d,'test',mode),read(three_d,'test',mode),len(plan['seeds']))
    if seeds!=plan['seeds']:raise ValueError('Test seeds differ from validation')
    if set(clips)&set(plan['val_clips']):raise ValueError('A clip appears in both validation and test')
    w=plan['weight_2d'];ps={'2d':p2,'3d':p3,'fusion':w*p2+(1-w)*p3}
    report={'plan_id':plan_id,'test_clips':len(clips),'seeds':seeds,'positive_clips':int(y.sum()),
            'results':{k:metrics(y,p,plan['thresholds'][k]) for k,p in ps.items()},
            'weight_2d_frozen':w,'test_used_for_selection':False,
            'scope':'Aggregate held-out evaluation; scores alone cannot verify program-disjoint split construction.'}
    rows=[{'clip_name':c,'label':int(y[i]),'prob_2d':float(p2[i]),'prob_3d':float(p3[i]),'prob_fusion':float(ps['fusion'][i])} for i,c in enumerate(clips)]
    return report,rows


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('tune');p.add_argument('--2d',dest='two_d',type=Path,required=True);p.add_argument('--3d',dest='three_d',type=Path,required=True)
    p.add_argument('--expected-seeds',type=int,default=5);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--seed-mode',choices=['mean','individual'],default='mean')
    p=sub.add_parser('evaluate');p.add_argument('--2d',dest='two_d',type=Path,required=True);p.add_argument('--3d',dest='three_d',type=Path,required=True)
    p.add_argument('--plan',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    if args.out.exists():raise SystemExit('Output already exists; keep the original frozen result.')
    if args.command=='tune':
        plan=tune(args.two_d,args.three_d,args.expected_seeds,args.seed_mode);args.out.mkdir(parents=True)
        (args.out/'plan.json').write_text(json.dumps(plan,indent=2));print(json.dumps(plan['val_results'],indent=2))
    else:
        report,rows=evaluate(json.loads(args.plan.read_text()),args.two_d,args.three_d);args.out.mkdir(parents=True)
        (args.out/'test_results.json').write_text(json.dumps(report,indent=2))
        with (args.out/'test_predictions.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
        print(json.dumps(report,indent=2))


if __name__=='__main__':main()
