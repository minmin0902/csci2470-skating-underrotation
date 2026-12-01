"""Apply the joint-ablation's predeclared budget gate without looking at test."""
import json
import numpy as np
from run_screen import ROOT,write


def choose(reference,candidates):
    rows=[]
    for name,p in candidates.items():
        delta=np.asarray(p)-np.asarray(reference)
        assert delta.shape==(2,) and np.isfinite(delta).all()
        rows.append(dict(mode=name,pilot_aps=p,mean_val_ap=float(np.mean(p)),
                         paired_gains=delta.tolist(),mean_gain=float(delta.mean()),
                         eligible=bool(min(delta)>=0 and delta.mean()>=.01)))
    eligible=[r for r in rows if r['eligible']]
    best=max(eligible,key=lambda r:(r['mean_val_ap'],r['mode']=='j13'))['mode'] if eligible else None
    return dict(reference_aps=reference,candidates=rows,selected_extension=best,test_used_for_selection=False)


def main():
    root=ROOT/'joint_ablation'
    ref=json.loads((ROOT/'confirm5/report/results.json').read_text())['metrics']['baseline_per_seed_ap'][:2]
    candidates={}
    for mode in ('j13','j13_bones'):
        state=json.loads((root/(mode+'_pilot')/'progress.json').read_text())
        assert state['status']=='complete'
        by={r['seed']:r for r in state['runs']}
        assert set(by)=={0,1} and len(state['runs'])==2
        assert all(r['checkpoint_predictions_verified'] and not r['test_evaluated'] for r in by.values())
        candidates[mode]=[by[s]['val_ap'] for s in (0,1)]
    result=choose(ref,candidates)
    write(root/'decision.json',result);print(json.dumps(result,indent=2))


if __name__=='__main__':main()
