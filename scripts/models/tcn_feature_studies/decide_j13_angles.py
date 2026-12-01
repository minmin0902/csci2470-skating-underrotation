import json
import numpy as np
from run_screen import ROOT,write


def main():
    root=ROOT/'joint_followup';state=json.loads((root/'angles_pilot/progress.json').read_text());assert state['status']=='complete'
    by={r['seed']:r for r in state['runs']};assert set(by)=={0,1} and len(state['runs'])==2
    reference=json.loads((ROOT/'joint_ablation/report/results.json').read_text())['confirmation']['j13']['aps'][:2]
    values=[by[s]['val_ap'] for s in (0,1)];delta=np.array(values)-reference
    result=dict(reference_j13_aps=reference,angles_aps=values,paired_gains=delta.tolist(),mean_gain=float(delta.mean()),
                extend=bool(min(delta)>=0 and delta.mean()>=.01),test_used_for_selection=False)
    write(root/'angles_decision.json',result);print(json.dumps(result,indent=2))


if __name__=='__main__':main()
