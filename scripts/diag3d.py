import json,numpy as np,matplotlib;matplotlib.use("Agg");import matplotlib.pyplot as plt,os
from rot3d import yaw_deg,to_sec,planned_rot
A=os.path.expanduser("~/skate/FineFS/annotation");S=os.path.expanduser("~/scratch/FineFS/skeleton")
fig,ax=plt.subplots(6,1,figsize=(8,14));k=0
for sid in range(0,30):
  P=np.load(f"{S}/{sid}.npz")["reconstruction"]
  for ek,e in json.load(open(f"{A}/{sid}.json"))["executed_element"].items():
    if k>=6 or e.get("coarse_class")!="jump" or e.get("jump_comb")!=0:continue
    a,b=e["time"].split(",");i0,i1=int((to_sec(a)-.5)*25),int((to_sec(b)+.5)*25)
    y=yaw_deg(P[i0:i1]);om=np.abs(np.diff(y))*25
    print(sid,ek,e["element"],e.get("info"),"net",round(abs(y[-1]-y[0])),"range",round(y.max()-y.min()),"max_omega",round(om.max()),"planned",planned_rot(e["element"])*360)
    ax[k].plot(np.arange(len(y))/25,y,".-");ax[k].set_title(f"{sid} {e['element']} {e.get('info')}",fontsize=8);k+=1
plt.tight_layout();plt.savefig(os.path.expanduser("~/skate/diag3d.png"),dpi=90)
