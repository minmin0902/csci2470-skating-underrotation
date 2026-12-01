"""3D-only COCO17 ->13-joint ablation, optional deterministic bone vectors.

Operate AFTER the unchanged common.normalize and AFTER original COCO mirror
augmentation. Keep the full17 representation at the dataset/augmentation boundary.
"""
import torch
from run_screen import tcn

KEEP=(0,5,6,7,8,9,10,11,12,13,14,15,16)
FLIP13=(0,2,1,4,3,6,5,8,7,10,9,12,11)
MODES={'j17':51,'j13':39,'j13_bones':78}


def features(x,mode):
    if mode=='j17':return x
    k=x.reshape(*x.shape[:-1],17,3)
    q=k[...,list(KEEP),:]
    if mode=='j13':return q.flatten(-2)
    if mode!='j13_bones':raise ValueError(mode)
    shoulder=(q[...,1,:]+q[...,2,:])/2
    hip=(q[...,7,:]+q[...,8,:])/2
    # Parent order corresponds to KEEP: nose->midshoulder; shoulders->same-side
    # hip; elbows->shoulder; wrists->elbow; hips->midhip; knees->hip; ankles->knee.
    parents=torch.stack([shoulder,q[...,7,:],q[...,8,:],q[...,1,:],q[...,2,:],
                         q[...,3,:],q[...,4,:],hip,hip,q[...,7,:],q[...,8,:],
                         q[...,9,:],q[...,10,:]],dim=-2)
    return torch.cat([q.flatten(-2),(q-parents).flatten(-2)],dim=-1)


class JointTCN(tcn.TCN):
    def __init__(self,mode,hidden=64,levels=6,drop=.2):
        self.mode=mode
        super().__init__(c_in=MODES[mode],hidden=hidden,levels=levels,drop=drop)

    def forward(self,x,mask,z=None):
        return super().forward(features(x,self.mode),mask)
