"""13 retained coordinates plus the existing10 shoulder/hip direction features."""
import torch
from run_screen import plus,tcn
from joint_inputs import features


class Joint13Angles(tcn.TCN):
    def __init__(self,hidden=64,levels=6,drop=.2):
        super().__init__(c_in=49,hidden=hidden,levels=levels,drop=drop)
        self.directions=plus.Features(['coco3d'],False,True)

    def inputs(self,x,mask):
        return torch.cat([features(x,'j13'),self.directions(x,mask)[...,51:]],-1)

    def forward(self,x,mask,z=None):
        return super().forward(self.inputs(x,mask),mask)
