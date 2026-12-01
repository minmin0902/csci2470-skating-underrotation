"""Only base channels change:64->32. Reuse the exact original masked forward."""
from ctrgcn_small_core import Model
from model_adapter import CTRGCN17

class CTRGCN32(Model):
    def __init__(self):
        super().__init__(num_class=1,num_point=17,num_person=1,graph='coco_graph.Graph',in_channels=3,drop_out=0,adaptive=True)
    forward = CTRGCN17.forward
