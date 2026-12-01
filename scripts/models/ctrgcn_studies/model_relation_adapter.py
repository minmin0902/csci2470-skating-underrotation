"""Official CTR-GCN core, COCO17/single-person/binary head, masked final pooling.

Temporal relation averages exclude padding; BatchNorm/convolutions are not
fully padding-aware. Final pooling excludes padded positions, not all indirect
padding effects in the backbone. Input padding is zeroed before the backbone.
"""
import torch
from ctrgcn_relation_core import Model


def masked_pool(x, lengths):
    valid=torch.arange(x.shape[2],device=x.device)[None,:] < lengths[:,None]
    return (x*valid[:,None,:,None]).sum((2,3))/(lengths*x.shape[3]).clamp(min=1)[:,None]


class RelationMaskedCTR(Model):
    def __init__(self):
        super().__init__(num_class=1,num_point=17,num_person=1,graph='coco_graph.Graph',
                         in_channels=3,drop_out=0,adaptive=True)

    def forward(self,x,mask):
        n,t,c=x.shape
        assert c==51 and mask.shape==(n,t)
        lengths=mask.sum(1).long()
        if not bool((lengths>0).all()):raise ValueError('Empty sequence')
        expected=torch.arange(t,device=x.device)[None,:] < lengths[:,None]
        if not torch.equal(expected,mask>0):raise ValueError('Padding mask must be a contiguous valid prefix')
        # Same COCO ordering as common.make_arrays: (N,T,17,3).
        x=(x*mask[:,:,None]).reshape(n,t,17,3).permute(0,2,3,1).contiguous().view(n,51,t)
        x=self.data_bn(x).view(n,17,3,t).permute(0,2,3,1).contiguous()
        for index in range(1,11):
            temporal_mask = torch.arange(x.shape[2], device=x.device)[None, :] < lengths[:, None]
            x=getattr(self,f'l{index}')(x, mask=temporal_mask)
            if index in (5,8):lengths=(lengths+1)//2
        return self.fc(self.drop_out(masked_pool(x,lengths))).squeeze(1)
