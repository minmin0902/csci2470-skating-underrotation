"""Check graph/layout, final pooling, gradients, serialization and CPU timing."""
import io
import json
import time

import numpy as np
import torch

from coco_graph import Graph,EDGES
from model_adapter import CTRGCN17,masked_pool


def main():
    torch.set_num_threads(2);torch.manual_seed(2470)
    a=Graph().A;assert a.shape==(3,17,17) and np.isfinite(a).all()
    visited={0}
    for _ in range(17):
        for i,j in EDGES:
            if i in visited or j in visited:visited.update((i,j))
    assert len(visited)==17
    torch.testing.assert_close(masked_pool(torch.tensor([[[[1.],[3.],[1000.]]]]),torch.tensor([2])),torch.tensor([[2.]]))
    model=CTRGCN17();x=torch.randn(2,225,51);m=torch.ones(2,225);m[1,113:]=0
    start=time.monotonic();model.train();out=model(x,m)
    assert out.shape==(2,) and torch.isfinite(out).all()
    loss=torch.nn.functional.binary_cross_entropy_with_logits(out,torch.tensor([0.,1.]))
    loss.backward();assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    backward_seconds=time.monotonic()-start
    model.eval()
    with torch.no_grad():
        pred=model(x,m);changed=x.clone();changed[1,113:]=1000
        torch.testing.assert_close(pred,model(changed,m),atol=1e-6,rtol=1e-6)
        f=io.BytesIO();torch.save(model.state_dict(),f);f.seek(0)
        restored=CTRGCN17().eval();restored.load_state_dict(torch.load(f,weights_only=True))
        torch.testing.assert_close(pred,restored(x,m),atol=0,rtol=0)
    result=dict(parameters=sum(p.numel() for p in model.parameters()),batch2_forward_backward_seconds=backward_seconds,
                graph_connected=True,pooling_excludes_padding=True,input_layout_and_backward=True,padded_input_values_ignored=True,serialization_verified=True)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
