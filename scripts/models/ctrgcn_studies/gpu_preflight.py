"""Check the intended full-size batch on CUDA before starting the study."""
import torch
from model_adapter import CTRGCN17

torch.set_num_threads(4)
assert torch.cuda.is_available(),'CUDA GPU unavailable'
print('GPU:',torch.cuda.get_device_name(),flush=True)
model=CTRGCN17().cuda();x=torch.randn(64,225,51,device='cuda');mask=torch.ones(64,225,device='cuda')
target=torch.arange(64,device='cuda').remainder(2).float()
loss=torch.nn.functional.binary_cross_entropy_with_logits(model(x,mask),target)
loss.backward();torch.cuda.synchronize()
assert torch.isfinite(loss)
print('Full batch64 forward/backward passed; peak allocated GB:',torch.cuda.max_memory_allocated()/1e9,flush=True)
