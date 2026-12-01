"""CPU wiring/ablation checks, not actual training performance."""
import argparse
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch
import run_relation_mask as patch
from ctrgcn_relation_core import CTRGC


class RelationTests(unittest.TestCase):
    def test_backbone_and_rng_unchanged_full_valid_matches_old_forward(self):
        torch.manual_seed(19);old=patch.ORIGINAL_FACTORY('ctrgcn','cpu');rng=torch.random.get_rng_state()
        torch.manual_seed(19);new=patch.xavier_factory('ctrgcn','cpu')
        self.assertTrue(torch.equal(rng,torch.random.get_rng_state()))
        self.assertEqual(set(old.state_dict()),set(new.state_dict()))
        for k,v in old.state_dict().items():
            if not k.startswith('fc.'):torch.testing.assert_close(v,new.state_dict()[k],atol=0,rtol=0)
        self.assertEqual(sum(p.numel() for p in new.parameters()),1421231)
        old.load_state_dict(new.state_dict());old.eval();new.eval()
        x=torch.randn(2,32,51);m=torch.ones(2,32)
        with torch.no_grad():torch.testing.assert_close(old(x,m),new(x,m),atol=2e-5,rtol=1e-4)

    def test_relation_ignores_invalid_tail_even_when_nonzero(self):
        torch.manual_seed(3);relation=CTRGC(3,8).eval()
        short=torch.randn(2,8,3) # N,V,C
        x=torch.randn(2,3,9,8);extra=torch.randn(2,3,16,8)*100
        extended=torch.cat([x,extra],2)
        mask=torch.cat([torch.ones(2,9),torch.zeros(2,16)],1)
        with torch.no_grad():
            cropped=relation(x,alpha=.7)
            padded=relation(extended,alpha=.7,mask=mask)
        torch.testing.assert_close(cropped,padded[:,:,:9],atol=2e-5,rtol=1e-4)
        with self.assertRaises(ValueError):relation(extended,mask=mask*0)

    def test_layer_masks_follow_both_downsampling_strides(self):
        model=patch.xavier_factory('ctrgcn','cpu').eval();seen=[];handles=[]
        def capture(module,args,kwargs):seen.append(tuple(kwargs['mask'].sum(1).tolist()))
        for i in range(1,11):handles.append(getattr(model,f'l{i}').gcn1.register_forward_pre_hook(capture,with_kwargs=True))
        x=torch.randn(2,33,51);m=torch.ones(2,33);m[1,25:]=0;x*=m[...,None]
        try:
            with torch.no_grad():y=model(x,m)
        finally:
            for h in handles:h.remove()
        self.assertTrue(torch.isfinite(y).all())
        self.assertEqual(seen,[(33,25)]*5+[(17,13)]*3+[(9,7)]*2)

    def test_synthetic_training_and_checkpoint_reload(self):
        rng=np.random.default_rng(5)
        def arrays():
            x=rng.normal(size=(4,33,51)).astype('float32');m=np.ones((4,33),'float32');m[0,25:]=0;x*=m[...,None]
            return x,m,np.array([0,1,0,1],dtype='float32')
        rows=[dict(name=f'v{i}',jump='3T',label='<' if i%2 else 'ok') for i in range(4)]
        original=patch.base.make_model
        with tempfile.TemporaryDirectory() as tmp:
            try:
                patch.base.make_model=patch.xavier_factory
                r=patch.base.fit('ctrgcn',4,arrays(),arrays(),rows,argparse.Namespace(device='cpu',batch=2,epochs=2,patience=12),Path(tmp))
            finally:patch.base.make_model=original
            self.assertTrue(r['checkpoint_predictions_verified']);self.assertFalse(r['test_evaluated'])
            patch.load_verified(Path(tmp)/'ctrgcn/seed4')


if __name__=='__main__':
    torch.set_num_threads(2)
    unittest.main()
