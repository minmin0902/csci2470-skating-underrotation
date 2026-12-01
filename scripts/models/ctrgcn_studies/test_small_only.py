"""Small CPU wiring checks, not training performance. Run inside ctrgcn_3d."""
import tempfile
import unittest
from pathlib import Path
import argparse
import numpy as np
import torch
import run_small_only as patch


class InitTests(unittest.TestCase):
    def test_width_only_source_change_and_smaller_parameter_count(self):
        original=(Path(patch.base.__file__).parent/'vendor/ctrgcn.py').read_text()
        small=(Path(patch.__file__).parent/'ctrgcn_small_core.py').read_text()
        self.assertEqual(small,original.replace('base_channel = 64','base_channel = 32'))
        old=patch.ORIGINAL_FACTORY('ctrgcn','cpu');new=patch.xavier_factory('ctrgcn','cpu')
        self.assertEqual(old.fc.in_features,256);self.assertEqual(new.fc.in_features,128)
        self.assertLess(sum(p.numel() for p in new.parameters()),sum(p.numel() for p in old.parameters()))
        self.assertEqual(new.fc.bias.abs().sum().item(),0)
        print('PARAMETERS',sum(p.numel() for p in old.parameters()),'->',sum(p.numel() for p in new.parameters()))

    def test_two_epoch_training_and_checkpoint_roundtrip(self):
        rng=np.random.default_rng(7)
        def arrays(n):
            x=rng.normal(size=(n,32,51)).astype('float32');m=np.ones((n,32),'float32')
            m[0,25:]=0;x*=m[...,None]
            return x,m,(np.arange(n)%2).astype('float32')
        tr,va=arrays(4),arrays(4)
        rows=[dict(name=f'val_{i}',jump='3T',label='ok' if i%2==0 else '<') for i in range(4)]
        previous=patch.base.make_model
        with tempfile.TemporaryDirectory() as temp:
            try:
                patch.base.make_model=patch.xavier_factory
                r=patch.base.fit('ctrgcn',3,tr,va,rows,argparse.Namespace(device='cpu',batch=2,epochs=2,patience=12),Path(temp))
            finally:patch.base.make_model=previous
            self.assertTrue(r['checkpoint_predictions_verified']);self.assertFalse(r['test_evaluated'])
            self.assertEqual(r['epochs'],2)
            patch.load_verified(Path(temp)/'ctrgcn/seed3')


if __name__=='__main__':
    torch.set_num_threads(2)
    unittest.main()
