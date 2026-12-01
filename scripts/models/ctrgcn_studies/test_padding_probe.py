import unittest
import numpy as np
import torch
import padding_probe as probe


class ProbeTests(unittest.TestCase):
    def test_padding_preserves_all_original_values_and_valid_lengths(self):
        x=np.arange(2*8*51,dtype=np.float32).reshape(2,8,51)
        mask=np.ones((2,8),np.float32);mask[1,5:]=0;x*=mask[...,None]
        xx,mm=probe.append_padding(x,mask,32)
        np.testing.assert_array_equal(xx[:,:8],x);np.testing.assert_array_equal(mm[:,:8],mask)
        self.assertEqual(xx[:,8:].sum(),0);self.assertEqual(mm[:,8:].sum(),0)
        np.testing.assert_array_equal(mm.sum(1),mask.sum(1))

    def test_detects_sensitive_model_but_not_masked_pool(self):
        class Dummy(torch.nn.Module):
            def __init__(self,masked):super().__init__();self.masked=masked
            def forward(self,x,m):
                return (x[...,0]*m).sum(1)/m.sum(1) if self.masked else x[...,0].mean(1)
        x=np.ones((2,8,51),np.float32);m=np.ones((2,8),np.float32)
        xx,mm=probe.append_padding(x,m,32)
        for masked in (True,False):
            model=Dummy(masked)
            l0,p0=probe.infer(model,x,m,'ctrgcn','cpu');l1,p1=probe.infer(model,xx,mm,'ctrgcn','cpu')
            change=probe.statistics(p0,p1,l0,l1)['max_abs_probability_change']
            if masked:self.assertEqual(change,0)
            else:self.assertGreater(change,.1)

    def test_actual_ctr_eval_outputs_finite_and_buffers_frozen(self):
        torch.manual_seed(1);model=probe.base.make_model('ctrgcn','cpu').eval()
        original={k:v.clone() for k,v in model.state_dict().items()}
        rng=np.random.default_rng(1);x=rng.normal(size=(2,32,51)).astype('float32')
        m=np.ones((2,32),np.float32);m[1,25:]=0;x*=m[...,None]
        p0=None
        for extra in (0,32,64):
            xx,mm=probe.append_padding(x,m,extra)
            logits,p=probe.infer(model,xx,mm,'ctrgcn','cpu')
            self.assertEqual(p.shape,(2,));self.assertTrue(np.isfinite(p).all())
            if extra==0:p0=p
        _,again=probe.infer(model,x,m,'ctrgcn','cpu');np.testing.assert_array_equal(again,p0)
        for k,v in original.items():torch.testing.assert_close(v,model.state_dict()[k],atol=0,rtol=0)


if __name__=='__main__':
    torch.set_num_threads(2)
    unittest.main()
