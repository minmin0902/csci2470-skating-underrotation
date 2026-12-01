import unittest
import torch
from j13_angles import Joint13Angles
from run_screen import plus


class AnglesTests(unittest.TestCase):
    def test_no_face_dependency_and_correct_dimension(self):
        model=Joint13Angles();x=torch.randn(2,8,17,3);m=torch.ones(2,8)
        b=x.clone();b[:,:,1:5]=999
        torch.testing.assert_close(model.inputs(x.flatten(-2),m),model.inputs(b.flatten(-2),m),atol=0,rtol=0)
        self.assertEqual(model.inputs(x.flatten(-2),m).shape,(2,8,49))

    def test_known_rotation_and_mirror(self):
        model=Joint13Angles();k=torch.zeros(1,3,17,3);theta=torch.tensor([0.,.4,.8])
        for l,r in ((5,6),(11,12)):
            k[0,:,l,0]=theta.cos()/2;k[0,:,r,0]=-theta.cos()/2
            k[0,:,l,2]=theta.sin()/2;k[0,:,r,2]=-theta.sin()/2
        m=torch.tensor([[1.,1.,0.]])
        f=model.inputs(k.flatten(-2),m)[...,39:]
        torch.testing.assert_close(f[0,1,0],theta[1].sin())
        self.assertEqual(f[0,2].abs().sum().item(),0)
        mirrored=k[:,:,plus.FLIP].clone();mirrored[...,0]*=-1
        g=model.inputs(mirrored.flatten(-2),m)[...,39:]
        sign=torch.tensor([-1.,1.,-1.,-1.,1.]*2)
        torch.testing.assert_close(g,f*sign)


if __name__=='__main__':torch.set_num_threads(2);unittest.main()
