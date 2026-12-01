import unittest
import numpy as np
import torch
from joint_inputs import KEEP,FLIP13,features,JointTCN
from run_screen import plus,tcn


class FeatureTests(unittest.TestCase):
    def test_removed_face_joints_have_no_effect(self):
        x=torch.randn(2,8,17,3);b=x.clone();b[:,:,1:5]=10000
        for mode in ('j13','j13_bones'):
            torch.testing.assert_close(features(x.flatten(-2),mode),features(b.flatten(-2),mode),atol=0,rtol=0)

    def test_remapped_mirror_is_consistent_for_joints_and_bones(self):
        x=torch.randn(2,8,17,3);flip=plus.FLIP
        mirrored=x[:,:,flip].clone();mirrored[...,0]*=-1
        for mode,groups in [('j13',1),('j13_bones',2)]:
            value=features(x.flatten(-2),mode).reshape(2,8,groups,13,3)
            expected=value[:,:,:,list(FLIP13)].clone();expected[...,0]*=-1
            torch.testing.assert_close(features(mirrored.flatten(-2),mode),expected.flatten(-3))

    def test_bone_difference_geometry_and_translation_invariance(self):
        x=torch.randn(2,8,17,3);f=features(x.flatten(-2),'j13_bones')
        bone=f[...,39:].reshape(2,8,13,3)
        torch.testing.assert_close(bone[...,11,:],x[...,15,:]-x[...,13,:])
        torch.testing.assert_close(bone[...,9,:],x[...,13,:]-x[...,11,:])
        shifted=features((x+torch.tensor([2.,-3.,5.])).flatten(-2),'j13_bones')
        torch.testing.assert_close(f[...,39:],shifted[...,39:],atol=2e-6,rtol=1e-5)

    def test_17_model_exactly_matches_original(self):
        torch.manual_seed(7);a=tcn.TCN().eval()
        torch.manual_seed(7);b=JointTCN('j17').eval()
        for k,v in a.state_dict().items():torch.testing.assert_close(v,b.state_dict()[k],atol=0,rtol=0)
        x=torch.randn(2,16,51);m=torch.ones(2,16);m[1,12:]=0
        with torch.no_grad():torch.testing.assert_close(a(x,m),b(x,m),atol=0,rtol=0)


if __name__=='__main__':
    torch.set_num_threads(2);unittest.main()
