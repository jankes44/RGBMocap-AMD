import numpy as np
import pytest
from types import SimpleNamespace
from mocap.face_filter import filter_values
from mocap.hand_placement import align,refine


def test_face_spike_removed_without_treating_blink_as_outlier():
 x=np.zeros((21,2),np.float32);x[10]=1
 out=filter_values(x,np.ones(21,bool),30,40,channels=['jawOpen','eyeBlinkLeft'])
 assert out[:,0].max()==0
 assert out[:,1].max()>.3
 assert np.argmax(out[:,1])==10


def test_face_gap_recovery_starts_from_held_pose():
 x=np.zeros((30,2),np.float32);x[20:]=1;valid=np.ones(30,bool);valid[10:20]=False
 out=filter_values(x,valid,30,40,channels=['jawOpen','mouthSmileLeft'])
 np.testing.assert_array_equal(out[20],out[9])
 assert np.all(np.diff(out[20:25,0])>=0)
 assert out[25,0]>.99


@pytest.mark.parametrize('ms',[40,60,80])
def test_face_constant_and_missing_frames_preserved(ms):
 x=np.full((30,5,2),.2,np.float32);valid=np.ones(30,bool);valid[15:18]=False;x[~valid]=0
 out=filter_values(x,valid,30,ms)
 np.testing.assert_array_equal(out,x)


def test_arm_alignment_maps_direction_without_scaling():
 r=align(np.array([1.,0,0]),np.array([0.,1,1]))
 np.testing.assert_allclose(r@np.array([1.,0,0]),np.array([0,1,1])/np.sqrt(2),atol=1e-7)
 np.testing.assert_allclose(r.T@r,np.eye(3),atol=1e-7)


def test_nonoverlapping_hands_leave_all_motion_exact_without_model():
 params={'sentinel':object()};boxes=np.tile([[0,0,10,10],[100,100,110,110]],(20,1,1))
 out,report=refine(params,None,None,None,None,np.zeros((20,2,2)),boxes,np.ones((20,2),bool),np.ones((20,2)),30)
 assert out is params and report['frames_adjusted']==0
