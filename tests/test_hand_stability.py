import numpy as np
import torch
import pytest
from types import SimpleNamespace
from scipy.spatial.transform import Rotation as R
from mocap.hand_wrists import stable_observations
from mocap.hand_assignment import assign
from mocap.hand_smoothing import apply
from mocap.correction_settings import correction_options


def test_crossing_keeps_handed_identity_and_unique_boxes():
 boxes=np.array([[40,40,60,60],[50,40,70,60]])
 wrists=np.array([[60,50,1],[50,50,1]])
 result,valid,scores=assign(boxes,np.array([.8,.8]),np.array([0,1]),wrists,[0,0,100,200])
 np.testing.assert_array_equal(result,boxes)
 assert valid.all()


def test_strong_duplicate_wins_and_empty_is_missing():
 wrists=np.array([[50,50,1],[150,50,1]])
 boxes=np.array([[40,40,60,60],[39,39,63,63]])
 _,valid,scores=assign(boxes,np.array([.35,.8]),np.array([0,0]),wrists,[0,0,200,300])
 assert valid.tolist()==[True,False]
 assert scores[0]==pytest.approx(.8)
 assert not assign([],[],[],wrists,[0,0,200,300])[1].any()


def test_single_frame_flip_rejected_but_real_turn_retained():
 angles=np.linspace(0,120,61);angles[30]+=175
 obs=R.from_euler('y',angles,degrees=True).as_matrix()
 result,trust=stable_observations(obs,np.ones(61,bool),np.ones(61),30)
 truth=R.from_euler('y',np.linspace(0,120,61),degrees=True).as_matrix()
 error=np.rad2deg(R.from_matrix(truth.swapaxes(-1,-2)@result).magnitude())
 assert error[5:-5].max()<1
 assert trust.min()>.99


def test_confidence_dip_does_not_snap_to_body_and_long_gap_stays_missing():
 obs=np.tile(np.eye(3),(40,1,1));valid=np.ones(40,bool);score=np.ones(40)
 score[15]=.31
 _,trust=stable_observations(obs,valid,score,30)
 assert trust[15]>.7
 valid[20:30]=False
 _,trust=stable_observations(obs,valid,score,30)
 assert np.all(trust[20:30]==0)


@pytest.mark.parametrize('ms',[40,60,80])
def test_optional_smoothing_preserves_other_body_and_uses_hand_mean(ms):
 rng=np.random.default_rng(42)
 params={k:torch.tensor(rng.normal(0,.1,(41,n)),dtype=torch.float32) for k,n in [('body_pose',63),('global_orient',3),('transl',3),('betas',10),('left_hand_pose',45),('right_hand_pose',45)]}
 original={k:v.clone() for k,v in params.items()}
 body=SimpleNamespace(left_hand_mean=torch.ones(45)*.2,right_hand_mean=torch.ones(45)*-.1)
 out=apply(params,body,30,ms)
 assert torch.equal(out['body_pose'][:,:57],params['body_pose'][:,:57])
 for k in ('global_orient','transl','betas'):assert out[k] is params[k]
 for k in params:assert torch.equal(params[k],original[k])
 for k in ('left_hand_pose','right_hand_pose'):assert not torch.equal(out[k],params[k])
 options=correction_options({'hand_smoothing':True,'hand_smoothing_ms':ms})
 assert correction_options(options)==options
 assert 'hand_smoothing' not in correction_options()
