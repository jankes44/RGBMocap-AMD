import numpy as np
import pytest
import torch
from mocap.drift_correction import apply
from mocap.correction_settings import correction_options


def test_linear_travel_removed_without_touching_height_pose_or_fingers():
 t=torch.linspace(0,1,301)
 p={'transl':torch.stack([t*.6,torch.sin(t*20)*.1,t*.4],1),'body_pose':torch.randn(301,63),'left_hand_pose':torch.randn(301,45)}
 q=apply(p,30,100)
 assert torch.max(torch.abs(q['transl'][:,[0,2]]))<1e-6
 assert torch.equal(q['transl'][:,1],p['transl'][:,1])
 assert q['body_pose'] is p['body_pose'] and q['left_hand_pose'] is p['left_hand_pose']
 assert p['transl'][-1,0]>.59
 assert apply(p,30,0) is p
 half=apply(p,30,50)
 torch.testing.assert_close(half['transl'][:,0],p['transl'][:,0]*.5)


def test_fast_weight_shifts_retained():
 t=np.arange(601)/30
 sway=.04*np.sin(2*np.pi*2*t)
 p={'transl':torch.tensor(np.column_stack([.03*t+sway,t*0,t*0]),dtype=torch.float32)}
 q=apply(p,30,100)['transl'][:,0].numpy()
 assert np.max(np.abs(q[60:-60]-sway[60:-60]))<.002
 assert abs(q[-1]-q[0])<1e-6


@pytest.mark.parametrize('bad',[-1,101,float('nan'),float('inf')])
def test_invalid_strength_rejected(bad):
 with pytest.raises(ValueError):correction_options({'drift_strength':bad})
 with pytest.raises(ValueError):apply({'transl':torch.zeros(3,3)},30,bad)


def test_defaults_and_persistence():
 assert 'drift_correction' not in correction_options()
 p=correction_options({'drift_correction':True,'drift_strength':50})
 assert p['drift_correction'] and p['drift_strength']==50
 assert correction_options(p)==p
