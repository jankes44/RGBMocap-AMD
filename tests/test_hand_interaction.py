import json
import numpy as np
import pytest
import torch
from mocap import hand_wrists, hand_interaction


@pytest.mark.parametrize('case', ['separate', 'missing', 'uncertain'])
def test_unsupported_interaction_is_exact_noop(tmp_path, monkeypatch, case):
    n=12
    boxes=np.tile([[0,0,20,20],[10,0,30,20]],(n,1,1))
    valid=np.ones((n,2),bool);scores=np.ones((n,2))
    if case=='separate':boxes[:,1]+=50
    if case=='missing':valid[:,1]=False
    if case=='uncertain':scores[:,1]=.2
    monkeypatch.setattr(hand_wrists,'observations',lambda p:(None,valid,scores,{}))
    (tmp_path/'hand_wrists.json').write_text(json.dumps({'file':'obs.npz'}))
    np.savez(tmp_path/'obs.npz',boxes=boxes)
    params={'body_pose':torch.randn(n,63),'left_hand_pose':torch.randn(n,45),'right_hand_pose':torch.randn(n,45)}
    result,report,_=hand_interaction.apply(tmp_path,params,30)
    assert result is params
    assert report['frames_adjusted']==0


def test_mismatched_observations_rejected(tmp_path,monkeypatch):
    monkeypatch.setattr(hand_wrists,'observations',lambda p:(None,np.ones((4,2),bool),np.ones((4,2)),{}))
    (tmp_path/'hand_wrists.json').write_text(json.dumps({'file':'obs.npz'}))
    np.savez(tmp_path/'obs.npz',boxes=np.zeros((4,2,4)))
    with pytest.raises(ValueError,match='do not match'):
        hand_interaction.apply(tmp_path,{'body_pose':torch.zeros(5,63)},30)


def test_surface_clearance_separates_overlap_and_leaves_clear_surfaces():
    xy=np.array([(x,y) for x in np.linspace(-.01,.01,5) for y in np.linspace(-.01,.01,5)])
    front=np.column_stack([xy,np.full(len(xy),.02)])
    back=np.column_stack([xy,np.full(len(xy),.01)])
    axis=np.array([0.,0.,1.])
    shift=hand_interaction.clearance(front,back,axis,.004)
    assert shift==pytest.approx(.012)
    assert hand_interaction.clearance(front,back+axis*shift,axis,.004)==pytest.approx(0,abs=1e-8)
    assert hand_interaction.clearance(front,back+[1,0,0],axis,.004)==0
