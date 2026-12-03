import numpy as np
import pytest
from mocap.instant_contacts import image_evidence
from mocap.correction import prepare_contacts


def observations(n=90):
    joints=np.full((n,70,2),200.,dtype=np.float32)
    boxes=np.tile([50,20,350,420],(n,1))
    return joints,boxes


def probes(n=90):
    p=np.zeros((n,4,3),np.float32)
    p[:,2:,0]=.25;p[:,[1,3],2]=.15
    return p


def active(p,evidence=None,**kwargs):
    return prepare_contacts(p,np.ones((len(p),4)),30,image_evidence=evidence,**kwargs)[0]


def test_image_stance_survives_common_depth_jitter():
    j,b=observations();p=probes()
    p[:,:,2]+=(.07*np.sin(np.arange(len(p))*1.2))[:,None]
    e,_=image_evidence(j,b,30,640,480)
    assert not active(p).all()
    assert active(p,e).all()


def test_real_image_step_releases_even_with_still_3d_estimate():
    j,b=observations();p=probes()
    j[30:60,[13,15,16,17],0]+=np.arange(30)[:,None]*3
    j[60:,[13,15,16,17],0]+=87
    e,_=image_evidence(j,b,30,640,480)
    a=active(p,e)
    assert a[:25].all() and a[68:].all()
    assert not a[35:55,0].any()
    assert a[:,1].all()


def test_stationary_image_cannot_ground_raised_foot():
    j,b=observations();p=probes();p[:,2:,1]=.3
    e,_=image_evidence(j,b,30,640,480)
    a=active(p,e)
    assert a[:,0].all() and not a[:,1].any()


def test_stationary_image_cannot_erase_jump():
    j,b=observations();p=probes()
    p[25:65,:,1]=(.5*np.sin(np.linspace(0,np.pi,40)))[:,None]
    e,_=image_evidence(j,b,30,640,480)
    assert not active(p,e)[35:55].any()


def test_unknown_image_preserves_original_detector_and_manual_edits_win():
    j,b=observations();p=probes();j[:,:,1]=500
    e,_=image_evidence(j,b,30,640,480)
    assert np.isnan(e).all()
    assert np.array_equal(active(p,e),active(p))
    assert not active(p,np.ones((90,2)),contact_ranges=[[],[]]).any()


def test_invalid_evidence_rejected():
    with pytest.raises(ValueError,match='evidence'):
        active(probes(),np.full((90,2),.5))


def test_stabilization_removes_common_drift_without_erasing_steps_or_height():
    from mocap.instant_contacts import stabilize_root
    p=probes();drift=.06*np.sin(np.arange(90)*1.2)
    p[:,:,2]+=drift[:,None]
    e=np.ones((90,2));e[35:60]=0
    delta=stabilize_root(p,e,np.ones((90,2),bool))
    fixed=p+delta[:,None,:]
    assert np.max(np.abs(np.diff(fixed[:35,:,2],axis=0)))<1e-6
    assert np.allclose(np.diff(fixed[36:60],axis=0),np.diff(p[36:60],axis=0))
    assert np.all(delta[:,1]==0)


def test_unknown_or_airborne_observations_do_not_stabilize():
    from mocap.instant_contacts import stabilize_root
    p=probes();p[:,:,0]+=np.arange(90)[:,None]*.01
    assert not stabilize_root(p,np.full((90,2),np.nan),np.ones((90,2),bool)).any()
    assert not stabilize_root(p,np.ones((90,2)),np.zeros((90,2),bool)).any()
