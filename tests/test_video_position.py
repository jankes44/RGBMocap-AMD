import json
import numpy as np
import pytest
from mocap.video_position import fit_translation,apply
from mocap.correction_settings import correction_options

K=np.array([[800.,0,320],[0,800,240],[0,0,1]])
BODY=np.array([[-.2,-.4,0],[.2,-.4,0],[-.3,-.15,.02],[.3,-.15,.02],
    [-.3,.1,0],[.3,.1,0],[-.13,.1,0],[.13,.1,0],[-.15,.5,.04],[.15,.5,.04],[-.16,.9,0],[.16,.9,0]])

def observe(q):
    p=(BODY+q)@K.T
    return np.c_[p[:,:2]/p[:,2:],np.ones(12)]

def test_real_translation_is_not_pinned_or_detrended():
    expected=np.c_[np.linspace(0,4,91),np.zeros(91),np.linspace(5,7,91)]
    result=np.array([fit_translation(BODY,observe(q),K)[0] for q in expected])
    np.testing.assert_allclose(result,expected,atol=1e-8)
    assert np.linalg.norm(result[-1]-result[0])>4

def test_stationary_position_with_detector_noise():
    rng=np.random.default_rng(42);q=np.array([.2,.3,5.])
    obs=observe(q);obs[:,:2]+=rng.normal(0,.15,(12,2))
    got,error=fit_translation(BODY,obs,K)
    np.testing.assert_allclose(got,q,atol=.01)
    assert error<1

def test_unobserved_legs_do_not_invent_depth():
    obs=observe([0,0,5]);obs[8:,2]=0
    assert fit_translation(BODY,obs,K)[0] is None

def test_low_confidence_outliers_do_not_change_travel():
    q=np.array([2.,0,5]);obs=observe(q);obs[4,:2]+=100;obs[4,2]=.1
    np.testing.assert_allclose(fit_translation(BODY,obs,K)[0],q,atol=1e-8)

def test_moving_mode_is_exact_noop_without_loading_models(tmp_path):
    params={'transl':object(),'left_hand_pose':object()}
    result,report,sources=apply(tmp_path,params,None,30,'moving')
    assert result is params and not report['applied'] and sources=={}

def test_auto_requires_positive_stationary_evidence(tmp_path):
    (tmp_path/'project.json').write_text(json.dumps({'pipeline':{'model':'gvhmr'}}))
    params={'transl':object()}
    result,report,_=apply(tmp_path,params,None,30,'auto')
    assert result is params and not report['applied']

@pytest.mark.parametrize('mode',['auto','stationary','moving'])
def test_camera_setting_roundtrip(mode):
    options=correction_options({'video_position':True,'position_camera':mode})
    assert options['video_position'] and options.get('position_camera','auto')==mode
    assert correction_options(options)==options

def test_legacy_defaults_unchanged():
    assert 'video_position' not in correction_options()
    with pytest.raises(ValueError):correction_options({'position_camera':'unknown'})
