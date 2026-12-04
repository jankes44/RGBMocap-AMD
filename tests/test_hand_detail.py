import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from mocap.hand_detail import refine


def poses(angles):
    rotations = Rotation.from_euler('z', angles, degrees=True).as_matrix()
    return np.broadcast_to(rotations[:, None, None], (len(angles), 2, 15, 3, 3)).copy()


def angles(value):
    return Rotation.from_matrix(value[:, 1, 0]).as_euler('xyz', degrees=True)[:, 2]


def test_suppresses_alternating_jitter_without_erasing_open_close():
    truth = 40 + 35*np.sin(np.linspace(-np.pi/2, 3*np.pi/2, 121))
    observed = poses(truth + np.where(np.arange(121)%2, 8, -8))
    result = refine(poses(np.full(121, 90)), observed, np.ones((121, 2), bool), np.ones((121, 2)), 30)
    assert np.mean(np.abs(angles(result)-truth)) < 1
    assert np.argmax(angles(result)) == np.argmax(truth)
    assert angles(result)[60] > 73 and angles(result)[0] < 7
    np.testing.assert_allclose(result.swapaxes(-1,-2) @ result, np.broadcast_to(np.eye(3),result.shape), atol=1e-6)


def test_no_filtering_across_missing_frames_or_invisible_hands():
    observed=poses(np.r_[np.zeros(10),np.full(11, 90)])
    valid=np.ones((21,2),bool);valid[:,0]=False;valid[10]=False
    observed[~valid]=np.nan
    fallback=poses(np.full(21,45))
    result=refine(fallback,observed,valid,np.ones((21,2)),30)
    np.testing.assert_array_equal(result[~valid],fallback[~valid])
    np.testing.assert_allclose(angles(result)[[9,11]],[0,90],atol=1e-7)


def test_low_confidence_retains_temporal_prediction():
    fallback=poses(np.full(8,30));observed=poses(np.zeros(8))
    result=refine(fallback,observed,np.ones((8,2),bool),np.full((8,2),.4),30)
    np.testing.assert_allclose(result,fallback,atol=1e-7)


def test_left_right_mirror_equivariance():
    rng=np.random.default_rng(42);observed=poses(rng.normal(30,8,35));base=poses(np.full(35,50))
    mirror=np.diag([-1.,1.,1.]);mask=np.ones((35,2),bool);conf=np.full((35,2),.9)
    result=refine(base,observed,mask,conf,30)
    reflected=refine(mirror@base@mirror,mirror@observed@mirror,mask,conf,30)
    np.testing.assert_allclose(reflected,mirror@result@mirror,atol=1e-7)


def test_smoothing_duration_is_consistent_across_frame_rates():
    outputs=[]
    for fps in (30,60):
        time=np.arange(fps*2+1)/fps
        observed=poses(40+30*np.sin(2*np.pi*time))
        output=refine(observed,observed,np.ones((len(time),2),bool),np.ones((len(time),2)),fps)
        outputs.append(angles(output)[::fps//30])
    np.testing.assert_allclose(outputs[0][6:-6],outputs[1][6:-6],atol=.1)


@pytest.mark.parametrize('fps',[0,-1,float('nan')])
def test_rejects_bad_frame_rate(fps):
    with pytest.raises(ValueError,match='timing'):
        refine(poses([0]),poses([0]),np.ones((1,2),bool),np.ones((1,2)),fps)
