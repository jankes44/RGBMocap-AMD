import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from mocap.body_smoothing import rotations,apply
from mocap.correction_settings import correction_options


def test_jitter_reduction_preserves_timing_and_rotation_wrap():
    t=np.arange(271)/30
    truth=20*np.sin(2*np.pi*.7*t)
    noisy=truth+np.where(np.arange(len(t))%2,1.5,-1.5)
    value=np.c_[np.zeros((len(t),2)),np.deg2rad(noisy)]
    out=np.rad2deg(rotations(value,30)[:,2])
    assert np.abs(np.diff(out,2)).mean()<np.abs(np.diff(noisy,2)).mean()*.3
    assert abs(np.argmax(out[:40])-np.argmax(truth[:40]))<=1
    wrapped=np.zeros((20,3));wrapped[:,2]=np.deg2rad(np.where(np.arange(20)%2,179,-179))
    assert np.min(np.linalg.norm(rotations(wrapped,30),axis=1))>3


def test_chunk_boundary_continuity_and_constant_pose():
    x=np.zeros((300,21,3));x[:,:,0]=.3
    np.testing.assert_allclose(rotations(x,30),x,atol=1e-12)
    x[:,:,1]=np.arange(300)[:,None]*.001
    out=rotations(x,30)
    assert np.max(np.abs(np.diff(out[120:135],2,axis=0)))<1e-6


@pytest.mark.parametrize('strength_ms',[40,60,80])
def test_preserves_fingers_shape_and_source_tensors(strength_ms):
    import torch
    rng=np.random.default_rng(42)
    params={k:torch.tensor(rng.normal(0,.01,(40,n)),dtype=torch.float32) for k,n in
        [('body_pose',63),('global_orient',3),('transl',3),('betas',10),('left_hand_pose',45),('right_hand_pose',45)]}
    snapshots={k:v.clone() for k,v in params.items()}
    result=apply(params,30,strength_ms)
    for key in params:
        assert torch.equal(params[key],snapshots[key])
    for key in ('betas','left_hand_pose','right_hand_pose'):
        assert result[key] is params[key]
    assert not torch.equal(result['body_pose'],params['body_pose'])


def test_default_off_keeps_legacy_options():
    assert 'body_smoothing' not in correction_options()
    assert correction_options({'body_smoothing':True})['body_smoothing']
    assert correction_options({'body_smoothing':False})==correction_options()


@pytest.mark.parametrize('fps',[0,-1,float('nan')])
def test_rejects_invalid_timing(fps):
    with pytest.raises(ValueError):rotations(np.zeros((10,3)),fps)


def test_fps_scaling_matches_physical_smoothing_duration():
    outputs=[]
    for fps in (30,60):
        t=np.arange(fps*3+1)/fps
        value=np.zeros((len(t),3));value[:,0]=.4*np.sin(2*np.pi*t)
        outputs.append(rotations(value,fps)[::fps//30])
    np.testing.assert_allclose(outputs[0][8:-8],outputs[1][8:-8],atol=2e-4)


@pytest.mark.parametrize('strength_ms',[40,60,80])
def test_options_roundtrip_and_strength_while_disabled(strength_ms):
    options=correction_options({'body_smoothing':True,'body_smoothing_ms':strength_ms})
    assert options.get('body_smoothing_ms',40)==strength_ms
    assert correction_options(options)==options
    options['body_smoothing']=False
    assert correction_options(options).get('body_smoothing_ms',40)==strength_ms


def test_strength_changes_body_smoothing():
    t=np.arange(121)/30
    value=np.zeros((len(t),3));value[:,0]=.1*np.sin(2*np.pi*5*t)
    energy=[np.std(rotations(value,30,ms)[10:-10,0]) for ms in (40,60,80)]
    assert energy[0]>energy[1]>energy[2]


@pytest.mark.parametrize('strength_ms',[0,41,60.5,float('nan'),'60'])
def test_rejects_unsupported_strength(strength_ms):
    with pytest.raises(ValueError):correction_options({'body_smoothing_ms':strength_ms})
    with pytest.raises(ValueError):rotations(np.zeros((10,3)),30,strength_ms)


def test_gui_restores_saved_strength_without_emitting_changes():
    from types import SimpleNamespace
    from PySide6.QtWidgets import QApplication,QCheckBox,QComboBox,QDoubleSpinBox,QSpinBox
    from mocap.gui import MainWindow
    app=QApplication.instance() or QApplication([])
    controls=SimpleNamespace(update_correction_description=lambda:None)
    for key in ('video_position','drift_correction','foot_lock','hand_lock','body_contact','body_smoothing','hand_smoothing','auto_floor'):
        setattr(controls,key,QCheckBox())
    for key in ('floor_height','pelvis_offset'):setattr(controls,key,QDoubleSpinBox())
    for key,values in [('position_camera',['auto','stationary','moving']),('correction_mode',['flat','multi_level']),('correction_preset',['weak','normal','strong']),('body_smoothing_strength',[40,60,80]),('hand_smoothing_strength',[40,60,80])]:
        combo=QComboBox()
        for value in values:combo.addItem(str(value),value)
        setattr(controls,key,combo)
    controls.drift_strength=QSpinBox();controls.drift_strength.setRange(0,100)
    changes=[];controls.body_smoothing_strength.currentIndexChanged.connect(changes.append)
    controls.drift_strength.valueChanged.connect(changes.append)
    MainWindow.restore_correction_options(controls,{'drift_correction':True,'drift_strength':50})
    assert controls.drift_correction.isChecked() and controls.drift_strength.value()==50
    for ms in (60,80,40):
        MainWindow.restore_correction_options(controls,{'body_smoothing':True,'body_smoothing_ms':ms})
        assert controls.body_smoothing_strength.currentData()==ms
        assert controls.body_smoothing.isChecked()
    assert changes==[]
    MainWindow.restore_correction_options(controls,{'body_smoothing':True})
    assert controls.body_smoothing_strength.currentData()==40


    for ms in (40,60,80):
        MainWindow.restore_correction_options(controls,{'hand_smoothing':True,'hand_smoothing_ms':ms})
        assert controls.hand_smoothing.isChecked()
        assert controls.hand_smoothing_strength.currentData()==ms
    MainWindow.restore_correction_options(controls,{})
    assert not controls.hand_smoothing.isChecked()
