"""Synthetic facial rig regressions: no registered geometry in fixtures."""
from types import SimpleNamespace
import numpy as np
import pytest
from mocap import face_rig
from mocap.face_data import POINT_INDEX
from mocap.workflow_jobs import export_row


def test_fitted_controls_and_invalid_samples(monkeypatch):
    n=len(POINT_INDEX)
    neutral=np.zeros((n,3),np.float32)
    neutral[POINT_INDEX[263],0]=.06
    shapes=np.zeros((103,n,3),np.float32)
    shapes[0,0,1]=.02
    shapes[3,1,0]=.01
    monkeypatch.setattr(face_rig,'build',lambda path:(neutral,shapes))
    values=np.zeros((1,3,3),np.float32);values[0,:,0]=[.2,.7,.5]
    offsets=np.einsum('fk,kpc->fpc',values[0],shapes[:3,:,:2]/.06)[None]
    offsets[0,:,1,0]+=.01/.06
    archive=SimpleNamespace(indices=np.repeat(np.arange(n)[:,None],3,axis=1),
        weights=np.tile([1.,0.,0.],(n,1)),ids=[1],channels=face_rig.NAMES[:3],
        values=values,offsets=offsets,valid=np.array([[True,True,False]]))
    rig=face_rig.FacialRig(archive,'unused')
    np.testing.assert_array_equal(rig.coefficients[0,:2,:3],values[0,:2])
    assert np.all(rig.coefficients[0,:2,3]>.99)
    assert not rig.coefficients[0,2].any()
    first=rig.delta(0,0).copy();rig.delta(0,1)
    np.testing.assert_array_equal(first,rig.delta(0,0))
    np.testing.assert_array_equal(first[2:],0)


def test_preview_holds_resolved_sample_and_clears_outside_take(tmp_path):
    rig=SimpleNamespace(delta=lambda slot,sample:np.ones((2,3))*sample)
    archive=SimpleNamespace(root=tmp_path,facial_rig=rig,resolve=lambda *args:(0,3,8))
    project=tmp_path/'take'
    view=SimpleNamespace(face_archive=archive,animate_face=True,face_manifests={project:{}})
    calls=[];renderer=SimpleNamespace(set_face=lambda *args:calls.append(args))
    face_rig.apply(view,renderer,project,8)
    np.testing.assert_array_equal(calls[-1][0],np.full((2,3),3))
    assert calls[-1][1]==(id(rig),0,3)
    view.animate_face=False;face_rig.apply(view,renderer,project,8)
    assert calls[-1]==(None,None)
    view.animate_face=True;face_rig.apply(view,renderer,tmp_path.parent/'other',8)
    assert calls[-1]==(None,None)
    archive.resolve=lambda *args:(0,-1,8)
    face_rig.apply(view,renderer,project,8)
    assert calls[-1]==(None,None)


def test_non_smplx_archive_is_not_modified():
    archive=SimpleNamespace(binding_type='soma')
    face_rig.prepare(archive)
    assert not hasattr(archive,'facial_rig')


@pytest.mark.parametrize('options',[
    {'format':'bvh'},{'format':'blend'}, {'fbx_profile':'ue5_mannequin'},
    {'fbx_compatibility':True},{'prepend_tpose':True}])
def test_unsupported_export_options_fail_explicitly(tmp_path,options):
    with pytest.raises(ValueError,match='Facial Rig Mesh'):
        export_row(tmp_path,'original',tmp_path/'s',tmp_path/'t','actor',dict(face_rig=True,**options))


def test_generic_facial_export_and_regular_bvh(tmp_path):
    args=(tmp_path,'original',tmp_path/'s',tmp_path/'t','actor')
    assert export_row(*args,{'face_rig':True,'format':'fbx'})['face_rig']
    assert not export_row(*args,{'format':'bvh'})['face_rig']


def test_gui_rig_requires_export_face(monkeypatch):
    from PySide6.QtWidgets import QApplication
    from mocap.face_export_ui import FaceExportControls
    app=QApplication.instance() or QApplication([])
    monkeypatch.setenv('RGB_MOCAP_BACKEND','rocm')
    control=FaceExportControls()
    try:
        control.rig.setChecked(True)
        assert not control.options()['face_rig']
        control.checkbox.setChecked(True)
        assert control.options()['face_rig']
        assert not control.rig.isHidden()
        control.checkbox.setChecked(False)
        assert control.rig.isHidden()
        assert not control.options()['face_rig']
    finally:control.close()


def test_configured_blender_and_explicit_override(tmp_path,monkeypatch):
    import json
    from mocap import paths
    from mocap.retarget import runtime
    monkeypatch.setattr(paths,'HOME',tmp_path)
    (tmp_path/'config').mkdir()
    configured=tmp_path/'configured.exe';configured.touch()
    explicit=tmp_path/'explicit.exe';explicit.touch()
    (tmp_path/'config/local.json').write_text(json.dumps({'blender_executable':str(configured)}))
    monkeypatch.delenv('RGBMOCAP_BLENDER',raising=False)
    assert runtime.blender()==configured.resolve()
    monkeypatch.setenv('RGBMOCAP_BLENDER',str(explicit))
    assert runtime.blender()==explicit.resolve()


def test_export_source_surface_includes_native_shape_pose_and_translation():
    from mocap.face_rig_export import source_surface
    from scipy.spatial.transform import Rotation
    count=2;n=count*3
    packed=np.zeros(n*507+count*55,np.float32)
    base=np.array([[.2,.3,.4],[-.1,.5,.7]],np.float32)
    packed[:n]=base.ravel()
    packed[n:n*2]=np.tile([.1,0,0],count)
    packed[n*21:n*22]=np.tile([0,.2,0],count)
    skin=packed[n*507:].reshape(count,55);skin[0,0]=1;skin[1,1]=1
    frame=np.zeros(1389,np.float32)
    matrices=frame[:880].reshape(55,4,4);matrices[:]=np.eye(4)
    r=Rotation.from_euler('z',60,degrees=True).as_matrix()
    matrices[1,:3,:3]=r;matrices[1,:3,3]=[.2,.1,0]
    frame[1366]=2;frame[880]=.5;frame[1386:]=[1,2,3]
    shapes=np.ones((1,count,3),np.float32)*.01
    vertices,deltas,weights=source_surface(packed,frame,shapes)
    posed=base+np.array([.2,.1,0])
    expected=np.stack([posed[0],r@posed[1]+[.2,.1,0]])+[1,2,3]
    np.testing.assert_allclose(vertices,expected,atol=2e-7)
    np.testing.assert_allclose(deltas[0,1],r@shapes[0,1],atol=2e-9)
    np.testing.assert_array_equal(weights,skin)
