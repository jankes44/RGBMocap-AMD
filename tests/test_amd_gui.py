import os
from types import SimpleNamespace
import pytest
from PySide6.QtWidgets import QApplication,QComboBox,QCheckBox,QPushButton,QWidget
from mocap.amd_gui import apply
from mocap.paths import worker_command

@pytest.fixture
def window():
    app=QApplication.instance() or QApplication([])
    w=QWidget()
    w.model_choice=QComboBox(w)
    for key in ('exmr','flowhmr','gvhmr'):w.model_choice.addItem(key,key)
    w.compute_mode=QComboBox(w)
    for key in ('auto','low_memory'):w.compute_mode.addItem(key,key)
    w.exmr_camera=QComboBox(w)
    w.exmr_camera.addItem('Static',True);w.exmr_camera.addItem('Moving',False)
    w.motion_correction=QCheckBox(w);w.motion_correction.setChecked(True)
    w.htd_refine=QCheckBox(w);w.footmr_refine=QCheckBox(w);w.handflow_refine=QCheckBox(w)
    w.correction_button=QPushButton(w);w.correction_controls=QWidget(w)
    yield w
    w.close()

def test_amd_defaults_and_unsupported_correction(monkeypatch,window):
    monkeypatch.setenv('RGB_MOCAP_BACKEND','rocm')
    monkeypatch.setattr('mocap.amd_runtime.correction_binary', lambda root: None)
    apply(window,defaults=True)
    assert window.compute_mode.currentData()=='low_memory'
    assert not window.compute_mode.isEnabled()
    assert not window.motion_correction.isChecked()
    assert not window.motion_correction.isEnabled()
    assert not window.htd_refine.isEnabled()
    assert window.footmr_refine.isEnabled()
    assert window.handflow_refine.isEnabled()
    # Loading a saved moving-camera project must not silently change its setting.
    window.exmr_camera.setCurrentIndex(1)
    apply(window)
    assert window.exmr_camera.currentData() is False

def test_amd_native_correction_available(monkeypatch,window):
    monkeypatch.setenv('RGB_MOCAP_BACKEND','rocm')
    monkeypatch.setattr('mocap.amd_runtime.correction_binary', lambda root: 'compatible.pyd')
    apply(window,defaults=True)
    assert window.motion_correction.isEnabled()
    assert window.motion_correction.isChecked()
    assert window.correction_button.isEnabled()
    assert window.correction_controls.isEnabled()

def test_cuda_gui_settings_unchanged(monkeypatch,window):
    monkeypatch.delenv('RGB_MOCAP_BACKEND',raising=False)
    apply(window,defaults=True)
    assert window.compute_mode.currentData()=='auto'
    assert window.motion_correction.isChecked()
    assert window.model_choice.model().item(1).isEnabled()

def test_amd_rejects_optional_cuda_route(monkeypatch):
    monkeypatch.setenv('RGB_MOCAP_BACKEND','rocm')
    with pytest.raises(RuntimeError,match='does not support'):
        worker_command('sam31_people')

def test_gui_utility_workers_use_amd(monkeypatch):
    monkeypatch.setenv('RGB_MOCAP_BACKEND','rocm')
    for stage in ('diagnose','save_project','save_fbx','features','gvhmr','gvhmr_batch','handflow','footmr'):
        command=worker_command(stage)
        assert '.venv-amd' in command[0]
        assert command[-1]==stage


def test_amd_model_filter_and_defaults(monkeypatch):
    from mocap.amd_runtime import model_available, default_refinements
    from mocap.motion_tools import MOTION_TOOLS
    monkeypatch.setenv('RGB_MOCAP_BACKEND', 'rocm')
    assert {key for key in MOTION_TOOLS if model_available(key)} == {'exmr', 'gvhmr', 'gvhmr_fp32', 'instanthmr'}
    assert default_refinements() == (False, False, True, False)
    monkeypatch.delenv('RGB_MOCAP_BACKEND')
    assert all(model_available(key) for key in MOTION_TOOLS if key not in ('gvhmr_fp32','instanthmr'))
    assert not model_available('instanthmr')
    assert default_refinements() == (True, True, True, True)


def test_real_amd_window_switches_without_optional_refinements(monkeypatch, tmp_path, window):
    import json
    from mocap import paths, project_workspace
    from mocap.gui import MainWindow
    monkeypatch.setenv('RGB_MOCAP_BACKEND', 'rocm')
    monkeypatch.setattr(paths, 'HOME', tmp_path)
    (tmp_path/'config').mkdir()
    (tmp_path/'config/local.json').write_text(json.dumps({
        'motion_model': 'flowhmr',
        'default_settings': {'gvhmr_options': dict(htd=True, footmr=True, handflow=False)}}))
    w = MainWindow()
    try:
        assert {w.model_choice.itemData(i) for i in range(w.model_choice.count())} == {'exmr', 'gvhmr', 'gvhmr_fp32', 'instanthmr'}
        assert w.model_choice.currentData() == 'exmr'
        root = project_workspace.create(tmp_path/'comparison', None,
            dict(path=str(tmp_path/'missing.mp4'), duration=1, fps=30, frames=30), 'exmr')
        assert w.open_workspace(root)
        w.model_choice.setCurrentIndex(w.model_choice.findData('gvhmr'))
        assert w.model_choice.currentData() == 'gvhmr'
        assert w.selected_result() == 'corrected_initial'
        assert not w.htd_refine.isChecked() and not w.htd_refine.isEnabled(); assert not w.footmr_refine.isChecked() and w.footmr_refine.isEnabled()
        assert w.handflow_refine.isEnabled() and not w.handflow_refine.isChecked()
        w.model_choice.setCurrentIndex(w.model_choice.findData('exmr'))
        assert w.selected_result() == 'corrected_initial'
        for key in ('gvhmr_fp32','instanthmr','gvhmr','exmr'):
            w.model_choice.setCurrentIndex(w.model_choice.findData(key))
            assert w.model_choice.currentData()==key
            assert w.selected_result()=='corrected_initial'
            assert w.run_button.isEnabled()
        assert w.model_choice.itemText(w.model_choice.findData('gvhmr'))=='GVHMR FP16'
        assert 'not available on AMD' in w.htd_refine.text()
        w._reset_starting_settings = True
        w.apply_default_settings()
        assert w._tool_refinement['gvhmr'] == (False,False,True,False)
    finally:
        w.close()
        w.deleteLater()
        QApplication.instance().processEvents()


def test_amd_cli_body_defaults_and_explicit_refinement_rejection(monkeypatch):
    from mocap.cli import parser
    from mocap.cli_workflows import stage_settings
    monkeypatch.setenv('RGB_MOCAP_BACKEND', 'rocm')
    monkeypatch.setattr('mocap.cli_workflows.saved', lambda name: None)
    args = parser().parse_args(['reconstruct', 'clip.mp4', '--model', 'gvhmr'])
    stages, result, _ = stage_settings(args, {}, True)
    assert result == 'corrected_initial'
    assert 'gvhmr' in stages and not {'refine', 'footmr', 'handflow'} & set(stages)
    args.htd = True
    with pytest.raises(ValueError, match='HTD is not adapted'):
        stage_settings(args, {}, True)


@pytest.mark.parametrize('model', ['gvhmr', 'gvhmr_fp32'])
def test_amd_cli_handflow_schedules_fingers_and_correction(monkeypatch, model):
    from mocap.cli import parser
    from mocap.cli_workflows import stage_settings
    monkeypatch.setenv('RGB_MOCAP_BACKEND', 'rocm')
    monkeypatch.setattr('mocap.cli_workflows.saved', lambda name: None)
    args = parser().parse_args(['reconstruct', 'clip.mp4', '--model', model, '--handflow'])
    stages, result, _ = stage_settings(args, {}, True)
    assert result == 'corrected_handflow_initial'
    assert stages.index('gvhmr') < stages.index('handflow') < stages.index('correct')
    assert not {'refine', 'footmr'} & set(stages)


def test_amd_gui_handflow_saved_for_both_precisions(monkeypatch, tmp_path, window):
    import json
    from mocap import paths, project_workspace
    from mocap.gui import MainWindow
    monkeypatch.setenv('RGB_MOCAP_BACKEND', 'rocm')
    monkeypatch.setattr(paths, 'HOME', tmp_path)
    (tmp_path/'config').mkdir()
    (tmp_path/'config/local.json').write_text(json.dumps({
        'default_settings': {'gvhmr_options': dict(htd=False, footmr=False, handflow=True)}}))
    w=MainWindow()
    try:
        root=project_workspace.create(tmp_path/'hands',None,
            dict(path=str(tmp_path/'missing.mp4'),duration=1,fps=30,frames=30),'gvhmr')
        assert w.open_workspace(root)
        for model in ('gvhmr','gvhmr_fp32'):
            w.model_choice.setCurrentIndex(w.model_choice.findData(model))
            assert w.handflow_refine.isEnabled()
            assert w.handflow_refine.isChecked()
            assert w.selected_result()=='corrected_handflow_initial'
            # Exercise the actual Reconstruct button's scheduling, without inference.
            queued=[]
            w.save_correction_options=lambda:None
            w.input_jobs=lambda stages,**kwargs:queued.append((stages,kwargs))
            w.run_full()
            assert 'handflow' in queued[0][0]
            assert queued[0][1]['result']=='corrected_handflow_initial'
        w.model_choice.setCurrentIndex(w.model_choice.findData('exmr'))
        assert w.selected_result()=='corrected_initial'
        w.model_choice.setCurrentIndex(w.model_choice.findData('gvhmr'))
        assert w.handflow_refine.isChecked()
    finally:
        w.close();w.deleteLater();QApplication.instance().processEvents()

@pytest.mark.parametrize('model', ['gvhmr','gvhmr_fp32'])
def test_amd_footmr_precedes_hands_and_contacts(monkeypatch,model):
    from mocap.cli import parser
    from mocap.cli_workflows import stage_settings
    monkeypatch.setenv('RGB_MOCAP_BACKEND','rocm')
    monkeypatch.setattr('mocap.cli_workflows.saved',lambda name:None)
    args=parser().parse_args(['reconstruct','clip.mp4','--model',model,'--footmr','--handflow'])
    stages,result,_=stage_settings(args,{},True)
    assert result=='corrected_handflow_footmr_initial'
    assert stages.index('gvhmr')<stages.index('footmr')<stages.index('handflow')<stages.index('correct')


def test_amd_footmr_bounds_image_memory_without_altering_temporal_context(monkeypatch):
    from mocap.footmr import resource_plan
    monkeypatch.setattr('mocap.compute_policy.image_plan',lambda *args:{'image_batch':16,'core_frames':1024,'halo_frames':720})
    monkeypatch.setenv('RGB_MOCAP_BACKEND','rocm')
    monkeypatch.setattr('mocap.amd_footmr.image_settings',lambda *args:('fp16',4))
    assert resource_plan(8*2**30,8*2**30)==dict(image_batch=4,image_precision='fp16',core_frames=1024,halo_frames=720)
    monkeypatch.delenv('RGB_MOCAP_BACKEND')
    assert resource_plan(8*2**30,8*2**30)['image_batch']==16

def test_refinement_reconstruction_preserves_extended_correction_options():
    from mocap.workflow_jobs import correction_arguments
    from mocap.correction_settings import correction_options
    from mocap.worker import correction_from_args
    options=correction_options(dict(video_position=True,position_camera='stationary',body_smoothing=True,body_smoothing_ms=60,hand_smoothing=True,hand_smoothing_ms=80,drift_correction=True,drift_strength=25))
    argv=correction_arguments(options)
    encoded=argv[argv.index('--correction-options')+1]
    assert correction_from_args(SimpleNamespace(correction_options=encoded))==options
