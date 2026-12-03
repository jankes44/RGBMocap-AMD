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
    assert not window.model_choice.model().item(1).isEnabled()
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
    for stage in ('diagnose','save_project','save_fbx'):
        command=worker_command(stage)
        assert '.venv-amd' in command[0]
        assert command[-1]==stage
