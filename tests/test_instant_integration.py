import json
from pathlib import Path
import pytest


def test_ready_event_matches_worker():
    from mocap.offline_jobs import READY_EVENT
    from mocap.gui import STAGES
    assert READY_EVENT['instanthmr']=='instant_ready'
    assert all(stage in STAGES for stage in ('instant_reconstruct','instant_correct'))


def test_instant_export_dialog_only_offers_native_fbx(monkeypatch):
    from PySide6.QtWidgets import QApplication,QWidget,QComboBox
    from mocap.source_export_dialog import SourceExportDialog
    app=QApplication.instance() or QApplication([])
    parent=QWidget();parent.model_choice=QComboBox(parent)
    parent.model_choice.addItem('InstantHMR','instanthmr')
    dialog=SourceExportDialog(parent)
    try:
        assert dialog.format.count()==1
        assert dialog.fbx_profile.count()==1
        assert dialog.format.currentData()=='fbx'
        assert not dialog.symmetric_rest.isChecked()
    finally:dialog.close();parent.close()


@pytest.mark.parametrize('model,expected',[('gvhmr','fp16'),('gvhmr_fp32','fp32')])
def test_separate_saved_precision_workspaces(tmp_path,monkeypatch,model,expected):
    from mocap import amd_gvhmr,amd_attention,project_workspace
    monkeypatch.setattr(amd_attention,'supported',lambda _:True)
    root=project_workspace.create(tmp_path/'clip',None,{'path':'clip.mp4'},model)
    project=root/model;project.mkdir()
    (project/'project.json').write_text(json.dumps({'pipeline':{'model':model}}))
    project_workspace.set_active(root,model,project)
    reopened=project_workspace.model_project(root,model)
    assert reopened==project
    assert amd_gvhmr.precision(object(),reopened)==expected
