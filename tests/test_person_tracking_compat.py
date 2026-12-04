import numpy as np
from mocap.person_tracking import AppearanceEncoder


def test_callable_tracker_encoder_converts_center_boxes_without_mutation():
    encoder = AppearanceEncoder.__new__(AppearanceEncoder)
    captured = []
    encoder.inference = lambda frame, boxes: captured.append(boxes) or 'features'
    boxes = np.array([[100., 80., 40., 100., 7.], [20., 30., 10., 20., 8.]])
    original = boxes.copy()
    assert encoder(None, boxes) == 'features'
    np.testing.assert_array_equal(captured[0], [[80, 30, 120, 130], [15, 20, 25, 40]])
    np.testing.assert_array_equal(boxes, original)

def test_amd_shared_scene_uses_isolated_runtime(monkeypatch, tmp_path):
    from mocap import cli_workflows as workflow, scene_export, scene_camera
    from mocap.paths import ROOT
    monkeypatch.setenv('RGB_MOCAP_BACKEND', 'rocm')
    monkeypatch.setattr(workflow, 'load_people', lambda root: {})
    monkeypatch.setattr(scene_camera, 'take_projects', lambda root, group: [(3, root/'take')])
    def absent(*args): raise FileNotFoundError()
    monkeypatch.setattr(scene_export, 'context', absent)
    calls=[]
    monkeypatch.setattr(workflow, 'run_process', lambda *args: calls.append(args))
    workflow.prepare_people_scene(tmp_path, {'RGB_MOCAP_RESOURCE_SAFETY':'1'}, None)
    command=calls[0][0]
    assert command[0]==str(ROOT/'.venv-amd/Scripts/python.exe')
    assert command[3:5]==['-m','mocap.scene_camera']
