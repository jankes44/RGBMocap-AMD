import io
import json
import hashlib
from zipfile import ZipFile
import pytest
from mocap import amd_face_runtime, amd_runtime, face_runtime


def test_face_command_uses_isolated_amd_python(monkeypatch,tmp_path):
    monkeypatch.setenv('RGB_MOCAP_BACKEND','rocm')
    monkeypatch.setattr(face_runtime,'ROOT',tmp_path)
    exe=tmp_path/'.venv-amd/Scripts/python.exe';exe.parent.mkdir(parents=True);exe.touch()
    command=amd_runtime.command(tmp_path,'face_track',['--project','clip with spaces'])
    assert command[0]==str(exe)
    assert '-I' in command and command[-2:]==['--project','clip with spaces']
    assert command[-3].endswith('face_worker_boot.py')


def test_cuda_face_command_keeps_existing_runtime(monkeypatch,tmp_path):
    monkeypatch.delenv('RGB_MOCAP_BACKEND',raising=False)
    monkeypatch.setattr(face_runtime,'ROOT',tmp_path)
    exe=tmp_path/'runtime_exmr/python.exe';exe.parent.mkdir();exe.touch()
    assert face_runtime.command([])[0]==str(exe)


@pytest.mark.parametrize('matches',[True,False])
def test_installer_verifies_executable_before_publishing(monkeypatch,tmp_path,matches):
    monkeypatch.setattr(amd_face_runtime,'ROOT',tmp_path)
    (tmp_path/'installer').mkdir()
    content=b'verified test installer';expected=hashlib.sha256(content if matches else b'other').hexdigest()
    (tmp_path/'installer/runtime-lock.json').write_text(json.dumps(dict(uv_version='test',uv_sha256=expected)))
    archive=io.BytesIO()
    with ZipFile(archive,'w') as z:z.writestr('folder/uv.exe',content)
    monkeypatch.setattr(amd_face_runtime,'urlopen',lambda *a,**k:io.BytesIO(archive.getvalue()))
    target=tmp_path/'.setup/amd/bootstrap-git/uv.exe'
    if matches:
        assert amd_face_runtime.installer().read_bytes()==content
        monkeypatch.setattr(amd_face_runtime,'urlopen',lambda *a,**k:pytest.fail('Should reuse verified installer'))
        assert amd_face_runtime.installer()==target
    else:
        with pytest.raises(ValueError,match='SHA-256'):amd_face_runtime.installer()
        assert not target.exists()
