"""Installer boundaries: incompatible GPUs, archive escape and altered source."""
import json
from pathlib import Path
import zipfile
import pytest
from tools import setup_amd

@pytest.mark.parametrize('name,arch', [
    ('AMD Radeon RX 7600', 'gfx1102'), ('AMD Radeon RX 7600 XT', 'gfx1102'),
    ('AMD Radeon RX 7900 XTX', 'gfx1100'), ('AMD Radeon RX 7800 XT', 'gfx1101'),
    ('AMD Radeon RX 9070 XT', 'gfx1201'), ('AMD Radeon RX 9060 XT', 'gfx1200'),
])
def test_desktop_profiles(name, arch):
    assert setup_amd.detect_gpu(['Intel UHD Graphics', name]) == arch

@pytest.mark.parametrize('names', [
    ['NVIDIA GeForce RTX 4090'], ['AMD Radeon RX 7600M'],
    ['AMD Radeon RX 6800 XT'], ['AMD Radeon Graphics'],
    ['AMD Radeon RX 7600', 'AMD Radeon RX 9070 XT'],
])
def test_unknown_mobile_and_ambiguous_gpus_rejected(names):
    with pytest.raises(RuntimeError, match='unambiguous'):
        setup_amd.detect_gpu(names)

def test_archive_cannot_escape_destination(tmp_path):
    archive = tmp_path/'bad.zip'
    with zipfile.ZipFile(archive, 'w') as z:
        z.writestr('../escaped.txt', 'bad')
    with pytest.raises(ValueError, match='Unsafe'):
        setup_amd.unpack(archive, tmp_path/'extract')
    assert not (tmp_path/'escaped.txt').exists()

def test_bundled_wheel_requires_matching_source_hash(tmp_path, monkeypatch):
    source = tmp_path/'installer/runtime_sources/sample'
    source.mkdir(parents=True)
    (source/'example.py').write_text('modified source')
    monkeypatch.setattr(setup_amd, 'ROOT', tmp_path)
    with pytest.raises(RuntimeError, match='source changed'):
        setup_amd.source_wheel(dict(source='installer/runtime_sources/sample',
            name='sample', filename='sample-1-py3-none-any.whl', bytes=1,
            sha256='0'*64), tmp_path)

def test_every_profile_has_consistent_pinned_device_packages():
    root = Path(__file__).resolve().parents[1]
    lock = json.loads((root/'installer/amd-runtime-lock.json').read_text())
    for arch, packages in lock['architectures'].items():
        names = {p['name'] for p in packages}
        assert {'amd-torch-device-'+arch, 'amd-torchvision-device-'+arch,
                'rocm-sdk-device-'+arch} <= names
        for p in lock['packages']+packages:
            assert len(p['sha256']) == 64 and p['bytes'] > 0
            assert p.get('url', 'https://bundled').startswith('https://')


def test_gvhmr_support_assets_exclude_checkpoints_and_datasets():
    specs = setup_amd.gvhmr_asset_specs()
    names = {Path(p['path']).name for p in specs}
    assert {'smpl_mean_params.npz', 'smplx2smpl_sparse.pt', 'smpl_coco17_J_regressor.pt', 'smplx_verts437.pt'} <= names
    assert all('/dataset/' not in p['path'] and '/models/' not in p['path'] for p in specs)


def test_support_assets_preserve_unexpected_existing_files(tmp_path, monkeypatch):
    target = tmp_path/'support.npz'
    target.write_bytes(b'user data')
    monkeypatch.setattr(setup_amd, 'ROOT', tmp_path)
    monkeypatch.setattr(setup_amd, 'gvhmr_asset_specs', lambda: [dict(path='support.npz', bytes=1, sha256='0'*64)])
    with pytest.raises(RuntimeError, match='Unexpected existing'):
        setup_amd.gvhmr_assets(tmp_path/'cache')
    assert target.read_bytes() == b'user data'
