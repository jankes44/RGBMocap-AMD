from types import SimpleNamespace
import pytest
from mocap import amd_attention

def fake_torch(arch='gfx1102', version=amd_attention.TESTED_TORCH, hip='7.17'):
    calls = []
    return SimpleNamespace(__version__=version, version=SimpleNamespace(hip=hip),
        cuda=SimpleNamespace(is_available=lambda: True,
            get_device_properties=lambda _: SimpleNamespace(gcnArchName=arch)),
        backends=SimpleNamespace(cuda=SimpleNamespace(
            enable_flash_sdp=lambda value: calls.append(('flash', value)),
            enable_mem_efficient_sdp=lambda value: calls.append(('efficient', value)))),
        calls=calls)

def test_fast_kernel_permission_does_not_enable_other_stages(monkeypatch):
    monkeypatch.setenv('RGB_MOCAP_BACKEND', 'rocm')
    monkeypatch.delenv('TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL', raising=False)
    module = fake_torch()
    assert amd_attention.batch_size(8, module) == 4
    amd_attention.configure_worker(module)
    assert module.calls == [('flash', False), ('efficient', False)]
    assert amd_attention.batch_size(8, module) == 8
    assert amd_attention.batch_size(2, module) == 2

@pytest.mark.parametrize('arch,version,hip', [
    ('gfx1100', amd_attention.TESTED_TORCH, '7.17'),
    ('gfx1102', 'future-version', '7.17'),
    ('gfx1102', amd_attention.TESTED_TORCH, None),
])
def test_unverified_runtimes_unchanged(monkeypatch, arch, version, hip):
    monkeypatch.setenv('RGB_MOCAP_BACKEND', 'rocm')
    module = fake_torch(arch, version, hip)
    amd_attention.configure_worker(module)
    assert not module.calls
    assert amd_attention.batch_size(8, module) == 8

def test_no_opt_in_leaves_normal_runtime_unchanged(monkeypatch):
    monkeypatch.delenv('RGB_MOCAP_BACKEND', raising=False)
    module = fake_torch()
    amd_attention.configure_worker(module)
    assert not module.calls

def test_attention_flags_restore_on_failure(monkeypatch):
    import torch
    monkeypatch.setattr(torch, '_rgbmocap_fast_attention', True, raising=False)
    before = (torch.backends.cuda.flash_sdp_enabled(), torch.backends.cuda.mem_efficient_sdp_enabled())
    with pytest.raises(RuntimeError, match='test'):
        with amd_attention.attention():
            assert torch.backends.cuda.flash_sdp_enabled()
            assert torch.backends.cuda.mem_efficient_sdp_enabled()
            raise RuntimeError('test')
    assert before == (torch.backends.cuda.flash_sdp_enabled(), torch.backends.cuda.mem_efficient_sdp_enabled())
