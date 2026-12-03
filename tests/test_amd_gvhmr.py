from contextlib import nullcontext
import pytest
import torch
from mocap import amd_gvhmr, amd_attention


def test_unverified_runtime_keeps_fp32(monkeypatch):
    monkeypatch.setattr(amd_attention, 'supported', lambda _: False)
    monkeypatch.setenv('RGB_MOCAP_GVHMR_PRECISION', 'fp16')
    assert amd_gvhmr.precision(torch) == 'fp32'


@pytest.mark.parametrize('mode', ['fp16', 'bf16', 'fp32'])
def test_explicit_precision(monkeypatch, mode):
    monkeypatch.setattr(amd_attention, 'supported', lambda _: True)
    monkeypatch.setenv('RGB_MOCAP_GVHMR_PRECISION', mode)
    assert amd_gvhmr.precision(torch) == mode


def test_default_and_invalid_override(monkeypatch):
    monkeypatch.setattr(amd_attention, 'supported', lambda _: True)
    monkeypatch.delenv('RGB_MOCAP_GVHMR_PRECISION', raising=False)
    assert amd_gvhmr.precision(torch) == 'fp16'
    monkeypatch.setenv('RGB_MOCAP_GVHMR_PRECISION', 'typo')
    with pytest.raises(ValueError):
        amd_gvhmr.precision(torch)


@pytest.mark.parametrize('override', [False, True])
def test_forward_scope_casts_output_and_restores_after_failure(monkeypatch, override):
    monkeypatch.setattr(amd_gvhmr, 'precision', lambda _: 'fp16')
    calls = []
    def autocast(device, dtype):
        calls.append((device, dtype))
        return nullcontext()
    monkeypatch.setattr(torch, 'autocast', autocast)
    module = torch.nn.Identity()
    if override:
        module.forward = lambda x: x + 1
    original = module.forward
    with pytest.raises(RuntimeError, match='intentional'):
        with amd_gvhmr.feature_precision(module):
            value = module(torch.tensor([2], dtype=torch.float16))
            assert value.dtype == torch.float32
            assert value.item() == (3 if override else 2)
            raise RuntimeError('intentional')
    assert module.forward == original
    assert ('forward' in module.__dict__) == override
    assert calls == [('cuda', torch.float16)]


def test_fp32_does_not_wrap_forward(monkeypatch):
    monkeypatch.setattr(amd_gvhmr, 'precision', lambda _: 'fp32')
    module = torch.nn.Identity()
    with amd_gvhmr.feature_precision(module):
        assert 'forward' not in module.__dict__


@pytest.mark.parametrize('model,expected', [('gvhmr','fp16'),('gvhmr_fp32','fp32')])
def test_saved_model_precision_overrides_environment(monkeypatch,tmp_path,model,expected):
    import json
    monkeypatch.setattr(amd_attention,'supported',lambda _:True)
    monkeypatch.setenv('RGB_MOCAP_GVHMR_PRECISION','bf16')
    (tmp_path/'project.json').write_text(json.dumps({'pipeline':{'model':model}}))
    assert amd_gvhmr.precision(torch,tmp_path)==expected
