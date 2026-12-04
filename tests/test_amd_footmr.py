from contextlib import nullcontext
import pytest
import torch
from mocap.amd_footmr import image_precision, image_settings


def test_image_settings_keep_conservative_fallback(monkeypatch):
    monkeypatch.setattr('mocap.amd_attention.supported',lambda _:False)
    assert image_settings(8*2**30,8*2**30,16)==('fp32',1)
    monkeypatch.setattr('mocap.amd_attention.supported',lambda _:True)
    assert image_settings(8*2**30,8*2**30,16)==('fp16',4)
    assert image_settings(8*2**30,8*2**30,1)==('fp16',1)
    assert image_settings(3*2**30,8*2**30,16)==('fp16',1)
    assert image_settings(8*2**30,2*2**30,16)==('fp16',1)


def test_precision_scope_restores_on_error_and_decodes_float32(monkeypatch):
    calls=[]
    def autocast(device,**kwargs):
        calls.append((device,kwargs));return nullcontext()
    monkeypatch.setattr(torch,'autocast',autocast)
    class Model(torch.nn.Module):
        def forward(self,x):return x.half()
    model=Model()
    with pytest.raises(RuntimeError):
        with image_precision(model,'fp16'):
            assert model(torch.ones(2)).dtype==torch.float32
            raise RuntimeError('simulated OOM')
    assert 'forward' not in model.__dict__
    assert calls==[('cuda',{'dtype':torch.float16})]
    override=lambda x:x
    model.forward=override
    with image_precision(model,'fp16'):pass
    assert model.forward is override
    with image_precision(model,'fp32'):
        assert model.forward is override


def test_unsupported_precision_is_rejected():
    with pytest.raises(ValueError):
        with image_precision(torch.nn.Identity(),'bf16'):pass


def test_explicit_low_memory_keeps_one_image(monkeypatch):
    from mocap.footmr import resource_plan
    monkeypatch.setenv('RGB_MOCAP_BACKEND','rocm')
    monkeypatch.setattr('mocap.amd_attention.supported',lambda _:True)
    monkeypatch.setattr('mocap.compute_policy.image_plan',lambda *args:dict(
        image_batch=4,mode='low_memory',core_frames=256,halo_frames=720))
    plan=resource_plan(8*2**30,8*2**30)
    assert plan['image_batch']==1 and plan['image_precision']=='fp16'
    assert plan['core_frames']==256 and plan['halo_frames']==720
