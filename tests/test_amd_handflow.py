import torch
import pytest
from mocap.amd_handflow import load_hamer

class Example(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layer=torch.nn.Linear(4,3)
        # This constructor requires real CPU constants, like HaMeR's drop path.
        self.schedule=[x.item() for x in torch.linspace(0,1,3)]
        self.register_buffer('mean',torch.tensor([1.,2.,3.]))
    def forward(self,x):return self.layer(x)+self.mean

def test_empty_initialization_loads_exact_checkpoint(monkeypatch,tmp_path):
    monkeypatch.setattr(torch.nn.Module,'cuda',lambda self:self)
    source=Example().eval();path=tmp_path/'model.pt'
    torch.save({'state_dict':source.state_dict()},path)
    loaded=load_hamer(Example,path,device="cpu")
    x=torch.randn(2,4)
    torch.testing.assert_close(source(x),loaded(x),rtol=0,atol=0)
    assert loaded.schedule==source.schedule
    assert not any(t.is_meta for t in (*loaded.parameters(),*loaded.buffers()))

def test_empty_initialization_rejects_incomplete_checkpoint(monkeypatch,tmp_path):
    monkeypatch.setattr(torch.nn.Module,'cuda',lambda self:self)
    state=Example().state_dict();del state['layer.weight']
    path=tmp_path/'model.pt';torch.save({'state_dict':state},path)
    with pytest.raises(RuntimeError,match='Missing key'):
        load_hamer(Example,path,device="cpu")


@pytest.mark.parametrize('supported', [True,False])
def test_feature_precision_is_scoped_to_backbone(monkeypatch,supported):
    from mocap.amd_handflow import feature_precision
    monkeypatch.setattr('mocap.amd_attention.supported',lambda torch:supported)
    model=torch.nn.Module()
    model.backbone=torch.nn.Linear(4,4).eval()
    model.head=torch.nn.Linear(4,2).eval()
    assert feature_precision(model)==('fp16' if supported else 'fp32')
    assert model.backbone.weight.dtype==(torch.float16 if supported else torch.float32)
    assert model.head.weight.dtype==torch.float32
    out=model.backbone(torch.randn(2,4))
    assert out.dtype==torch.float32
    assert torch.isfinite(model.head(out)).all()
