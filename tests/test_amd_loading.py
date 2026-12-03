import pytest
import torch
from safetensors.torch import save_file
from mocap.amd_loading import load_sapiens


class Example(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.BatchNorm1d(4))
        self.decode_head = torch.nn.Linear(4, 2)
        self.register_buffer('outside', torch.tensor([1.25], dtype=torch.float32))


def test_streamed_weights_match_existing_precision_policy(tmp_path):
    original = Example().eval()
    path = tmp_path/'weights.safetensors'
    save_file(original.state_dict(), str(path))
    loaded = load_sapiens(Example, path, 'cpu')
    original.backbone.half()
    original.decode_head.half()
    for key, value in original.state_dict().items():
        torch.testing.assert_close(value, loaded.state_dict()[key], rtol=0, atol=0)
    assert loaded.outside.dtype == torch.float32
    assert loaded.backbone[1].num_batches_tracked.dtype == torch.int64


def test_rejects_missing_checkpoint_weights(tmp_path):
    weights = Example().state_dict()
    weights.pop('decode_head.bias')
    path = tmp_path/'missing.safetensors'
    save_file(weights, str(path))
    with pytest.raises(ValueError, match='keys differ'):
        load_sapiens(Example, path, 'cpu')


def test_rejects_wrong_checkpoint_shapes(tmp_path):
    weights = Example().state_dict()
    weights['decode_head.bias'] = torch.zeros(3)
    path = tmp_path/'shape.safetensors'
    save_file(weights, str(path))
    with pytest.raises(ValueError, match='shape differs'):
        load_sapiens(Example, path, 'cpu')
