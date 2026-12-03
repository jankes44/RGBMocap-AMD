"""Bounded host-memory loading for the experimental ROCm Sapiens path."""


def load_sapiens(factory, checkpoint, device):
    import torch
    from safetensors import safe_open

    # Allocate no random FP32 model on the CPU: all persistent tensors are
    # replaced by checkpoint values, with strict key/shape checks below.
    with torch.device('meta'):
        model = factory()
    expected = model.state_dict()
    loaded = {}
    with safe_open(str(checkpoint), framework='pt', device='cpu') as source:
        keys = list(source.keys())
        if set(keys) != set(expected):
            raise ValueError('Sapiens checkpoint keys differ from the model.')
    # Close each mapping after its synchronous device transfer. Keeping a
    # single Windows mapping open can retain gigabytes of resident CPU pages.
    for key in keys:
        with safe_open(str(checkpoint), framework='pt', device='cpu') as source:
            value = source.get_tensor(key)
            if value.shape != expected[key].shape:
                raise ValueError('Sapiens checkpoint shape differs for ' + key)
            # Identical conversion to the existing backbone.half() and
            # decode_head.half(), including their floating-point buffers.
            dtype = torch.float16 if value.is_floating_point() and key.startswith(('backbone.', 'decode_head.')) else value.dtype
            loaded[key] = value.to(device=device, dtype=dtype)
            del value
    model.load_state_dict(loaded, strict=True, assign=True)
    del loaded, expected
    residual = [key for key, value in list(model.named_parameters()) + list(model.named_buffers()) if value.is_meta]
    if residual:
        raise RuntimeError('Sapiens has uninitialized non-checkpoint tensors: ' + ', '.join(residual))
    return model.eval()
