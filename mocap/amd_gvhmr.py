"""Scoped, measured GVHMR feature precision; motion and CPU decoding stay FP32."""
from contextlib import contextmanager
import os


def precision(torch=None):
    if torch is None:
        import torch
    from .amd_attention import supported
    if not supported(torch):
        return 'fp32'
    value = os.environ.get('RGB_MOCAP_GVHMR_PRECISION', 'fp16')
    if value not in ('fp32', 'fp16', 'bf16'):
        raise ValueError('RGB_MOCAP_GVHMR_PRECISION must be fp32, fp16 or bf16')
    return value


@contextmanager
def feature_precision(module):
    import torch
    mode = precision(torch)
    if mode == 'fp32':
        yield
        return
    dtype = {'fp16': torch.float16, 'bf16': torch.bfloat16}[mode]
    original = module.forward
    had_override = 'forward' in module.__dict__

    def forward(*args, **kwargs):
        with torch.autocast('cuda', dtype=dtype):
            output = original(*args, **kwargs)
        # ViTPose's NumPy heatmap decoder and GVHMR's temporal model need FP32.
        return output.float()

    module.forward = forward
    try:
        yield
    finally:
        if had_override:
            module.forward = original
        else:
            del module.forward
