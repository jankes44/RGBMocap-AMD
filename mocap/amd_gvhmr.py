"""Scoped, measured GVHMR feature precision; motion and CPU decoding stay FP32."""
from contextlib import contextmanager
import os


def precision(torch=None, project=None):
    if torch is None:
        import torch
    from .amd_attention import supported
    if not supported(torch):
        return 'fp32'
    if project is not None:
        import json
        from pathlib import Path
        model = json.loads((Path(project)/'project.json').read_text(encoding='utf-8')).get('pipeline', {}).get('model')
        if model == 'gvhmr_fp32': return 'fp32'
        if model == 'gvhmr': return 'fp16'
    value = os.environ.get('RGB_MOCAP_GVHMR_PRECISION', 'fp16')
    if value not in ('fp32', 'fp16', 'bf16'):
        raise ValueError('RGB_MOCAP_GVHMR_PRECISION must be fp32, fp16 or bf16')
    return value


@contextmanager
def feature_precision(module, project=None):
    import torch
    mode = precision(torch, project) if project is not None else precision(torch)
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
