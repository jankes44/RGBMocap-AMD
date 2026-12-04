"""Measured FootMR image precision; ankle refinement always remains FP32."""
from contextlib import contextmanager


def image_settings(free_vram, available_ram, requested):
    import torch
    from .amd_attention import supported
    if not supported(torch):
        return 'fp32', 1
    # Keep the existing low-memory request and OOM backoff. Four source images
    # include eight evaluations because mirrored-image testing stays enabled.
    enough = free_vram >= 4 * 2**30 and available_ram >= 3 * 2**30
    return 'fp16', min(requested, 4) if enough else 1


@contextmanager
def image_precision(module, mode):
    if mode == 'fp32':
        yield
        return
    if mode != 'fp16':
        raise ValueError(f'Unsupported FootMR image precision: {mode}')
    import torch
    original = module.forward
    had_override = 'forward' in module.__dict__

    def forward(*args, **kwargs):
        with torch.autocast('cuda', dtype=torch.float16):
            output = original(*args, **kwargs)
        # UDP heatmap decoding and the temporal ankle model retain FP32.
        return output.float()

    module.forward = forward
    try:
        yield
    finally:
        if had_override:
            module.forward = original
        else:
            del module.forward
