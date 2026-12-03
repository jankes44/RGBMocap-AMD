"""Measured Sapiens/SAM attention policy for the Windows RX 7600 runtime.

ROCm caches its experimental-kernel opt-in on first use. Configure the worker
before any attention calls, but keep fast backends disabled outside measured feature scopes so
HaMeR and the motion model retain their existing math-attention path.
"""
from contextlib import contextmanager
import os

TESTED_TORCH = '2.15.0+rocm10.2.0'

def supported(torch):
    if os.name != 'nt' or os.environ.get('RGB_MOCAP_BACKEND') != 'rocm' or not torch.version.hip:
        return False
    if str(torch.__version__) != TESTED_TORCH or not torch.cuda.is_available():
        return False
    return getattr(torch.cuda.get_device_properties(0), 'gcnArchName', '').split(':')[0] == 'gfx1102'

def configure_worker(torch_module=None):
    if torch_module is None:
        import torch as torch_module
    if not supported(torch_module):
        return
    os.environ['TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL'] = '1'
    torch_module.backends.cuda.enable_flash_sdp(False)
    torch_module.backends.cuda.enable_mem_efficient_sdp(False)
    torch_module._rgbmocap_fast_attention = True

def batch_size(requested, torch):
    if not supported(torch):
        return requested
    # Batch 8 is fast with fused attention, but ~9x slower on the math path.
    cap = 8 if getattr(torch, '_rgbmocap_fast_attention', False) else 4
    return min(requested, cap)

@contextmanager
def attention():
    import torch
    if not getattr(torch, '_rgbmocap_fast_attention', False):
        yield
        return
    from torch.nn.attention import sdpa_kernel, SDPBackend
    with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION,
                      SDPBackend.MATH]):
        yield
