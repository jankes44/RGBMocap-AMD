"""Explicit ROCm MAMMA registration, separate from the managed CUDA runtime."""
import json
import os
import sys
from pathlib import Path
from .paths import ROOT
from .storage import sha256

RECEIPT = '.setup/mamma-amd-runtime.json'
HELPERS = ('mamma_amd_runtime.py', 'mamma_amd_frames.py', 'mamma_amd_geometry.py',
           'mamma_amd_sparse.py', 'mamma_amd_kinematics.py', 'mamma_amd_projection.py')
PROFILE = dict(sam_precision='bf16', sam_batch=1, landmark_precision='fp16',
               landmark_batch=1, fit_precision='fp32', vertex_index=True,
               sparse_single_actor=True, kinematics='grouped', camera_cache=True)


def helper_identity(root=ROOT):
    return {name: sha256(Path(root)/'mocap'/name) for name in HELPERS}


def configuration(root=ROOT):
    path = Path(root)/RECEIPT
    if not path.is_file():
        raise RuntimeError('AMD MAMMA runtime is not configured. See docs/AMD_MAMMA.md.')
    value = json.loads(path.read_text(encoding='utf-8'))
    if value.get('backend') != 'rocm' or value.get('version') != 1:
        raise ValueError('Invalid AMD MAMMA runtime receipt.')
    for key in ('python', 'engine', 'sam2'):
        p = Path(value[key])
        if not p.is_absolute() or not p.exists():
            raise RuntimeError('Missing AMD MAMMA '+key+'. Project data was preserved.')
    if value.get('profile') != PROFILE or value.get('helpers') != helper_identity(root):
        raise RuntimeError('AMD MAMMA adapters changed; revalidate its runtime before reconstruction.')
    return value


def activate():
    import importlib.metadata as metadata
    cfg = configuration()
    if Path(sys.executable).resolve() != Path(cfg['python']).resolve():
        raise RuntimeError('MAMMA must use its isolated AMD interpreter.')
    for name, version in cfg['packages'].items():
        if metadata.version(name) != version:
            raise RuntimeError('AMD MAMMA package changed: '+name)
    from .mamma_runtime import verify_engine
    verify_engine(cfg)
    sam_root = Path(cfg['sam2']).resolve()
    actual = {str(f.relative_to(sam_root)): sha256(f) for f in (sam_root/'sam2').rglob('*.py')}
    if actual != cfg['sam_files']:
        raise RuntimeError('AMD SAM source changed; revalidate the MAMMA runtime.')
    import torch
    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError('AMD MAMMA requires a working ROCm GPU.')
    arch = getattr(torch.cuda.get_device_properties(0), 'gcnArchName', '').split(':')[0]
    if arch != cfg['gpu_arch']:
        raise RuntimeError('Revalidate MAMMA optimized settings on this GPU first.')
    sys.path.insert(0, cfg['sam2'])
    stage = sys.argv[1]
    # Never inherit experimental precision/batching overrides from a shell.
    for key in list(os.environ):
        if key.startswith(('MAMMA_AMD_', 'MAMMA_TRIAL_')):
            os.environ.pop(key)
    os.environ.update(MAMMA_AMD_PRECISION='fp16' if stage == 'mamma_landmarks' else
                      'bf16' if stage == 'mamma_masks' else 'fp32',
                      MAMMA_AMD_BATCH='1', MAMMA_AMD_INDEX='1',
                      MAMMA_AMD_SPARSE='1', MAMMA_AMD_KINEMATICS='grouped',
                      MAMMA_AMD_CAMERA_CACHE='1')
    from .amd_attention import configure_worker, supported
    configure_worker(torch)
    if stage in ('mamma_masks', 'mamma_camera') and supported(torch):
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_mem_efficient_sdp(True)
    from .mamma_amd_geometry import connected_components, signed_distance
    import sam2.utils.misc
    sam2.utils.misc.get_connected_components = connected_components
    import types
    package = types.ModuleType('pytorch_sdf')
    module = types.ModuleType('pytorch_sdf.sdf')
    class SDF:
        def __init__(self, distance_method='bvh'):
            if distance_method != 'bvh': raise ValueError(distance_method)
        def sdf_with_winding_numbers(self, points, triangles, vertices=None):
            return signed_distance(points, triangles)
    module.SDF = SDF
    package.sdf = module
    sys.modules['pytorch_sdf'] = package
    sys.modules['pytorch_sdf.sdf'] = module
    from . import mamma_sam_frames
    from .mamma_amd_frames import direct_video_frames
    mamma_sam_frames.direct_video_frames = direct_video_frames
    return Path(cfg['engine'])
