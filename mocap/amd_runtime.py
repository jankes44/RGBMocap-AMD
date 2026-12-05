"""Opt-in experimental ROCm environment, separate from managed CUDA profiles."""
import os
import sys
from pathlib import Path

SUPPORTED_MODELS = ('exmr', 'gvhmr', 'gvhmr_fp32', 'instanthmr', 'mamma')


def model_available(key):
    return key in SUPPORTED_MODELS if enabled() else key not in ('gvhmr_fp32','instanthmr')


def model_viewable(key):
    """Saved native MAMMA results can be reviewed without its inference runtime."""
    return model_available(key) or (enabled() and key == 'mamma')


def default_refinements(key='gvhmr'):
    refine = key == 'gvhmr' and not enabled()
    return (refine, refine, True, refine)


def enabled():
    return os.environ.get('RGB_MOCAP_BACKEND') == 'rocm'


def python(root):
    return Path(root) / '.venv-amd' / 'Scripts' / 'python.exe'


def verify(root):
    if Path(sys.executable).resolve() != python(root).resolve():
        raise RuntimeError('Use RGBMoCapAMD.cmd with the isolated .venv-amd environment.')
    import torch
    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError('The AMD environment requires a working ROCm PyTorch GPU.')
    return {'torch': str(torch.__version__), 'hip': torch.version.hip,
            'device': torch.cuda.get_device_name(0)}


def command(root, stage, args):
    if stage.startswith('mamma_'):
        from .mamma_runtime import command as mamma_command
        return mamma_command(stage, args)
    if stage == 'face_track':
        from .face_runtime import command as face_command
        return face_command(args)
    allowed = {'instant_reconstruct', 'instant_correct', 'diagnose', 'save_project', 'download', 'import_model', 'prepare', 'track', 'people', 'person', 'rig', 'mesh', 'export',
               'correct', 'save_fbx', 'copy_bvh', 'save_blend', 'save_blend_scene',
               'camera_background', 'camera_reference', 'exmr_preprocess',
               'exmr_features', 'exmr', 'exmr_batch', 'features', 'gvhmr', 'gvhmr_batch', 'handflow', 'footmr'}
    if stage not in allowed:
        raise RuntimeError('The experimental AMD profile does not support stage: ' + stage)
    exe = python(root)
    if not exe.is_file():
        raise RuntimeError('Missing isolated .venv-amd environment.')
    return [str(exe), '-X', 'utf8', '-u', '-m', 'mocap.worker_progress', stage, *map(str, args)]


def correction_binary(root):
    """Return only a module matching the running Python ABI."""
    from importlib.machinery import EXTENSION_SUFFIXES
    for suffix in EXTENSION_SUFFIXES:
        candidate = Path(root) / '.runtime/native' / ('_motion_correction' + suffix)
        if candidate.is_file():
            return candidate
    return None
