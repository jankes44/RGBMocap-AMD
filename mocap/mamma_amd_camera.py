"""GeoCalib source overlay for the separately verified ROCm MAMMA runtime."""
import json
import sys
from pathlib import Path
from .paths import ROOT
from .storage import sha256


def configuration():
    receipt=ROOT/'.setup/mamma-amd-camera.json'
    if not receipt.is_file():
        raise RuntimeError('AMD MAMMA automatic cameras need GeoCalib support. See docs/AMD_MAMMA.md.')
    value=json.loads(receipt.read_text(encoding='utf-8'))
    folder=Path(value['folder'])
    if not folder.is_absolute() or value.get('backend')!='rocm':
        raise ValueError('Invalid AMD camera support receipt.')
    for name,digest in value['files'].items():
        p=(folder/name).resolve()
        if not p.is_relative_to(folder.resolve()) or sha256(p)!=digest:
            raise RuntimeError('AMD GeoCalib source changed; revalidate camera support.')
    return value


def support_identity():
    from .mamma_amd_runtime import configuration as runtime
    cfg=runtime();support=configuration()
    return dict(backend='rocm',support=support,packages=cfg['packages'],
                python=cfg['python'],adapter=sha256(Path(__file__)))


def activate():
    cfg=configuration()
    sys.path.insert(0,cfg['folder'])
    import importlib.metadata as m
    for name,version in cfg['packages'].items():
        if m.version(name)!=version:raise RuntimeError('AMD camera dependency changed: '+name)
    return Path(cfg['folder'])
