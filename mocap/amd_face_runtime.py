"""Pinned installer for the optional CPU face overlay; no AMD venv mutation."""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from urllib.error import URLError
from zipfile import ZipFile

from .paths import ROOT, HOME
from .storage import sha256


def installer():
    lock = json.loads((ROOT/'installer/runtime-lock.json').read_text(encoding='utf-8'))
    target = ROOT/'.setup/amd/bootstrap-git/uv.exe'
    if target.is_file() and sha256(target) == lock['uv_sha256']:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='face-bootstrap-', dir=target.parent) as temp:
        archive = Path(temp)/'uv.zip'
        url = ('https://releases.astral.sh/github/uv/releases/download/' +
               lock['uv_version'] + '/uv-x86_64-pc-windows-msvc.zip')
        try:
            with urlopen(url, timeout=60) as response:
                data = response.read(64*1024**2+1)
        except URLError:
            # Some networks deny the release host. This official PyPI wheel
            # contains exactly the same hash-pinned executable.
            if lock['uv_version'] != '0.13.1':
                raise
            url = 'https://files.pythonhosted.org/packages/2a/8e/d23278bb327d2a75dc1d033c81b7fe23bbb28e363e02e7f306abd047924a/uv-0.13.1-py3-none-win_amd64.whl'
            with urlopen(url, timeout=60) as response:
                data = response.read(64*1024**2+1)
            import hashlib
            if hashlib.sha256(data).hexdigest() != '4f693cd4feb52f08f30474c4612f24be2050472609be65b9960b635f286da284':
                raise ValueError('Face installer wheel SHA-256 verification failed.')
        if len(data) > 64*1024**2:
            raise ValueError('Face installer download exceeds its size limit.')
        archive.write_bytes(data)
        with ZipFile(archive) as zipped:
            names = [name for name in zipped.namelist() if Path(name).name == 'uv.exe']
            if len(names) != 1:
                raise ValueError('Face installer archive must contain one uv executable.')
            candidate = Path(temp)/'uv.exe'
            candidate.write_bytes(zipped.read(names[0]))
        if sha256(candidate) != lock['uv_sha256']:
            raise ValueError('Face installer SHA-256 verification failed.')
        os.replace(candidate, target)
    return target


def install_packages(target, lock):
    env = os.environ.copy()
    for key in ('PYTHONHOME', 'PYTHONPATH', 'VIRTUAL_ENV'):
        env.pop(key, None)
    env.update(UV_NO_CONFIG='1', UV_PYTHON_DOWNLOADS='never',
               UV_CACHE_DIR=str(HOME/'cache/face_runtime/uv-cache'))
    subprocess.run([str(installer()), 'pip', 'install', '--python', sys.executable,
        '--no-config', '--index-url', 'https://pypi.org/simple', '--require-hashes',
        '--only-binary', ':all:', '--target', str(target), '-r', str(lock)],
        check=True, env=env, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
