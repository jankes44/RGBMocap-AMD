"""Install the isolated AMD runtime from reviewed, hash-pinned packages."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.pinned_download import download, digest, valid
from tools.session_lock import app_lock

GPU_PATTERNS = {
    'gfx1102': r'\bRX\s+7600(?:\s+XT)?\b',
    'gfx1101': r'\bRX\s+(?:7700\s+XT|7800\s+XT)\b',
    'gfx1100': r'\bRX\s+7900\s+(?:XT|XTX|GRE)\b',
    'gfx1200': r'\bRX\s+9060\s+XT\b',
    'gfx1201': r'\bRX\s+9070(?:\s+(?:XT|GRE))?\b',
}

def detect_gpu(names):
    matches = {arch for arch, pattern in GPU_PATTERNS.items()
               if any(re.search(pattern, name, re.I) for name in names)}
    if len(matches) != 1:
        raise RuntimeError('No unambiguous supported desktop Radeon found: ' + ', '.join(names) +
            '. See docs/AMD.md for supported profiles. No CUDA fallback is installed.')
    return matches.pop()

def run(command, **kwargs):
    subprocess.run([str(x) for x in command], cwd=ROOT, check=True, **kwargs)

def unpack(archive, target):
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        for info in z.infolist():
            if not (target / info.filename).resolve().is_relative_to(target.resolve()):
                raise ValueError('Unsafe archive member')
        z.extractall(target)

def source_wheel(spec, cache):
    source = (ROOT / spec['source']).resolve()
    if not source.is_relative_to(ROOT / 'installer/runtime_sources'):
        raise ValueError('Unexpected bundled package source')
    wheel = cache / spec['filename']
    with zipfile.ZipFile(wheel, 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for path in sorted(source.rglob('*')):
            if not path.is_file() or path.name == 'SOURCE_WHEEL.json':
                continue
            info = zipfile.ZipInfo(path.relative_to(source).as_posix(), (1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            z.writestr(info, path.read_bytes())
    if not valid(wheel, spec):
        raise RuntimeError('Bundled source changed: ' + spec['name'])
    return wheel


def gvhmr_asset_specs():
    rows = json.loads((ROOT/'installer/external-assets.json').read_text(encoding='utf-8'))['files']
    return [row for row in rows if row['path'].startswith((
        'third_party/GVHMR/hmr4d/network/', 'third_party/GVHMR/hmr4d/utils/body_model/'))]


def gvhmr_assets(cache):
    """Fetch pinned inference support data; checkpoints/body models stay separate."""
    for spec in gvhmr_asset_specs():
        target = ROOT/spec['path']
        if valid(target, spec):
            continue
        if target.exists():
            raise RuntimeError('Unexpected existing GVHMR support data; preserve and inspect: ' + str(target))
        source = download(cache, target.name, dict(spec, url=spec['urls'][0]), filename=target.name)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)

def shortcut():
    # Pass paths in the environment, never interpolate them as PowerShell code.
    env = os.environ.copy()
    env['RGB_AMD_INSTALL_ROOT'] = str(ROOT)
    script = r'''$r=$env:RGB_AMD_INSTALL_ROOT
    $s=New-Object -ComObject WScript.Shell
    $path=Join-Path ([Environment]::GetFolderPath('Desktop')) 'RGB MoCap AMD.lnk'
    $l=$s.CreateShortcut($path)
    if ((Test-Path -LiteralPath $path) -and $l.WorkingDirectory -ne $r) {
      $path=Join-Path $r 'RGB MoCap AMD.lnk'; $l=$s.CreateShortcut($path)
      Write-Host 'An existing desktop shortcut was preserved; new shortcut is in the app folder.'
    }
    $l.TargetPath=Join-Path $r '.venv-amd\Scripts\pythonw.exe'
    $l.Arguments='-X utf8 "'+(Join-Path $r 'tools\amd_gui.py')+'"'
    $l.WorkingDirectory=$r
    $l.Description='RGB MoCap AMD - ExMR and GVHMR'
    $l.Save()'''
    run(['powershell.exe', '-NoProfile', '-Command', script], env=env)

def install(args):
    if sys.platform != 'win32' or sys.maxsize < 2**32:
        raise RuntimeError('This installer requires x64 Windows.')
    raw = subprocess.check_output(['powershell.exe', '-NoProfile', '-Command',
        '@(Get-CimInstance Win32_VideoController | ForEach-Object Name) | ConvertTo-Json -Compress'],
        text=True, encoding='utf-8')
    names = json.loads(raw)
    if isinstance(names, str): names = [names]
    arch = detect_gpu(names)
    lock = json.loads((ROOT/'installer/amd-runtime-lock.json').read_text())
    if arch not in lock['architectures']:
        raise RuntimeError('This GPU profile has no pinned package set: ' + arch)
    print('Detected:', ', '.join(names), '/', arch, flush=True)
    if arch != 'gfx1102':
        print('This profile is experimental; only RX 7600 has end-to-end testing.', flush=True)
    if shutil.disk_usage(ROOT).free < 25 * 1024**3:
        raise RuntimeError('Allow at least 25 GiB free for runtime setup, plus model downloads.')
    # Fail before installing packages when the system C++ redistributable is missing.
    import ctypes
    try:
        ctypes.WinDLL('vcruntime140_1.dll')
    except OSError as exc:
        raise RuntimeError('Install Microsoft Visual C++ x64 Redistributable, then retry: '
                           'https://aka.ms/vc14/vc_redist.x64.exe') from exc
    work = ROOT/'.setup/amd'
    cache = work/'downloads'
    cache.mkdir(parents=True, exist_ok=True)
    receipt = work/'installed.json'
    receipt.unlink(missing_ok=True)
    uv = work/'bootstrap-git/uv.exe'
    upstream = json.loads((ROOT/'installer/runtime-lock.json').read_text())
    if digest(uv) != upstream['uv_sha256']:
        raise RuntimeError('Bootstrap verification failed. Run Setup_AMD.cmd.')
    env = os.environ.copy()
    for key in ('PYTHONHOME', 'PYTHONPATH', 'VIRTUAL_ENV', 'RGB_MOCAP_MANAGED'):
        env.pop(key, None)
    env.update(UV_NO_CONFIG='1', UV_CACHE_DIR=str(work/'uv-cache'),
               UV_PYTHON_DOWNLOADS='never', PYTHONUTF8='1', RGB_MOCAP_BACKEND='rocm',
               RGB_MOCAP_DATA=str(ROOT))
    python = ROOT/'.venv-amd/Scripts/python.exe'
    if not python.is_file():
        run([uv, 'venv', ROOT/'.venv-amd', '--python', sys.executable, '--no-config'], env=env)
    else:
        version = subprocess.check_output([str(python), '-I', '-c',
            'import sys; print("%s.%s"%sys.version_info[:2])'], text=True).strip()
        if version != '3.12':
            raise RuntimeError('Existing .venv-amd is not Python 3.12; keep it and use a fresh checkout.')
    packages = lock['packages'] + lock['architectures'][arch]
    files = []
    for i, spec in enumerate(packages, 1):
        print(f'[{i}/{len(packages)}] {spec["name"]} {spec["version"]}', flush=True)
        files.append(source_wheel(spec, cache) if 'source' in spec else
                     download(cache, spec['name'], spec, filename=spec['filename']))
    wheels = [p for p in files if p.suffix == '.whl']
    for start in range(0, len(wheels), 18):
        run([uv, 'pip', 'install', '--python', python, '--no-deps', *wheels[start:start+18]], env=env)
    for source in (p for p in files if p.suffix != '.whl'):
        run([uv, 'pip', 'install', '--python', python, '--no-deps', '--no-build-isolation', source], env=env)
    # Standard venv redirectors provide a genuine console-free pythonw launcher.
    base = Path(subprocess.check_output([str(python), '-I', '-c',
                 'import sys; print(sys.base_prefix)'], text=True).strip())
    for name in ('python.exe', 'pythonw.exe'):
        shutil.copy2(base/'Lib/venv/scripts/nt'/name, python.parent/name)
    support = json.loads((ROOT/'installer/git-support-lock.json').read_text())
    spec = support['ffmpeg']
    archive = download(cache, 'ffmpeg', spec)
    unpack(archive, ROOT/'.runtime/ffmpeg')
    binary_dir = ROOT/'tools/bin'
    binary_dir.mkdir(parents=True, exist_ok=True)
    for name in ('ffmpeg.exe', 'ffprobe.exe'):
        shutil.copy2(ROOT/'.runtime/ffmpeg'/spec['archive_root']/'bin'/name, binary_dir/name)
    native = json.loads((ROOT/'prebuilt/motion-correction-amd/build.json').read_text())
    binary = ROOT/'prebuilt/motion-correction-amd'/native['filename']
    if not valid(binary, native):
        raise RuntimeError('Contact correction binary failed its hash check.')
    target = ROOT/'.runtime/native'
    target.mkdir(parents=True, exist_ok=True)
    shutil.copy2(binary, target/binary.name)
    gvhmr_assets(cache/'gvhmr-assets')
    run([python, '-X', 'utf8', ROOT/'tools/verify_amd_setup.py', '--output', work/'verification.json'], env=env)
    verified = json.loads((work/'verification.json').read_text())
    if verified['architecture'] != arch:
        raise RuntimeError('Torch selected a different GPU than the installed profile. '
                           'Check GPU visibility settings and rerun setup.')
    if not args.no_shortcut:
        shortcut()
    receipt.write_text(json.dumps({'runtime_ready': True, 'models_ready': False,
        'architecture': arch, 'lock_sha256': digest(ROOT/'installer/amd-runtime-lock.json'),
        'verification': 'verification.json'}, indent=2)+'\n')
    print('\nAMD runtime installed and verified. Models are a separate step.\n'
          'Open RGBMoCapAMD-GUI.cmd (or the desktop shortcut), then open Model Manager.\n'
          'Select ExMR or GVHMR in Model Manager. Download its weights and import required registered model files.\n'
          'Read docs/AMD.md for exact instructions. No system Python or driver was changed.', flush=True)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--no-shortcut', action='store_true')
    args = parser.parse_args()
    with app_lock(ROOT):
        install(args)

if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        print('\nAMD SETUP FAILED: ' + str(exc), file=sys.stderr, flush=True)
        raise SystemExit(1)
