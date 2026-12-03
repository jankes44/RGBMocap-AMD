"""Build CPU contact correction for the active AMD Python ABI.

Run with .venv-amd Python in an x64 Visual Studio developer terminal.
Requires CMake and network access for the pinned CMake dependencies.
"""
from pathlib import Path
import shutil
import subprocess
import sys
from importlib.machinery import EXTENSION_SUFFIXES

ROOT = Path(__file__).resolve().parents[1]

def main():
    cmake = shutil.which('cmake')
    if not cmake or not shutil.which('cl') or not shutil.which('nmake'):
        raise SystemExit('Use an x64 Visual Studio developer terminal with CMake installed.')
    build = ROOT / 'build/amd-correction'
    subprocess.run([cmake, '-S', str(ROOT/'third_party/KimodoMotionCorrection'),
        '-B', str(build), '-G', 'NMake Makefiles', '-DCMAKE_BUILD_TYPE=Release',
        '-DCMAKE_POLICY_VERSION_MINIMUM=3.5', '-DPython3_EXECUTABLE='+sys.executable,
        '-DPython3_ROOT_DIR='+sys.base_prefix,
        '-DCMAKE_CXX_FLAGS=/utf-8 /EHsc /wd4127 /wd4267'], check=True)
    subprocess.run([cmake, '--build', str(build), '--config', 'Release',
                    '--target', '_motion_correction'], check=True)
    output = ROOT / '.runtime/native'
    output.mkdir(parents=True, exist_ok=True)
    for suffix in EXTENSION_SUFFIXES:
        module = build / ('_motion_correction'+suffix)
        if module.is_file():
            target = output / module.name
            shutil.copy2(module, target)
            print(target)
            return
    raise RuntimeError('No correction module matching this Python ABI was built.')

if __name__ == '__main__':
    main()
