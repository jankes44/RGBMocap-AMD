"""Launch the local AMD desktop environment."""
import os
import sys
import subprocess
import traceback
from pathlib import Path
root = Path(__file__).resolve().parents[1]
os.chdir(root)
sys.path.insert(0, str(root))
os.environ.pop('PYTHONHOME', None)
os.environ.pop('PYTHONPATH', None)
os.environ.pop('RGB_MOCAP_MANAGED', None)
os.environ.update(RGB_MOCAP_BACKEND='rocm', RGB_MOCAP_DATA=str(root),
    HF_HOME=str(root/'cache/huggingface'), TORCH_HOME=str(root/'cache/torch'),
    XDG_CACHE_HOME=str(root/'cache'), YOLO_CONFIG_DIR=str(root/'cache/ultralytics'))
(root/'cache/ultralytics').mkdir(parents=True, exist_ok=True)
if not any(arg.startswith('--smoke-') for arg in sys.argv):
    log = (root/'cache/amd-gui.log').open('a', encoding='utf-8', buffering=1)
    sys.stdout = sys.stderr = log
from tools.session_lock import app_lock
try:
    with app_lock(root):
        # Keep Torch and its GPU context out of the editor process.
        checked = subprocess.run([str(root/'.venv-amd/Scripts/python.exe'), '-X', 'utf8',
            '-c', 'from mocap.amd_runtime import verify; from mocap.paths import ROOT; print(verify(ROOT))'],
            cwd=root, capture_output=True, text=True, encoding='utf-8',
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        if checked.returncode:
            message = 'AMD startup check failed.\n' + checked.stderr[-2000:]
            print(message, flush=True)
            import ctypes
            ctypes.windll.user32.MessageBoxW(None, message, 'RGB MoCap AMD', 0x10)
            raise SystemExit(1)
        from app import main
        raise SystemExit(main())
except Exception:
    message = traceback.format_exc()
    print(message, flush=True)
    import ctypes
    ctypes.windll.user32.MessageBoxW(None, 'RGB MoCap could not start.\n\n' + message[-1800:], 'RGB MoCap AMD', 0x10)
    raise SystemExit(1)
