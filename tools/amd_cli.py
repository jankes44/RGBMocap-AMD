"""Launch the experimental AMD CLI without modifying managed CUDA runtimes."""
import os
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
os.environ['RGB_MOCAP_BACKEND'] = 'rocm'
os.environ.pop('RGB_MOCAP_MANAGED', None)
os.environ.update(HF_HOME=str(root/'cache/huggingface'), TORCH_HOME=str(root/'cache/torch'),
                  XDG_CACHE_HOME=str(root/'cache'),YOLO_CONFIG_DIR=str(root/'cache/ultralytics'))
(root/'cache/ultralytics').mkdir(parents=True,exist_ok=True)
from mocap.cli import main
raise SystemExit(main())
