"""Isolate GeoCalib from the MAMMA camera model's GPU allocation."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from mocap.mamma_amd_runtime import configuration
cfg=configuration()
if Path(sys.executable).resolve()!=Path(cfg['python']).resolve():
    raise RuntimeError('Wrong interpreter for AMD MAMMA gravity.')
from mocap.amd_attention import configure_worker
configure_worker()
from mocap.mamma_gravity_worker import main
raise SystemExit(main())
