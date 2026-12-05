"""Verify/register an existing isolated AMD MAMMA installation (no downloads)."""
import argparse
import json
import subprocess
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--python', type=Path, required=True)
    p.add_argument('--engine', type=Path, required=True)
    p.add_argument('--sam2', type=Path, required=True)
    a = p.parse_args()
    python, engine, sam2 = (x.resolve() for x in (a.python,a.engine,a.sam2))
    from mocap.mamma_runtime import snapshot
    from mocap.mamma_amd_runtime import PROFILE, RECEIPT, helper_identity
    from mocap.storage import atomic_json
    for file, marker in [('speed_landmarks.py','MAMMA_AMD_PRECISION'),
                         ('optimization/utils/optimization.py','MAMMA_AMD_CAMERA_CACHE')]:
        if marker not in (engine/file).read_text(encoding='utf-8'):
            raise RuntimeError('Missing optimized AMD engine adapter: '+file)
    code = '''import sys,json,importlib.metadata as m
sys.path[:0]=[sys.argv[1],sys.argv[2]]
import torch,torchvision,smplx,timm,open_clip,sam2,cv2
from mocap.mamma_amd_geometry import connected_components,signed_distance
assert torch.version.hip and torch.cuda.is_available(), 'ROCm GPU unavailable'
x=torch.arange(16.,device='cuda').reshape(4,4);assert torch.isfinite(x@x).all()
mask=torch.zeros(1,1,4,4,device='cuda',dtype=torch.uint8);mask[:,:,1:3,1:3]=1
labels,areas=connected_components(mask);assert int(areas[0,0,1,1])==4
points=torch.tensor([[[.2,.2,1.]]],device='cuda',requires_grad=True)
tri=torch.tensor([[[[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]]]],device='cuda')
d,_=signed_distance(points,tri);d.sum().backward();assert torch.isfinite(points.grad).all()
assert abs(float(d)-1)<1e-5
torch.cuda.synchronize()
packages={n:m.version(n) for n in ('torch','torchvision','numpy','scipy','smplx','timm','open_clip_torch','opencv-python','hydra-core','omegaconf')}
print(json.dumps(dict(packages=packages,gpu=torch.cuda.get_device_name(),gpu_arch=torch.cuda.get_device_properties(0).gcnArchName.split(':')[0],python_version=sys.version)))
'''
    run = subprocess.run([str(python),'-I','-X','utf8','-c',code,str(ROOT),str(sam2)],
                         capture_output=True,text=True,encoding='utf-8',timeout=120)
    if run.returncode: raise RuntimeError(run.stderr[-6000:])
    checked = json.loads(run.stdout.strip().splitlines()[-1])
    sam_files={str(f.relative_to(sam2)):__import__('hashlib').sha256(f.read_bytes()).hexdigest()
               for f in (sam2/'sam2').rglob('*.py')}
    entry=dict(version=1,backend='rocm',python=str(python),engine=str(engine),sam2=str(sam2),
               engine_files=snapshot(engine),sam_files=sam_files,helpers=helper_identity(),
               profile=PROFILE,verification='ROCm matmul, SAM components, SDF distance/gradient',**checked)
    atomic_json(ROOT/RECEIPT,entry)
    print(json.dumps({k:entry[k] for k in ('gpu','gpu_arch','verification','profile')},indent=2))

if __name__=='__main__':main()
