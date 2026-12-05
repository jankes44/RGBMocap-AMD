"""Verify existing GeoCalib source/weights on the registered AMD runtime."""
import argparse,json,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',required=True,type=Path)
    p.add_argument('--image',required=True,type=Path)
    a=p.parse_args();source=a.source.resolve()
    from mocap.mamma_amd_runtime import configuration
    from mocap.models import BY_KEY
    from mocap.storage import sha256,atomic_json
    cfg=configuration();weight=BY_KEY['pear_geocalib']
    if sha256(weight.path)!=weight.expected_sha256:raise ValueError('GeoCalib checkpoint mismatch')
    code='''import sys,json,importlib.metadata as m
sys.path[:0]=[sys.argv[1],sys.argv[2]]
import torch,cv2
torch.set_num_threads(4)
from geocalib import GeoCalib
model=GeoCalib(sys.argv[3]).cuda().eval()
im=cv2.imread(sys.argv[4]);assert im is not None
x=torch.from_numpy(im[...,::-1].copy()).permute(2,0,1).float().cuda()/255
with torch.inference_mode():result=model.calibrate(x)
up=result['gravity'].vec3d
assert torch.isfinite(up).all()
torch.cuda.synchronize()
print(json.dumps(dict(packages={n:m.version(n) for n in ('kornia','kornia_rs')},up=up.cpu().tolist(),gpu=torch.cuda.get_device_name())))
'''
    result=subprocess.run([cfg['python'],'-I','-X','utf8','-c',code,str(ROOT),str(source),str(weight.path),str(a.image.resolve())],capture_output=True,text=True,encoding='utf-8',timeout=180)
    if result.returncode:raise RuntimeError(result.stderr[-6000:])
    checked=json.loads(result.stdout.strip().splitlines()[-1])
    files={p.relative_to(source).as_posix():sha256(p) for p in (source/'geocalib').rglob('*.py')}
    atomic_json(ROOT/'.setup/mamma-amd-camera.json',dict(backend='rocm',folder=str(source),files=files,**checked))
    print(json.dumps(checked,indent=2))

if __name__=='__main__':main()
