"""Optional, isolated DirectML setup using pinned source, wheels and models."""
import json,os,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.pinned_download import download,digest
from tools.session_lock import app_lock
from mocap.storage import atomic_json
PIN='6b187eada5cf1deac6a2eaa1a85edcad7bfba660'


def run(args):
    subprocess.run(list(map(str,args)),cwd=ROOT,check=True)


def install():
    lock=json.loads((ROOT/'installer/instant-amd-runtime-lock.json').read_text())
    bootstrap=json.loads((ROOT/'installer/runtime-lock.json').read_text())
    candidates=[ROOT/'.setup/amd/bootstrap-git/uv.exe',ROOT/'work/clean install/.setup/amd/bootstrap-git/uv.exe']
    uv=next((p for p in candidates if p.is_file() and digest(p)==bootstrap['uv_sha256']),None)
    if uv is None:raise RuntimeError('Run Setup_AMD.cmd first to prepare the verified bootstrap.')
    source=ROOT/'third_party/InstantHMR'
    if not source.exists():
        run(['git','clone','--no-checkout','https://github.com/Naturalpad-studio/InstantHMR.git',source])
        run(['git','-C',source,'checkout','--detach',PIN])
    revision=subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD'],text=True).strip()
    dirty=subprocess.check_output(['git','-C',str(source),'status','--porcelain','--untracked-files=no'],text=True).strip()
    if revision!=PIN or dirty:raise RuntimeError('InstantHMR source differs from the supported revision. Existing files were preserved.')
    python=ROOT/'.venv-instanthmr-amd/Scripts/python.exe'
    if not python.is_file():run([uv,'venv',python.parents[1],'--python',sys.executable,'--no-config'])
    cache=ROOT/'.setup/instanthmr/downloads'
    wheels=[download(cache,p['name'],dict(url=p['url'],bytes=p['size'],sha256=p['sha256']),filename=p['filename']) for p in lock['packages']]
    run([uv,'pip','install','--python',python,'--no-config','--no-deps',*wheels])
    models=json.loads((ROOT/'installer/instanthmr-trial-models.json').read_text())
    for spec in models['files']:
        if spec['filename']=='instanthmr-medium.onnx':continue
        file=download(ROOT/'models/instanthmr',spec['filename'],dict(spec,url=f"https://huggingface.co/{models['repo']}/resolve/{models['revision']}/{spec['filename']}"),filename=spec['filename'])
        stat=file.stat();atomic_json(file.with_suffix(file.suffix+'.receipt.json'),dict(stat=[stat.st_size,stat.st_mtime_ns],sha256=spec['sha256']))
    run([python,'-X','utf8','-c',"import numpy as np; from tools.instanthmr_amd import AMDInstantHMR; from pathlib import Path; m=AMDInstantHMR(Path('models/instanthmr/instanthmr-medium-fit2.onnx')); p=m.predict(np.zeros((720,1280,3),np.uint8),[[300,50,900,700]])[0]; assert np.isfinite(p.vertices_cam).all(); print('DirectML native body smoke passed:',m.provider)"])
    atomic_json(ROOT/'.setup/instanthmr/installed.json',dict(version=1,source=PIN,lock=digest(ROOT/'installer/instant-amd-runtime-lock.json')))
    from mocap.models import BY_KEY,ready
    print('InstantHMR AMD runtime ready. Start RGBMoCapAMD-GUI.cmd.')
    if not ready(BY_KEY['flow_mhr']):print('Import the registered MHR body asset through Model Manager before reconstruction.')


if __name__=='__main__':
    with app_lock(ROOT):install()
