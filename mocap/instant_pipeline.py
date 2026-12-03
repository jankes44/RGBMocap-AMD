"""Isolated AMD InstantHMR reconstruction with native MHR result generations."""
import argparse,json,math,os,subprocess,time,uuid
from pathlib import Path
from .instant_result import FILES,RECEIPT
from .storage import atomic_json
from .result_artifacts import file_stat


def configuration():
    from .paths import ROOT,MODELS
    python=ROOT/'.venv-instanthmr-amd/Scripts/python.exe'
    if not python.is_file() or not (ROOT/'third_party/InstantHMR/instanthmr/inference.py').is_file():
        raise RuntimeError('Run Setup_InstantHMR_AMD.cmd with RGB MoCap closed to prepare InstantHMR.')
    for path in (MODELS/'instanthmr/instanthmr-medium-fit2.onnx',MODELS/'instanthmr/mhr-body.onnx',MODELS/'flowhmr/sam/assets/mhr_model.pt'):
        if not path.is_file():raise RuntimeError('Missing InstantHMR file: '+str(path))
    from .models import missing
    absent=missing('instanthmr_assets')
    if absent:raise RuntimeError('Prepare InstantHMR files in Model Manager: '+', '.join(m.name for m in absent))
    return python


def child(command,emit):
    from .paths import ROOT
    with subprocess.Popen(list(map(str,command)),cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                          text=True,encoding='utf-8',errors='replace',creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)) as process:
        for line in process.stdout:print(line,end='',flush=True)
        if process.wait():raise RuntimeError('InstantHMR subprocess failed; see Console')


def reconstruct(request,emit):
    from .paths import ROOT
    from .project_workspace import create,set_active,read,media_path
    from .video import probe,executable
    from .correction_settings import correction_options
    from .instant_geometry import publish
    from .instant_correct import run
    started=time.perf_counter();python=configuration()
    if request.stat().st_size>65536:raise ValueError('InstantHMR request too large')
    job=json.loads(request.read_text(encoding='utf-8'));root=Path(job['root']).resolve();video=Path(job['video']).resolve(strict=True)
    info=probe(video,include_seek_offset=True);seek_offset=info.pop('seek_offset');start=float(job['start']);end=float(job['end'])
    offset=0.
    if (root/'project.json').is_file():
        workspace=read(root)
        if media_path(root,workspace).resolve()==video:offset=float(workspace.get('time_offset',0.))
    length=round((end-start)*30)
    if not all(map(math.isfinite,(start,end,offset))) or not 0<=start-offset<end-offset<=info['duration']+.5 or not 4<=length<=1800:
        raise ValueError('Select 4–1800 frames within one fixed-camera video')
    end=min(end,offset+info['duration']);length=round((end-start)*30)
    parent=root/'instanthmr/results'
    if not parent.resolve().is_relative_to(root):raise ValueError('InstantHMR result folder leaves workspace')
    create(root,video,info,'instanthmr');project=parent/uuid.uuid4().hex;project.mkdir(parents=True)
    filters=f'trim=end={end-start:.9f},fps=30:start_time=0,pad=ceil(iw/2)*2:ceil(ih/2)*2'
    command=[executable('ffmpeg'),'-v','error','-nostdin','-ss',str(start-offset+seek_offset),'-i',str(video),'-map','0:v:0','-vf',filters,
             '-frames:v',str(length),'-c:v','libx264','-crf','18','-pix_fmt','yuv420p','-threads','2','-an',str(project/'input.mp4')]
    if job.get('interpolation'):
        from .rife_video import convert
        convert(video,project/'input.mp4',start-offset,length,layout='pad',emit=emit)
    else:child(command,emit)
    metadata=probe(project/'input.mp4')
    state=dict(version=1,source=info,start=start,end=end,fps=30,frames=length,width=metadata['width'],height=metadata['height'],camera='static',stages={},
               timeline=dict(start=start,step=1/30,frames=length),pipeline=dict(model='instanthmr',result='initial'),workspace_root='../../..',
               correction=correction_options(job.get('correction')))
    atomic_json(project/'project.json',state)
    child([ROOT/'.venv-amd/Scripts/python.exe','-X','utf8','-m','mocap.worker_progress','track','--project',project],emit)
    child([python,'-X','utf8','-m','mocap.instant_inference','--project',project],emit)
    publish(project,emit)
    atomic_json(project/RECEIPT,dict(version=1,skeleton='mhr-native127',frames=length,fps=30,
        units='metres',axes='y-up',identity='per-clip median shape/scale',model='medium-fit2',smoothing='symmetric Savitzky-Golay 9 frames, degree 2',outputs={name:file_stat(project/name) for name in FILES}))
    set_active(root,'instanthmr',project)
    if job.get('correct'):
        run(project,emit);state['pipeline']['result']='corrected_initial';atomic_json(project/'project.json',state)
    emit('instant_ready',root=str(root),project=str(project),result=state['pipeline']['result'])
    emit('complete',stage='instant_reconstruct',output=str(project),elapsed=time.perf_counter()-started)


def main(emit):
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['instant_reconstruct','instant_correct'])
    parser.add_argument('--project',type=Path);parser.add_argument('--request',type=Path);parser.add_argument('--result')
    args=parser.parse_args()
    if args.stage=='instant_reconstruct':reconstruct(args.request,emit)
    else:
        from .instant_correct import run
        run(args.project,emit)
        emit('instant_corrected',project=str(args.project));emit('complete',stage=args.stage)
    return 0
