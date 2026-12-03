import os,sys,time,json,subprocess,shutil
from pathlib import Path
root=Path(__file__).resolve().parents[1]
import argparse
parser=argparse.ArgumentParser(description='Experimental AMD InstantHMR native MHR benchmark')
parser.add_argument('video', type=Path)
parser.add_argument('project', type=Path, help='New output directory; existing directories are refused')
parser.add_argument('--track-worker', action='store_true', help=argparse.SUPPRESS)
args=parser.parse_args()
project=args.project.resolve()
if args.track_worker:
 sys.path.insert(0,str(root))
 import torch
 torch.set_num_threads(6)
 from mocap.amd_attention import configure_worker
 configure_worker(torch)
 from mocap.engines import track
 track(project,lambda *a,**k:print(k,flush=True))
else:
 import numpy as np,cv2
 from instanthmr_amd import AMDInstantHMR
 from instanthmr.smoothing import PoseFilter
 assert not project.exists()
 start=time.perf_counter();project.mkdir()
 shutil.copy2(args.video.resolve(),project/'input.mp4')
 env=os.environ.copy();env.update(RGB_MOCAP_BACKEND='rocm',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
 t=time.perf_counter()
 subprocess.run([str(root/'.venv-amd/Scripts/python.exe'),'-X','utf8',str(Path(__file__)), str(args.video.resolve()), str(project), '--track-worker'],cwd=root,env=env,check=True)
 track_seconds=time.perf_counter()-t
 t=time.perf_counter();model=AMDInstantHMR(root/'models/instanthmr/instanthmr-medium-fit1.onnx',pose_filter=PoseFilter('one-euro'))
 load_seconds=time.perf_counter()-t
 boxes=np.load(project/'tracking.npz')['boxes'];n=len(boxes)
 cap=cv2.VideoCapture(str(project/'input.mp4'));fps=cap.get(cv2.CAP_PROP_FPS)
 vertices=np.lib.format.open_memmap(project/'vertices-camera.npy',mode='w+',dtype='float32',shape=(n,18439,3))
 joints=[];params=[];shapes=[];translations=[];points=[];times=[]
 t=time.perf_counter()
 for i,box in enumerate(boxes):
  ok,frame=cap.read();assert ok,i
  ti=time.perf_counter();p=model.predict(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB),[box],timestamp=i/fps)[0];times.append(time.perf_counter()-ti)
  for value in [p.vertices_cam,p.joints_3d_cam,p.mhr_params,p.shape_params]:assert np.isfinite(value).all(),i
  vertices[i]=p.vertices_cam;joints.append(p.joints_3d_cam);params.append(p.mhr_params);shapes.append(p.shape_params);translations.append(p.cam_trans);points.append(p.joints_2d)
  if i%50==0:print('InstantHMR',i,n,flush=True)
 cap.release();vertices.flush()
 np.savez(project/'motion.npz',joints=joints,mhr_params=params,shape_params=shapes,cam_trans=translations,joints_2d=points,faces=model.faces,fps=fps,focal=p.focal_length)
 infer_seconds=time.perf_counter()-t
 receipt=dict(frames=n,fps=fps,wall_seconds=time.perf_counter()-start,tracking_seconds=track_seconds,load_seconds=load_seconds,inference_decode_save_seconds=infer_seconds,predict_seconds=sum(times),mean_predict_seconds=float(np.mean(times)),finite=True,model='instanthmr-medium-fit1.onnx',backend='DirectML',pose_filter='one-euro',fresh_tracking=True,correction=False,fbx=False,preview=False,input=str(args.video.resolve()),coordinate_system='camera x-right y-down z-forward metres')
 (project/'benchmark.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8');print(json.dumps(receipt),flush=True)
