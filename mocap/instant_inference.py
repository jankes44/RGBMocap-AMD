"""DirectML-only subprocess. PyTorch stays outside this environment."""
import argparse,json,time
from pathlib import Path
import numpy as np
import cv2
from tools.instanthmr_amd import AMDInstantHMR
from instanthmr.smoothing import PoseFilter


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--project',type=Path,required=True)
    project=parser.parse_args().project
    root=Path(__file__).resolve().parents[1]
    model=AMDInstantHMR(root/'models/instanthmr/instanthmr-medium-fit2.onnx',pose_filter=PoseFilter('one-euro'))
    boxes=np.load(project/'tracking.npz')['boxes'];cap=cv2.VideoCapture(str(project/'input.mp4'))
    params=[];shapes=[];translations=[];points=[]
    try:
        for i,box in enumerate(boxes):
            ok,image=cap.read()
            if not ok:raise ValueError(f'Cannot decode frame {i}')
            result=model.predict(cv2.cvtColor(image,cv2.COLOR_BGR2RGB),[box],timestamp=i/30)[0]
            values=(result.mhr_params,result.shape_params,result.cam_trans,result.joints_2d)
            if any(not np.isfinite(value).all() for value in values):raise ValueError(f'Non-finite InstantHMR output at frame {i}')
            for dest,value in zip((params,shapes,translations,points),values):dest.append(value)
            if i%10==0 or i==len(boxes)-1:
                print('@@MOCAP@@'+json.dumps(dict(type='progress',stage='instant_reconstruct',current=i+1,total=len(boxes),message='InstantHMR AMD inference')),flush=True)
    finally:cap.release()
    np.savez(project/'motion.npz',mhr_params=params,shape_params=shapes,cam_trans=translations,joints_2d=points,faces=model.faces,fps=30)


if __name__=='__main__':main()
