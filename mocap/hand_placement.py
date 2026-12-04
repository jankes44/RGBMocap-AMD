"""Conservative image-guided arm placement when two detected hands overlap.

Uses body-inferred depth; no monocular depth accuracy claim. Keeps hand world
orientation, fingers, torso and legs unchanged. Only shoulder/elbow local angles
are adjusted by fixed-length two-bone IK.
"""
import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.ndimage import gaussian_filter1d
from .hand_wrists import PARENTS


def align(a,b):
    a=a/max(np.linalg.norm(a),1e-9);b=b/max(np.linalg.norm(b),1e-9)
    cross=np.cross(a,b);dot=np.clip(a@b,-1,1)
    if np.linalg.norm(cross)<1e-8:return np.eye(3)
    return R.from_rotvec(cross/np.linalg.norm(cross)*np.arccos(dot)).as_matrix()


def refine(params,model,camera,incam_trans,K,uv,boxes,valid,scores,fps):
    import torch
    n=len(uv)
    overlap=np.prod(np.maximum(0,np.minimum(boxes[:,0,2:],boxes[:,1,2:])-np.maximum(boxes[:,0,:2],boxes[:,1,:2])),axis=1)
    area=np.prod(np.maximum(1,boxes[:,:,2:]-boxes[:,:,:2]),axis=-1).min(1)
    if not np.any((overlap/area>.05)&valid.all(1)&(scores.min(1)>.4)):
        return params,dict(max_camera_adjustment_m=0.,frames_adjusted=0,depth='retained GVHMR; image-guided XY only')
    def forward(p):
        batch=len(p['body_pose']);zeros=torch.zeros(batch,3)
        return model(**p,jaw_pose=zeros,leye_pose=zeros,reye_pose=zeros,expression=torch.zeros(batch,10))
    with torch.no_grad():
        positions=np.concatenate([forward({k:v[i:i+32] for k,v in params.items()}).joints[:,:22].numpy() for i in range(0,n,32)])
        zero={k:v[:1].clone() for k,v in params.items()};zero['transl'].zero_();zero['global_orient'].zero_()
        pelvis=forward(zero).joints[0,0].numpy()
    body=params['body_pose'].numpy().reshape(n,21,3)
    local=R.from_rotvec(np.concatenate([params['global_orient'].numpy()[:,None],body],1).reshape(-1,3)).as_matrix().reshape(n,22,3,3)
    world=local.copy()
    for j in range(1,22):world[:,j]=world[:,PARENTS[j]]@local[:,j]
    camera_points=np.einsum('nij,nkj->nki',camera,positions-positions[:,0,None])+pelvis+incam_trans[:,None]
    overlap=np.prod(np.maximum(0,np.minimum(boxes[:,0,2:],boxes[:,1,2:])-np.maximum(boxes[:,0,:2],boxes[:,1,:2])),axis=1)
    area=np.prod(np.maximum(1,boxes[:,:,2:]-boxes[:,:,:2]),axis=-1).min(1)
    weight=np.clip((overlap/area-.05)/.25,0,1)*np.clip((scores.min(1)-.4)/.25,0,1)*valid.all(1)
    sigma=max(.5,fps*.06);weight=gaussian_filter1d(weight,sigma,mode='nearest')
    deltas=np.zeros((n,2,3))
    for side in range(2):
        point=camera_points[:,20+side];target=point.copy()
        target[:,:2]=(uv[:,side]-K[:2,2])*point[:,2,None]/np.array([K[0,0],K[1,1]])
        delta=target-point;length=np.linalg.norm(delta,axis=1)
        delta*=np.minimum(1,.15/np.maximum(length,1e-9))[:,None]
        # Smooth the correction, not the source animation. Missing hand estimates
        # never enter the solve; taper support at overlap boundaries.
        delta*=valid[:,side,None]
        deltas[:,side]=gaussian_filter1d(delta*weight[:,None],sigma,axis=0,mode='nearest')
    output=local.copy()
    for i in range(n):
        for side in range(2):
            if np.linalg.norm(deltas[i,side])<1e-7:continue
            s,e,w=16+side,18+side,20+side
            shoulder,elbow,wrist=positions[i,[s,e,w]]
            target=wrist+camera[i].T@deltas[i,side]
            axis=target-shoulder;dist=np.linalg.norm(axis);axis/=max(dist,1e-9)
            upper=np.linalg.norm(elbow-shoulder);lower=np.linalg.norm(wrist-elbow)
            dist=np.clip(dist,abs(upper-lower)+.005,upper+lower-.005);target=shoulder+axis*dist
            along=(upper*upper-lower*lower+dist*dist)/(2*dist)
            pole=elbow-shoulder;pole-=axis*(pole@axis);pole/=max(np.linalg.norm(pole),1e-9)
            new_elbow=shoulder+axis*along+pole*np.sqrt(max(0,upper*upper-along*along))
            shoulder_world=align(elbow-shoulder,new_elbow-shoulder)@world[i,s]
            elbow_world=align(wrist-elbow,target-new_elbow)@world[i,e]
            output[i,s]=world[i,PARENTS[s]].T@shoulder_world
            output[i,e]=shoulder_world.T@elbow_world
            output[i,w]=elbow_world.T@world[i,w]
    result=dict(params);result['body_pose']=torch.from_numpy(R.from_matrix(output[:,1:].reshape(-1,3,3)).as_rotvec().reshape(n,63).astype(body.dtype))
    unchanged=np.linalg.norm(deltas,axis=-1).max(1)<1e-7
    result['body_pose'][unchanged]=params['body_pose'][unchanged]
    # Avoid numerical rewrites of unrelated joints.
    keep=[j for j in range(21) if j not in (15,16,17,18,19,20)]
    result['body_pose'].reshape(n,21,3)[:,keep]=params['body_pose'].reshape(n,21,3)[:,keep]
    return result,dict(max_camera_adjustment_m=float(np.linalg.norm(deltas,axis=-1).max()),frames_adjusted=int((np.linalg.norm(deltas,axis=-1).max(1)>1e-5).sum()),depth='retained GVHMR; image-guided XY only')

