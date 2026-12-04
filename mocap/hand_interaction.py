"""Bounded hand-surface contact correction after optional motion smoothing.

Depth ordering is inherited from body estimates over an overlap interval; this
is not an independent visual occlusion/depth estimator. Finger angles are fixed.
"""
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from .hand_placement import align
from .hand_wrists import PARENTS


def clearance(a,b,axis,radius):
 # axis points from near/first hand to farther/second.
 helper=np.array([1.,0,0]) if abs(axis[0])<.9 else np.array([0.,1,0])
 u=np.cross(axis,helper);u/=np.linalg.norm(u);v=np.cross(axis,u)
 basis=np.stack([u,v,axis],1);aa=a@basis;bb=b@basis
 dist,index=cKDTree(bb[:,:2]).query(aa[:,:2],k=8)
 nearby=dist<radius
 if not nearby.any():return 0.
 back=np.where(nearby,bb[index,2],np.inf).min(1)
 return max(0.,float(np.max(aa[:,2]-back))+.002)


def apply(project, params, fps):
    import torch
    from .storage import sha256
    from .hand_wrists import observations
    project=Path(project)
    _,valid,scores,sources=observations(project)
    record=json.loads((project/'hand_wrists.json').read_text(encoding='utf-8'))
    with np.load(project/record['file'],allow_pickle=False) as data:
        boxes=data['boxes'].copy()
    report=dict(code=sha256(Path(__file__)),placement_code=sha256(Path(__file__).with_name('hand_placement.py')),
        fingers_unchanged=True,order='after body and hand smoothing, before contacts',
        depth='temporally stable body-inferred ordering; sampled surface separation',frames_adjusted=0)
    n=len(params['body_pose'])
    if len(boxes)!=n or len(valid)!=n or not np.isfinite(boxes).all():
        raise ValueError('Hand interaction observations do not match motion.')
    overlap=np.prod(np.maximum(0,np.minimum(boxes[:,0,2:],boxes[:,1,2:])-np.maximum(boxes[:,0,:2],boxes[:,1,:2])),axis=1)
    area=np.prod(np.maximum(1,boxes[:,:,2:]-boxes[:,:,:2]),axis=-1).min(1)
    if n<3 or not np.any((overlap/area>.05)&valid.all(1)&(scores.min(1)>.4)):
        return params,report,sources
    import smplx
    from .mamma_body import body_path
    model=smplx.SMPLX(str(body_path(project)),use_pca=False).eval()
    def forward(p):
        count=len(p['body_pose']);z=torch.zeros(count,3)
        return model(**p,jaw_pose=z,leye_pose=z,reye_pose=z,expression=torch.zeros(count,10))
    with torch.no_grad():
        zero={k:v[:1].clone() for k,v in params.items()}
        for k in ('body_pose','global_orient','transl','left_hand_pose','right_hand_pose'):zero[k].zero_()
        rest=forward(zero);template=rest.vertices[0].numpy();restj=rest.joints[0].numpy()
        palm_ids=[]
        for side,sign in enumerate([1,-1]):
            wrist=20+side;distal=(template[:,0]-restj[wrist,0])*sign
            sel=np.flatnonzero((model.lbs_weights[:,wrist].numpy()>.65)&(distal>.02)&(distal<.085))
            if not len(sel):return params,report,sources
            palm_ids.append(sel[template[sel,1]<np.quantile(template[sel,1],.35)])
        skin=model.lbs_weights.numpy()
        hand_ids=[np.flatnonzero(skin[:,[20]+list(range(25,40))].sum(1)>.65),np.flatnonzero(skin[:,[21]+list(range(40,55))].sum(1)>.65)]
        # Retain hand geometry only, not a full body mesh for every frame.
        keep=np.unique(np.concatenate(hand_ids+palm_ids))
        ids=[np.searchsorted(keep,selection) for selection in hand_ids]
        palm_ids=[np.searchsorted(keep,selection) for selection in palm_ids]
        vertices=[];positions=[]
        for i in range(0,n,32):
            value=forward({k:v[i:i+32] for k,v in params.items()})
            vertices.append(value.vertices[:,keep].numpy());positions.append(value.joints[:,:22].numpy())
        vertices=np.concatenate(vertices);pos=np.concatenate(positions)
    local=R.from_rotvec(np.concatenate([params['global_orient'].numpy()[:,None],params['body_pose'].numpy().reshape(n,21,3)],1).reshape(-1,3)).as_matrix().reshape(n,22,3,3)
    world=local.copy()
    for j in range(1,22):world[:,j]=world[:,PARENTS[j]]@local[:,j]
    centers=np.stack([vertices[:,i].mean(1) for i in palm_ids],1)
    normals=world[:,20:22]@np.array([0.,-1.,0.]);long=world[:,20:22]@np.array([1.,0.,0.]);long[:,1]*=-1
    data=torch.load(project/'hmr4d_results.pt',map_location='cpu',weights_only=False,mmap=True)
    camera=R.from_rotvec(data['smpl_params_incam']['global_orient']).as_matrix()@R.from_rotvec(data['smpl_params_global']['global_orient']).as_matrix().swapaxes(-1,-2)
    delta=centers[:,1]-centers[:,0];gap=np.linalg.norm(delta,axis=1);speed=np.linalg.norm(np.gradient(gaussian_filter1d(delta,1.,axis=0),axis=0),axis=1)*fps
    contact=(np.sum(normals[:,0]*normals[:,1],1)<-.75)&(np.sum(long[:,0]*long[:,1],1)>.75)&(gap<.07)&(speed<.25)&valid.all(1)&(scores.min(1)>.4)
    edges=np.diff(np.r_[False,contact,False].astype(int))
    for start,stop in zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1)):
     if stop-start<max(3,round(fps/6)):contact[start:stop]=False
    weight=gaussian_filter1d(contact.astype(float),max(.5,fps*.04),mode='nearest')
    wrists=world[:,20:22].copy();targets=pos[:,20:22].copy();flip=np.diag([-1.,-1.,1.])
    for i in np.flatnonzero(weight>1e-4):
     half=R.from_matrix(world[i,20].T@(world[i,21]@flip)).as_rotvec()*.5
     common=world[i,20]@R.from_rotvec(half).as_matrix();desired=[common,common@flip];normal=common@np.array([0.,-1.,0.]);middle=centers[i].mean(0)
     for side in range(2):
      base=world[i,20+side];wrists[i,side]=base@R.from_rotvec(R.from_matrix(base.T@desired[side]).as_rotvec()*weight[i]).as_matrix()
      center_target=(1-weight[i])*centers[i,side]+weight[i]*(middle+(side-.5)*.002*normal)
      local=base.T@(centers[i,side]-pos[i,20+side]);targets[i,side]=center_target-wrists[i,side]@local
    # Geometric separation measured only where projected samples overlap.
    overlap=np.prod(np.maximum(0,np.minimum(boxes[:,0,2:],boxes[:,1,2:])-np.maximum(boxes[:,0,:2],boxes[:,1,:2])),axis=1)
    area=np.prod(np.maximum(1,boxes[:,:,2:]-boxes[:,:,:2]),axis=-1).min(1)
    active=(overlap/area>.05)&valid.all(1)&(scores.min(1)>.4)
    order=np.ones(n);depth=np.einsum('nij,nj->ni',camera,delta)[:,2]
    edges=np.diff(np.r_[False,active,False].astype(int))
    for start,stop in zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1)):
     order[start:stop]=1 if np.median(depth[max(0,start-3):min(n,stop+3)])>=0 else -1
    separation=np.zeros((n,3));rawgap=np.zeros(n)
    for i in np.flatnonzero(active|(weight>.01)):
     points=[(vertices[i,ids[s]]-pos[i,20+s])@(wrists[i,s]@world[i,20+s].T).T+targets[i,s] for s in range(2)]
     if weight[i]>.5:
      # Use the actual palm contact patch. A thumb or fingertip protruding
      # into the other hand must not push the entire pair of palms apart.
      points=[(vertices[i,palm_ids[s]]-pos[i,20+s])@(wrists[i,s]@world[i,20+s].T).T+targets[i,s] for s in range(2)]
      axis=wrists[i,0]@np.array([0.,-1.,0.]);amount=clearance(points[0],points[1],axis,.004)
     else:
      axis=camera[i].T@np.array([0.,0.,order[i]]);amount=clearance(points[0],points[1],axis,.004)
     amount=min(amount,.06);rawgap[i]=amount;separation[i]=axis*amount
    separation=gaussian_filter1d(separation,max(.5,fps/30),axis=0,mode='nearest')
    # Preserve at least the required correction in stable contact frames.
    for i in np.flatnonzero(weight>.95):
     axis=wrists[i,0]@np.array([0.,-1.,0.]);separation[i]+=axis*max(0.,rawgap[i]-separation[i]@axis)
    targets[:,0]-=separation*.5;targets[:,1]+=separation*.5
    local=R.from_rotvec(np.concatenate([params['global_orient'].numpy()[:,None],params['body_pose'].numpy().reshape(n,21,3)],1).reshape(-1,3)).as_matrix().reshape(n,22,3,3);output=local.copy()
    for i in range(n):
     for side in range(2):
      s,e,w=16+side,18+side,20+side;shoulder,elbow,wrist=pos[i,[s,e,w]];target=targets[i,side];axis=target-shoulder;dist=np.linalg.norm(axis);axis/=max(dist,1e-9);upper=np.linalg.norm(elbow-shoulder);lower=np.linalg.norm(wrist-elbow);dist=np.clip(dist,abs(upper-lower)+.005,upper+lower-.005);target=shoulder+axis*dist
      along=(upper*upper-lower*lower+dist*dist)/(2*dist);pole=elbow-shoulder;pole-=axis*(pole@axis);pole/=max(np.linalg.norm(pole),1e-9);ne=shoulder+axis*along+pole*np.sqrt(max(0,upper*upper-along*along));sw=align(elbow-shoulder,ne-shoulder)@world[i,s];ew=align(wrist-elbow,target-ne)@world[i,e]
      output[i,s]=world[i,PARENTS[s]].T@sw;output[i,e]=sw.T@ew;output[i,w]=ew.T@wrists[i,side]
    out=dict(params);out['body_pose']=params['body_pose'].clone();angles=R.from_matrix(output[:,16:22].reshape(-1,3,3)).as_rotvec().reshape(n,18);out['body_pose'][:,45:]=torch.from_numpy(angles).to(out['body_pose'])
    unchanged=(weight<1e-4)&(np.linalg.norm(separation,axis=1)<1e-7);out['body_pose'][unchanged]=params['body_pose'][unchanged]

    report.update(frames_adjusted=int((~unchanged).sum()),palm_contact_frames=int(contact.sum()),
        max_separation_m=float(np.linalg.norm(separation,axis=1).max()),
        max_wrist_shift_m=float(np.linalg.norm(targets-pos[:,20:22],axis=-1).max()))
    return out,report,sources
