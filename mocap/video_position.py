"""Fit root translation to image observations under an explicitly fixed camera.

No endpoint constraint, velocity cancellation or fixed actor position is used.
Only translation changes; orientation, body pose, fingers and shape are retained.
"""
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

JOINTS = [16,17,18,19,20,21,1,2,4,5,7,8]


def fit_translation(relative, observations, k):
    """Robust perspective translation, using confidence-weighted body joints."""
    relative=np.asarray(relative,float);obs=np.asarray(observations,float)
    valid=np.isfinite(obs).all(1)&(obs[:,2]>.5)&np.isfinite(relative).all(1)
    # Torso plus legs must constrain scale; do not infer depth from cropped arms.
    if valid.sum()<6 or valid[[0,1,6,7]].sum()<3 or valid[8:].sum()<2:
        return None,None
    v=relative[valid];points=obs[valid,:2]
    xy=(points-k[:2,2])/k[[0,1],[0,1]];x,y=xy.T
    a=np.stack([np.c_[np.ones(len(v)),np.zeros(len(v)),-x],
                np.c_[np.zeros(len(v)),np.ones(len(v)),-y]],axis=1).reshape(-1,3)
    b=np.stack([x*v[:,2]-v[:,0],y*v[:,2]-v[:,1]],axis=1).reshape(-1)
    weights=np.repeat(obs[valid,2].clip(0,1)**2,2)
    if np.linalg.cond(a)>1e4:return None,None
    robust=weights.copy()
    for _ in range(5):
        q=np.linalg.lstsq(a*np.sqrt(robust[:,None]),b*np.sqrt(robust),rcond=None)[0]
        camera=v+q
        if not np.isfinite(q).all() or camera[:,2].min()<.15:return None,None
        pixels=camera@k.T;pixels=pixels[:,:2]/pixels[:,2:]
        error=np.linalg.norm(pixels-points,axis=1)
        threshold=max(3.,np.ptp(points[:,1])*.025)
        robust=weights*np.repeat(np.minimum(1,threshold/np.maximum(error,1e-8)),2)
    residual=float(np.median(error))
    if residual>max(8.,np.ptp(points[:,1])*.08):return None,residual
    return q,residual


def relative_joints(params, body):
    """SMPL-X body FK, independent of finger coefficients and mesh allocation."""
    body=getattr(body,'bm',body)
    beta=params['betas'].detach().cpu().numpy()
    reg=body.J_regressor.detach().cpu().numpy()[:22]
    template=reg@body.v_template.detach().cpu().numpy()
    directions=np.einsum('jv,vck->jck',reg,body.shapedirs.detach().cpu().numpy()[:,:,:beta.shape[1]])
    rest=template[None]+np.einsum('nk,jck->njc',beta,directions)
    n=len(params['body_pose'])
    if len(rest)==1:rest=np.broadcast_to(rest,(n,22,3)).copy()
    local=np.concatenate([params['global_orient'].detach().cpu().numpy()[:,None],
        params['body_pose'].detach().cpu().numpy().reshape(n,21,3)],axis=1)
    rotations=Rotation.from_rotvec(local.reshape(-1,3)).as_matrix().reshape(n,22,3,3)
    joints=rest.copy();parents=body.parents.detach().cpu().numpy()
    for j in range(1,22):
        parent=parents[j]
        joints[:,j]=joints[:,parent]+np.einsum('nij,nj->ni',rotations[:,parent],rest[:,j]-rest[:,parent])
        rotations[:,j]=rotations[:,parent]@rotations[:,j]
    return joints,rest[0,0]


def apply(project,params,body,fps,mode='auto'):
    import torch
    from .storage import sha256
    from .result_artifacts import file_stat
    from .scene_camera import paired_camera
    from .gvhmr_camera import validate_saved
    project=Path(project)
    if mode not in ('auto','stationary','moving'):raise ValueError('Unknown Video Position camera mode')
    report=dict(code=sha256(Path(__file__)),camera_mode=mode,applied=False,
        method='Robust body reprojection with fixed camera; translation only',
        fingers_unchanged=True,order='after smoothing, before drift and contacts')
    sources={}
    if mode=='moving':
        report['reason']='Video Position disabled for a moving camera'
        return params,report,sources
    state=json.loads((project/'project.json').read_text(encoding='utf-8'))
    if state.get('pipeline',{}).get('model') not in ('gvhmr','gvhmr_fp32'):
        raise ValueError('Video Position currently supports GVHMR only')
    if mode=='auto':
        path=project/'gvhmr_camera.json'
        if not path.is_file():
            report['reason']='Stationary camera not verified. Reconstruct 3D or select Stationary camera.'
            return params,report,sources
        policy=json.loads(path.read_text(encoding='utf-8'));validate_saved(project,policy)
        sources[path.name]=file_stat(path)
        sources[policy['rotations_file']]=file_stat(project/policy['rotations_file'])
        if not policy['static']:
            report['reason']='Background tracking did not verify a stationary camera'
            return params,report,sources
    for name in ('hmr4d_results.pt','gvhmr_keypoints.pt','tracking.npz'):
        sources[name]=file_stat(project/name)
    motion=torch.load(project/'hmr4d_results.pt',map_location='cpu',weights_only=False,mmap=True)
    world,incam=motion['smpl_params_global'],motion['smpl_params_incam']
    joints,pelvis=relative_joints(params,body)
    camera=paired_camera(Rotation.from_rotvec(world['global_orient'][0].numpy()).as_matrix(),
        Rotation.from_rotvec(incam['global_orient'][0].numpy()).as_matrix(),
        world['transl'][0].numpy(),incam['transl'][0].numpy(),pelvis)
    r,t=camera[:3,:3],camera[:3,3]
    obs=torch.load(project/'gvhmr_keypoints.pt',map_location='cpu',weights_only=False).numpy()[:,5:17]
    with np.load(project/'tracking.npz',allow_pickle=False) as tracking:k=tracking['K'].astype(float)
    n=len(joints)
    if obs.shape!=(n,12,3):raise ValueError('Video observations do not match motion')
    local=joints[:,JOINTS]@r.T
    fitted=np.full((n,3),np.nan);residuals=[]
    for i in range(n):
        q,error=fit_translation(local[i],obs[i],k)
        if q is not None:
            fitted[i]=(q-t)@r
            residuals.append(error)
    valid=np.isfinite(fitted).all(1)
    report.update(valid_frames=int(valid.sum()),frames=n)
    runs=np.diff(np.r_[False,~valid,False].astype(int));starts=np.flatnonzero(runs==1);ends=np.flatnonzero(runs==-1)
    if valid.mean()<.8 or (len(starts) and (ends-starts).max()>max(1,round(fps*.25))):
        report['reason']='Insufficient reliable full-body observations; original translation retained'
        return params,report,sources
    for axis in range(3):fitted[:,axis]=np.interp(np.arange(n),np.flatnonzero(valid),fitted[valid,axis])
    fitted=gaussian_filter1d(fitted,max(.5,float(fps)*.08),axis=0,mode='nearest')
    output=dict(params);output['transl']=torch.from_numpy(fitted).to(params['transl'])
    report.update(applied=True,reason='Fitted to image observations; genuine travel retained',
        residual_median_px=float(np.median(residuals)),world_to_camera=camera.tolist(),
        smooth_seconds=.08,range_xyz_m=np.ptp(fitted,axis=0).tolist(),
        net_xyz_m=(fitted[-1]-fitted[0]).tolist())
    if any(file_stat(project/name)!=stamp for name,stamp in sources.items()):
        raise ValueError('Video position inputs changed; Apply Correction again')
    return output,report,sources
