"""Native MHR kinematics and skinning; never interpreted as an SMPL rig."""
from pathlib import Path
import sys

BODY = ('root','l_upleg','r_upleg','c_spine0','l_lowleg','r_lowleg','c_spine1',
        'l_foot','r_foot','c_spine3','l_ball','r_ball','c_neck','l_clavicle',
        'r_clavicle','c_head','l_uparm','r_uparm','l_lowarm','r_lowarm','l_wrist','r_wrist')


def engine():
    import torch
    from .paths import ROOT, MODELS
    source = ROOT/'third_party/InstantHMR'
    if str(source) not in sys.path:sys.path.insert(0,str(source))
    from training.mhr_body import MHRBody
    rig_path = MODELS/'flowhmr/sam/assets/mhr_model.pt'
    body = MHRBody.from_rig(rig_path).eval()
    native = torch.jit.load(str(rig_path),map_location='cpu').character_torch.skeleton
    return body, list(native.joint_names), native.joint_parents.numpy().astype('int32')


def frames_from_state(state, translation):
    import numpy as np
    from scipy.spatial.transform import Rotation
    n,j,_=state.shape
    frames=np.broadcast_to(np.eye(4,dtype=np.float32),(n,j,4,4)).copy()
    frames[:,:,:3,:3]=Rotation.from_quat(state[:,:,3:7].reshape(-1,4)).as_matrix().reshape(n,j,3,3)
    frames[:,:,:3,3]=state[:,:,:3]*.01+translation[:,None,:]
    return frames


def publish(project, emit):
    import numpy as np
    import torch
    from .instant_result import ASSET, POSE, MESH, PARAMETERS
    torch.set_num_threads(6)
    body,names,parents=engine()
    with np.load(project/'motion.npz',allow_pickle=False) as data:
        params=data['mhr_params'].copy();shape=data['shape_params'].copy()
        translation=data['cam_trans']*np.array([1.,-1.,-1.],np.float32)
        faces=data['faces']
    # Offline, symmetric smoothing keeps the native mesh and rig consistent.
    from scipy.signal import savgol_filter
    window=min(9,len(params) if len(params)%2 else len(params)-1)
    if window>=5:
        params[:,3:130]=savgol_filter(np.unwrap(params[:,3:130],axis=0),window,2,axis=0)
        translation=savgol_filter(translation,window,2,axis=0).astype('float32')
    # One actor has one identity: suppress framewise size/shape breathing.
    params[:,130:]=np.median(params[:,130:],axis=0)
    shape[:]=np.median(shape,axis=0)
    n=len(params)
    neutral=params[:1].copy();neutral[:,:130]=0
    with torch.inference_mode():
        rest_state=body.skeleton(torch.from_numpy(neutral))
        rest=frames_from_state(rest_state.numpy(),np.zeros((1,3),np.float32))[0]
        neutral_mesh=body.skin(rest_state,torch.from_numpy(shape[:1]))[0].numpy()*.01
    offset=-float(neutral_mesh[:,1].min());rest[:,1,3]+=offset
    ends=np.tile([0.,.02,0.],(len(names),1)).astype('float32')
    for j,parent in enumerate(parents):
        if parent>=0:ends[j]=.35*(rest[j,:3,3]-rest[parent,:3,3])
    np.savez(project/ASSET,names=names,parents=parents,rest=rest,faces=faces,ends=ends)
    pose=np.lib.format.open_memmap(project/POSE,'w+',dtype='float32',shape=(n,127,4,4))
    mesh=np.lib.format.open_memmap(project/MESH,'w+',dtype='float32',shape=(n,18439,3))
    states=[];lowest=[]
    try:
        with torch.inference_mode():
            for first in range(0,n,8):
                stop=min(first+8,n)
                state=body.skeleton(torch.from_numpy(params[first:stop]))
                vertices=body.skin(state,torch.from_numpy(shape[first:stop])).numpy()*.01+translation[first:stop,None,:]
                frames=frames_from_state(state.numpy(),translation[first:stop])
                if not np.isfinite(vertices).all() or not np.isfinite(frames).all():raise ValueError('Non-finite MHR geometry')
                pose[first:stop]=frames;mesh[first:stop]=vertices
                lowest.extend(vertices[:,:,1].min(1));states.append(state.numpy())
                emit('progress',stage='instant_reconstruct',current=stop,total=n,message='Preparing native MHR bones and mesh')
        floor_offset=-float(np.percentile(lowest,5))
        pose[:,:,1,3]+=floor_offset
        for first in range(0,n,8):mesh[first:first+8,:,1]+=floor_offset
        translation[:,1]+=floor_offset
        np.savez(project/PARAMETERS,mhr_params=params,shape_params=shape,translation=translation,
                 states=np.concatenate(states),neutral=neutral,vertical_offset=floor_offset)
    finally:
        pose.flush();mesh.flush();pose._mmap.close();mesh._mmap.close()
