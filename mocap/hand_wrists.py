"""Transfer camera-space HaMeR wrist rotations onto a body without changing fingers."""
import numpy as np
from scipy.spatial.transform import Rotation

PARENTS = (-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19)
POLICY = 'hamer-camera-wrists-placement-v3'


def save_observations(project, rotations, valid, confidence, image_wrists=None, boxes=None):
    import os, uuid
    from pathlib import Path
    from .storage import atomic_json, sha256
    from .result_artifacts import file_stat
    project = Path(project)
    name = 'hand-wrists-' + uuid.uuid4().hex[:12] + '.npz'
    temporary = project / (name + '.partial.npz')
    extra={} if image_wrists is None else dict(image_wrists=image_wrists,boxes=boxes)
    np.savez(temporary, rotations=rotations, valid=valid, confidence=confidence,**extra)
    os.replace(temporary, project / name)
    atomic_json(project / 'hand_wrists.json', dict(file=name, sha256=sha256(project/name),
        inputs={k:file_stat(project/k) for k in ('input.mp4','tracking.npz','gvhmr_keypoints.pt','camera.pt')},
        extractor=sha256(Path(__file__).with_name('handflow_engine.py'))))


def observations(project):
    import json
    from pathlib import Path
    from .storage import sha256
    from .result_artifacts import file_stat
    project = Path(project)
    try:
        record = json.loads((project/'hand_wrists.json').read_text(encoding='utf-8'))
        name = record['file']
        if Path(name).name != name or not name.startswith('hand-wrists-'):
            raise ValueError('Invalid wrist observation filename.')
        if (record['extractor'] != sha256(Path(__file__).with_name('handflow_engine.py'))
                or any(file_stat(project/k) != v for k,v in record['inputs'].items())
                or sha256(project/name) != record['sha256']):
            raise ValueError('Stale wrist observations.')
        with np.load(project/name, allow_pickle=False) as data:
            observed,valid,confidence = data['rotations'],data['valid'],data['confidence']
    except (OSError, KeyError, ValueError) as error:
        raise ValueError('Hand-tracked wrists need updated observations. Enable HandFlow and run Reconstruct 3D again.') from error
    sources = {k:file_stat(project/k) for k in ('hand_wrists.json',name)}
    return observed,valid,confidence,sources


def apply(project, params, fps, model=None):
    import torch
    from pathlib import Path
    from .storage import sha256
    project=Path(project)
    observed,valid,confidence,sources=observations(project)
    original = torch.load(project/'hmr4d_results.pt',map_location='cpu',weights_only=False,mmap=True)
    world = Rotation.from_rotvec(original['smpl_params_global']['global_orient'].numpy()).as_matrix()
    camera = Rotation.from_rotvec(original['smpl_params_incam']['global_orient'].numpy()).as_matrix()
    output = refine(params,camera @ world.swapaxes(-1,-2),observed,valid,confidence,fps)
    record=__import__('json').loads((project/'hand_wrists.json').read_text(encoding='utf-8'))
    with np.load(project/record['file']) as data:
        if 'image_wrists' not in data:raise ValueError('Run Reconstruct 3D to update hand placement observations.')
        uv,boxes=data['image_wrists'],data['boxes']
    from .hand_placement import refine as place_hands
    if model is None:
        import smplx
        from .models import BY_KEY
        model=smplx.SMPLX(str(BY_KEY['smplx'].path),use_pca=False).eval()
    K=torch.load(project/'camera.pt',map_location='cpu',weights_only=False)['K'].numpy()
    if K.ndim==3:K=K[0]
    output,placement=place_hands(output,model,camera@world.swapaxes(-1,-2),original['smpl_params_incam']['transl'].numpy(),K,uv,boxes,valid,confidence,fps)
    return output, sources, dict(policy=POLICY,code=sha256(Path(__file__)),fingers_unchanged=True,placement=placement,
        order='HandFlow merge, before body smoothing and contact correction',detection_coverage=valid.mean(0).tolist())


def refine(params, world_to_camera, observed, valid, confidence, fps):
    """Change only the two local wrists, rejecting unsupported rotation flips.

    Inputs are already mirrored into physical left/right coordinates. HaMeR's
    MANO rest axes match SMPL-X's hands. Camera rotation is applied once, before
    undoing the selected body's forearm rotation (not the original body's).
    """
    import torch
    n = len(params['body_pose'])
    observed = np.asarray(observed, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    confidence = np.asarray(confidence, dtype=np.float64)
    camera = np.asarray(world_to_camera, dtype=np.float64)
    if (observed.shape != (n, 2, 3, 3) or valid.shape != (n, 2)
            or confidence.shape != (n, 2) or camera.shape != (n, 3, 3)):
        raise ValueError('Wrist observations have incompatible shapes.')
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError('Wrist refinement requires positive finite FPS.')
    for matrices in (camera, observed[valid]):
        if (not np.isfinite(matrices).all()
                or not np.allclose(matrices.swapaxes(-1, -2) @ matrices, np.eye(3), atol=2e-4)
                or np.any(np.linalg.det(matrices) < .9998)):
            raise ValueError('Invalid wrist/camera rotations.')
    if not np.isfinite(confidence).all():
        raise ValueError('Invalid wrist confidence.')
    body = params['body_pose'].detach().cpu().numpy().reshape(n, 21, 3)
    root = params['global_orient'].detach().cpu().numpy()
    local = Rotation.from_rotvec(np.concatenate((root[:, None], body), 1).reshape(-1, 3)).as_matrix().reshape(n, 22, 3, 3)
    global_rot = local.copy()
    global_rot[:, 0] = camera @ local[:, 0]
    for joint in range(1, 22):
        global_rot[:, joint] = global_rot[:, PARENTS[joint]] @ local[:, joint]
    output = body.copy()
    for side in range(2):
        smooth, blend = stable_observations(observed[:, side], valid[:, side], confidence[:, side], fps)
        for i in np.flatnonzero(blend > 0):
            target = global_rot[i, 18+side].T @ smooth[i]
            base = local[i, 20+side]
            delta = Rotation.from_matrix(base.T @ target).as_rotvec()
            output[i, 19+side] = Rotation.from_matrix(base @ Rotation.from_rotvec(delta*blend[i]).as_matrix()).as_rotvec()
    result = dict(params)
    result['body_pose'] = torch.as_tensor(output.reshape(n, 63), dtype=params['body_pose'].dtype, device=params['body_pose'].device)
    return result


def stable_observations(observed, valid, confidence, fps):
    """Robust local rotation consensus and short-gap recovery, without framewise snapping.

    A geodesic medoid supplies a consistent logarithm reference even near pi.
    Detector confidence weights evidence but cannot certify a pose. Unsupported
    rotations >75 degrees from local consensus are excluded. Only gaps <=100ms
    bounded by compatible observations (<=75deg) may be bridged.
    """
    from scipy.ndimage import gaussian_filter1d
    from scipy.spatial.transform import Slerp
    n = len(valid)
    sigma = max(.5, fps*.06)
    radius = max(1, int(round(fps*.1)))
    usable = valid & (confidence > .3)
    clean = usable.copy()
    for i in np.flatnonzero(usable):
        ids = np.arange(max(0,i-radius), min(n,i+radius+1))
        ids = ids[usable[ids]]
        if len(ids) < 3: continue
        mats = observed[ids]
        relative = mats[:,None].swapaxes(-1,-2) @ mats[None,:]
        distance = Rotation.from_matrix(relative.reshape(-1,3,3)).magnitude().reshape(len(ids),len(ids))
        weights = np.clip(confidence[ids],0,1)
        center = np.argmin(distance @ weights)
        clean[i] = distance[center,np.flatnonzero(ids==i)[0]] <= np.deg2rad(75)
    values = observed.copy()
    reliability = np.where(clean, np.clip((confidence-.3)/.3,0,1), 0.)
    edges = np.diff(np.r_[True,clean,True].astype(int))
    for start,stop in zip(np.flatnonzero(edges==-1),np.flatnonzero(edges==1)):
        if start==0 or stop==n or stop-start>max(1,int(round(fps*.1))):continue
        angle=Rotation.from_matrix(values[start-1].T@values[stop]).magnitude()
        if angle>np.deg2rad(75):continue
        values[start:stop] = Slerp([start-1,stop],Rotation.from_matrix(values[[start-1,stop]]))(np.arange(start,stop)).as_matrix()
        reliability[start:stop] = min(reliability[start-1],reliability[stop])
        clean[start:stop] = True
    # Smooth trust, too: a tiny detector-score change must not rotate a wrist
    # abruptly between its hand estimate and its unrelated body estimate.
    trust = gaussian_filter1d(reliability, sigma, mode='nearest')
    trust[~clean]=0
    result=np.tile(np.eye(3),(n,1,1))
    edges=np.diff(np.r_[False,clean,False].astype(int))
    for start,stop in zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1)):
        # Longer losses fade within the observed run, preserving exact body
        # fallback in the gap instead of jumping at its boundary.
        if start>0:
            count=min(radius,stop-start)
            trust[start:start+count]*=np.arange(count)/radius
        if stop<n:
            count=min(radius,stop-start)
            trust[stop-count:stop]*=np.arange(count)[::-1]/radius
        for i in range(start,stop):
            ids=np.arange(max(start,i-int(np.ceil(3*sigma))),min(stop,i+int(np.ceil(3*sigma))+1))
            mats=values[ids]
            weights=np.exp(-.5*((ids-i)/sigma)**2)*np.maximum(reliability[ids],.05)
            distances=Rotation.from_matrix((mats[:,None].swapaxes(-1,-2)@mats[None,:]).reshape(-1,3,3)).magnitude().reshape(len(ids),len(ids))
            center=mats[np.argmin(distances@weights)]
            tangent=Rotation.from_matrix(center.T@mats).as_rotvec()
            weights*=np.linalg.norm(tangent,axis=1)<np.deg2rad(90)
            result[i]=center@Rotation.from_rotvec(np.average(tangent,axis=0,weights=weights)).as_matrix()
    return result,trust
