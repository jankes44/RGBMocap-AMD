"""Transfer camera-space HaMeR wrist rotations onto a body without changing fingers."""
import numpy as np
from scipy.spatial.transform import Rotation

PARENTS = (-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19)
POLICY = 'hamer-camera-wrists-v1'


def save_observations(project, rotations, valid, confidence):
    import os, uuid
    from pathlib import Path
    from .storage import atomic_json, sha256
    from .result_artifacts import file_stat
    project = Path(project)
    name = 'hand-wrists-' + uuid.uuid4().hex[:12] + '.npz'
    temporary = project / (name + '.partial.npz')
    np.savez(temporary, rotations=rotations, valid=valid, confidence=confidence)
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


def apply(project, params, fps):
    import torch
    from pathlib import Path
    from .storage import sha256
    project=Path(project)
    observed,valid,confidence,sources=observations(project)
    original = torch.load(project/'hmr4d_results.pt',map_location='cpu',weights_only=False,mmap=True)
    world = Rotation.from_rotvec(original['smpl_params_global']['global_orient'].numpy()).as_matrix()
    camera = Rotation.from_rotvec(original['smpl_params_incam']['global_orient'].numpy()).as_matrix()
    output = refine(params,camera @ world.swapaxes(-1,-2),observed,valid,confidence,fps)
    return output, sources, dict(policy=POLICY,code=sha256(Path(__file__)),fingers_unchanged=True,
        order='HandFlow merge, before body smoothing and contact correction',detection_coverage=valid.mean(0).tolist())


def refine(params, world_to_camera, observed, valid, confidence, fps):
    """Change only the two local wrists; never interpolate across detection gaps.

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
    sigma = max(.5, fps * .06)
    radius = int(np.ceil(3 * sigma))
    for side in range(2):
        usable = valid[:, side] & (confidence[:, side] > .3)
        edges = np.diff(np.r_[False, usable, False].astype(int))
        for start, stop in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
            for i in range(start, stop):
                indices = np.arange(max(start, i-radius), min(stop, i+radius+1))
                center = observed[i, side]
                weights = np.exp(-.5*((indices-i)/sigma)**2) * np.clip(confidence[indices, side], 0, 1)
                relative = center.T @ observed[indices, side]
                tangent = Rotation.from_matrix(relative).as_rotvec()
                smooth = center @ Rotation.from_rotvec(np.average(tangent, axis=0, weights=weights)).as_matrix()
                target = global_rot[i, 18+side].T @ smooth
                base = local[i, 20+side]
                blend = float(np.clip((confidence[i, side]-.3)/.3, 0, 1))
                result = base @ Rotation.from_rotvec(Rotation.from_matrix(base.T @ target).as_rotvec()*blend).as_matrix()
                output[i, 19+side] = Rotation.from_matrix(result).as_rotvec()
    result = dict(params)
    result['body_pose'] = torch.as_tensor(output.reshape(n, 63), dtype=params['body_pose'].dtype, device=params['body_pose'].device)
    return result
