"""CPU background visual odometry for AMD GVHMR's rotation input.

No metric camera translation is recovered. Missing evidence is reported as
unknown, never interpreted as a stationary camera. Foreground boxes are masked
in both images, including all registered people in a shared scene.
"""
import json
from pathlib import Path
import numpy as np


def pair_rotation(a, b, k, size):
    import cv2
    import pycolmap
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation
    a, b = np.asarray(a, float).reshape(-1, 2), np.asarray(b, float).reshape(-1, 2)
    report = dict(matches=len(a), accepted=False, mode='unknown')
    if len(a) < 40:
        return None, report
    cells = np.floor(a / np.asarray(size) * [4, 4]).astype(int)
    if len(np.unique(cells, axis=0)) < 5:
        report['reason'] = 'Insufficient background coverage'
        return None, report
    # Rotation-only fit also handles pure rotation / stationary scenes, where
    # essential-matrix translation and cheirality are degenerate.
    h, mask = cv2.findHomography(a, b, cv2.RANSAC, 1.5)
    if h is not None and mask is not None and mask.sum() >= 40:
        keep = mask.ravel().astype(bool)
        aa, bb = a[keep], b[keep]
        rays = np.c_[aa, np.ones(len(aa))] @ np.linalg.inv(k).T
        order = np.random.default_rng(42).permutation(len(aa))
        train, test = order[::2], order[1::2]
        def residual(v):
            q = rays @ Rotation.from_rotvec(v).as_matrix().T @ k.T
            return q[:, :2] / q[:, 2:] - bb
        fitted = least_squares(lambda v: residual(v)[train].ravel(), np.zeros(3),
                               loss='soft_l1', f_scale=.5, max_nfev=40)
        errors = np.linalg.norm(residual(fitted.x)[test], axis=1)
        raw = np.linalg.norm(aa-bb, axis=1)
        report.update(inliers=int(keep.sum()), median_flow_px=float(np.median(raw)),
                      rotation_residual_px=float(np.median(errors)))
        if fitted.success and keep.mean() >= .65 and np.percentile(errors, 90) < 1.2:
            r = Rotation.from_rotvec(fitted.x).as_matrix()
            stationary = np.percentile(raw, 90) < .6
            report.update(accepted=True, mode='stationary' if stationary else 'rotation',
                          degrees=float(np.rad2deg(np.linalg.norm(fitted.x))))
            return np.eye(3) if stationary else r, report
    # Parallax: calibrated two-view geometry separates rotation from translation.
    camera = pycolmap.Camera(model='PINHOLE', width=int(size[0]), height=int(size[1]),
                             params=[k[0,0], k[1,1], k[0,2], k[1,2]])
    options = pycolmap.TwoViewGeometryOptions(compute_relative_pose=True, min_num_inliers=40)
    options.ransac.max_error = 1.5
    pycolmap.set_random_seed(42)
    answer = pycolmap.estimate_calibrated_two_view_geometry(camera, a, camera, b,
        matches=np.column_stack([np.arange(len(a)), np.arange(len(a))]), options=options)
    # CALIBRATED=2; planar/panoramic decompositions can pick arbitrary rotations.
    if int(answer.config) != 2 or len(answer.inlier_matches) < max(40, len(a)*.55):
        report['reason'] = 'Ambiguous or unsupported two-view geometry'
        return None, report
    r = answer.cam2_from_cam1.rotation.matrix()
    degrees = float(np.rad2deg(Rotation.from_matrix(r).magnitude()))
    if not np.isfinite(r).all() or degrees > 25:
        report['reason'] = 'Unreliable rotation jump'
        return None, report
    report.update(accepted=True, mode='parallax', inliers=len(answer.inlier_matches), degrees=degrees)
    return r, report


def actor_tracks(project, state):
    root = (project / state.get('people_root', '.')).resolve()
    if not project.is_relative_to(root):
        raise ValueError('Invalid camera scene root')
    begin = int(state.get('person_frames', [0])[0])
    candidates = [(project, begin)]
    if (root/'people.json').is_file():
        group = json.loads((root/'people.json').read_text(encoding='utf-8'))
        for person in group['people']:
            for take in person.get('takes', []):
                path = (root/take['project']).resolve()
                if not path.is_relative_to(root):
                    raise ValueError('Invalid camera actor path')
                candidates.append((path, int(take['first'])))
    tracks = []
    seen = set()
    for path, first in candidates:
        path = path/'tracking.npz'
        if path in seen or not path.is_file():
            continue
        seen.add(path)
        with np.load(path, allow_pickle=False) as data:
            boxes = np.asarray(data['boxes'], float)
        if boxes.ndim != 2 or boxes.shape[1] != 4 or not np.isfinite(boxes).all():
            raise ValueError('Invalid background mask boxes')
        tracks.append((first-begin, boxes, path))
    if not tracks:
        raise ValueError('Actor masks are required for background camera estimation')
    return tracks


def estimate(project, emit=lambda *a, **k: None):
    import cv2
    import imageio.v3 as iio
    from scipy.spatial.transform import Rotation, Slerp
    from .result_artifacts import file_stat
    project = Path(project).resolve()
    state = json.loads((project/'project.json').read_text(encoding='utf-8'))
    n = int(state['frames'])
    if n < 1:
        raise ValueError('Empty camera video')
    tracks = actor_tracks(project, state)
    sources = {str(p):file_stat(p) for p in [project/'input.mp4', project/'project.json', *[t[2] for t in tracks]]}
    with np.load(project/'tracking.npz', allow_pickle=False) as data:
        k = np.array(data['K'], float)
    scale = min(1., 960/max(state['width'], state['height']))
    size = (round(state['width']*scale), round(state['height']*scale))
    factors = np.array(size)/[state['width'], state['height']]
    k[:2] *= factors[:, None]
    step = max(1, round(float(state['fps'])/4))
    ids = np.unique(np.r_[np.arange(0, n, step), n-1])
    sift = cv2.SIFT_create(nfeatures=3000)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    def features(rgb, index):
        if rgb.shape[:2] != (state['height'], state['width']):
            raise ValueError('Canonical camera video dimensions changed')
        gray = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), size)
        mask = np.full(gray.shape, 255, np.uint8)
        for first, boxes, _ in tracks:
            j = index-first
            if 0 <= j < len(boxes):
                x1,y1,x2,y2 = boxes[j]*np.tile(factors, 2)
                pad = max(12., (x2-x1)*.12)
                cv2.rectangle(mask, (int(x1-pad), int(y1-pad)), (int(x2+pad), int(y2+pad)), 0, -1)
        return (*sift.detectAndCompute(gray, mask), gray, mask)
    rotations = [np.eye(3)]
    samples = []
    previous = None
    position = 0
    iterator = iio.imiter(project/'input.mp4', plugin='pyav')
    try:
        for index, rgb in enumerate(iterator):
            if index != ids[position]:
                continue
            current = features(rgb, index)
            if previous is not None:
                p0,d0,g0,m0 = previous; p1,d1,g1,m1 = current
                good = []
                if d0 is not None and d1 is not None and min(len(d0),len(d1)) >= 2:
                    forward = matcher.knnMatch(d0,d1,k=2)
                    reverse = matcher.knnMatch(d1,d0,k=2)
                    back = {m.queryIdx:m.trainIdx for m,q in reverse if m.distance < .75*q.distance}
                    good = [m for m,q in forward if m.distance < .75*q.distance and back.get(m.trainIdx)==m.queryIdx]
                a = np.array([p0[m.queryIdx].pt for m in good]).reshape(-1,2)
                b = np.array([p1[m.trainIdx].pt for m in good]).reshape(-1,2)
                if len(a) < 60:
                    points = cv2.goodFeaturesToTrack(g0, 1000, .003, 8, mask=m0)
                    if points is not None:
                        q,ok,_ = cv2.calcOpticalFlowPyrLK(g0,g1,points,None,winSize=(21,21),maxLevel=3)
                        if q is not None:
                            back,bok,_ = cv2.calcOpticalFlowPyrLK(g1,g0,q,None,winSize=(21,21),maxLevel=3)
                            if back is not None:
                                xy=np.rint(q[:,0]).astype(int)
                                inside=(xy[:,0]>=0)&(xy[:,0]<size[0])&(xy[:,1]>=0)&(xy[:,1]<size[1])
                                valid=inside & (ok.ravel()>0) & (bok.ravel()>0) & (np.linalg.norm(back[:,0]-points[:,0],axis=1)<.5)
                                valid[inside] &= m1[xy[inside,1],xy[inside,0]]>0
                                if valid.sum()>len(a):
                                    a,b=points[valid,0],q[valid,0]
                r, detail = pair_rotation(a,b,k,size)
                detail.update(first=int(ids[position-1]), last=int(index))
                samples.append(detail)
                rotations.append((np.eye(3) if r is None else r) @ rotations[-1])
                emit('progress', stage='gvhmr', message='Estimating masked background camera motion', current=index+1, total=n)
            previous = current
            position += 1
            if position == len(ids):
                break
    finally:
        iterator.close()
    if position != len(ids):
        raise ValueError('Incomplete canonical camera video')
    if any(file_stat(Path(p)) != stamp for p,stamp in sources.items()):
        raise ValueError('Camera inputs changed during estimation')
    result = Slerp(ids, Rotation.from_matrix(rotations))(np.arange(n)).as_matrix() if n>1 else np.eye(3)[None]
    accepted = sum(s['accepted'] for s in samples)
    excursion = float(np.rad2deg(Rotation.from_matrix(result).magnitude()).max())
    stationary = bool(samples) and accepted/len(samples)>=.8 and excursion < .1
    if stationary:
        # Suppress sub-pixel rotation noise only after positive stationary evidence.
        result = np.tile(np.eye(3), (n,1,1))
    report = dict(version=1, method='Masked SIFT calibrated background rotation; no metric translation',
                  static=stationary, accepted=accepted, intervals=len(samples), samples=samples,
                  sources=sources, measurement_size=list(size), rotation_excursion_degrees=excursion,
                  uncertain_intervals=len(samples)-accepted)
    return result.astype(np.float32), report


def prepare(project, emit):
    """Publish the estimate and its audit together; no silent cache reuse."""
    import os, uuid
    from .storage import atomic_json, sha256
    project = Path(project).resolve()
    r, report = estimate(project, emit)
    # Unknown intervals hold the last orientation. They are explicitly reported;
    # this is not a claim that the camera was stationary during those intervals.
    if report['uncertain_intervals']:
        emit('progress', stage='gvhmr', message=f"Camera tracking: {report['uncertain_intervals']}/{report['intervals']} uncertain intervals; held last rotation")
    name = 'gvhmr-camera-'+uuid.uuid4().hex+'.npy'
    temporary = project/(name+'.tmp')
    try:
        with temporary.open('wb') as stream:
            np.save(stream, r, allow_pickle=False)
        os.replace(temporary, project/name)
    finally:
        temporary.unlink(missing_ok=True)
    report.update(rotations_file=name, rotations_sha256=sha256(project/name), code_sha256=sha256(Path(__file__)))
    atomic_json(project/'gvhmr_camera.json', report)
    emit('progress', stage='gvhmr', message=('Background supports a stationary camera' if report['static'] else 'Using background camera rotation; metric camera translation is not recovered'))
    return angular_velocity(r), report['static']


def angular_velocity(rotations):
    r = np.asarray(rotations)
    if r.ndim != 3 or r.shape[1:] != (3,3) or not len(r) or not np.isfinite(r).all():
        raise ValueError('Invalid camera rotations')
    delta = r[1:] @ r[:-1].transpose(0,2,1)
    if not len(delta):
        delta = np.eye(3)[None]
    else:
        delta = np.concatenate([delta,delta[-1:]])
    return delta[:,:2,:].reshape(len(r),6).astype(np.float32)


def commit(project, motion):
    """Bind a camera receipt to the exact successful motion output."""
    from .storage import atomic_json, sha256
    path = project/'gvhmr_camera.json'
    report = json.loads(path.read_text(encoding='utf-8'))
    report['motion_sha256'] = sha256(motion)
    atomic_json(path, report)


def validate_saved(project, report):
    from .storage import sha256
    name = report['rotations_file']
    if Path(name).name != name:
        raise ValueError('Invalid GVHMR camera filename')
    if (sha256(project/name) != report['rotations_sha256'] or
            sha256(project/'hmr4d_results.pt') != report.get('motion_sha256')):
        raise ValueError('GVHMR camera does not match the saved reconstruction. Reconstruct 3D.')
