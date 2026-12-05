"""Conservative, board-free floor orientation from masked multi-view depth.

Depth is predicted, not a metric measurement. A lower-image proposal must pass
planarity, spatial holdouts and independent camera/time agreement. A visible
approximately level floor is required; this is not a general scene classifier.
"""
import numpy as np
from .mamma_gravity import angular, spherical, unit


def fit_plane(depth, confidence, intrinsic, image):
    depth = np.asarray(depth, float)
    confidence = np.asarray(confidence, float)
    h, w = depth.shape
    y, x = np.mgrid[:h, :w]
    valid = np.isfinite(depth) & (depth > 0) & np.isfinite(confidence)
    if valid.mean() < .9:
        raise ValueError('Insufficient finite background depth')
    mask = (valid & (y > h * .55) & (y < h * .95)
            & (x > w * .05) & (x < w * .95)
            & (confidence > np.median(confidence[valid]))
            & (np.asarray(image).max(0) > .02))
    if mask.sum() < h * w * .08:
        raise ValueError('Too little visible floor candidate area')
    pixels = np.stack((x, y, np.ones_like(x)), -1)
    xyz = (pixels @ np.linalg.inv(intrinsic).T) * depth[..., None]
    points = xyz[mask][::8]
    uv = np.column_stack((x[mask], y[mask]))[::8]
    tolerance = float(np.median(depth[mask]) * .01)
    rng = np.random.default_rng(42)
    best = np.zeros(len(points), bool)
    for _ in range(500):
        a, b, c = points[rng.choice(len(points), 3, replace=False)]
        normal = np.cross(b-a, c-a)
        length = np.linalg.norm(normal)
        if length < 1e-10:
            continue
        normal /= length
        inliers = np.abs((points-a) @ normal) < tolerance
        if inliers.sum() > best.sum():
            best = inliers
    for _ in range(5):
        if best.sum() < 100:
            raise ValueError('No supported floor plane')
        centre = points[best].mean(0)
        _, singular, vectors = np.linalg.svd(points[best]-centre, full_matrices=False)
        normal = vectors[-1]
        distances = np.abs((points-centre) @ normal)
        best = distances < tolerance
    if normal[1] > 0:
        normal = -normal
    # Cameras must be above the surface; a front wall is not a floor.
    offset = float(centre @ normal)
    if normal[1] > -.35 or offset >= -tolerance * 3:
        raise ValueError('Candidate surface is not below the camera')
    coverage = float(best.mean())
    ratio = float(singular[-1] / max(singular[1], 1e-12))
    spread = np.ptp(uv[best], axis=0) / [w, h]
    if coverage < .75 or ratio > .035 or spread[0] < .45 or spread[1] < .25:
        raise ValueError('Floor candidate lacks planar spatial support')
    holdouts = []
    for axis, cut in ((0, w/2), (1, h*.75)):
        for side in (False, True):
            subset = best & ((uv[:, axis] < cut) == side)
            if subset.sum() < 100:
                raise ValueError('Insufficient independent floor regions')
            part = points[subset]
            _, _, directions = np.linalg.svd(part-part.mean(0), full_matrices=False)
            other = directions[-1]
            if other @ normal < 0:
                other = -other
            holdouts.append(float(angular(normal, other)))
    if max(holdouts) > 2:
        raise ValueError('Floor orientation changes across image regions')
    return normal, dict(inlier_fraction=coverage, planarity_ratio=ratio,
                        spatial_holdout_max_deg=max(holdouts),
                        candidate_fraction=float(mask.mean()),
                        camera_plane_offset=offset, tolerance=tolerance)


def consensus(rows, cameras, frames):
    """All cameras/times are required; no invented GeoCalib uncertainty scores."""
    expected = {(c, int(f)) for c in cameras for f in frames}
    if len(cameras) < 2 or len(frames) < 2:
        raise ValueError('Floor validation needs multiple cameras and times')
    if len(rows) != len(expected) or {(r['camera'], r['frame']) for r in rows} != expected:
        raise ValueError('Missing or duplicate floor camera/time observations')
    centres = [spherical([r['up'] for r in rows if r['camera'] == c]) for c in cameras]
    up = spherical(centres)
    residuals = np.array([angular(r['up'], up) for r in rows])
    camera_residuals = np.array([angular(c, up) for c in centres])
    camera_rms = float(np.sqrt(np.mean(camera_residuals**2)))
    p90 = float(np.percentile(residuals, 90))
    if camera_rms > 2 or p90 > 3 or residuals.max() > 6:
        raise ValueError('Floor orientations disagree across cameras or times')
    camera_holdout = max(float(angular(spherical([v for j, v in enumerate(centres) if j != i]), up))
                         for i in range(len(centres)))
    time_holdout = max(float(angular(spherical([
        spherical([r['up'] for r in rows if r['camera'] == c and r['frame'] != f])
        for c in cameras]), up)) for f in frames)
    if camera_holdout > 1.5 or time_holdout > 1:
        raise ValueError('Floor orientation changes under camera/time holdout')
    return dict(up=up.tolist(), camera_rms_deg=camera_rms, sample_residual_p90_deg=p90,
                camera_holdout_max_deg=camera_holdout, time_holdout_max_deg=time_holdout)


def validate_reprojection(points, uv, visibility, rotations, translations, intrinsics, sizes):
    """Check independently predicted surface tracks over the entire take."""
    supported = (visibility >= .3).sum(axis=-1) >= 2
    centres = -np.einsum('nji,nj->ni', rotations, translations)
    best_angle = np.zeros(points.shape[:-1])
    for a in range(len(centres)):
        for b in range(a+1, len(centres)):
            ray_a = points-centres[a]
            ray_b = points-centres[b]
            angle = angular(unit(ray_a), unit(ray_b))
            both = (visibility[..., a] >= .3) & (visibility[..., b] >= .3)
            best_angle = np.maximum(best_angle, np.where(both, angle, 0))
    if not supported.any() or np.median(best_angle[supported]) < 3:
        raise ValueError('Camera views are too similar for reliable depth triangulation')
    rows = []
    for c, (rotation, translation, intrinsic, size) in enumerate(zip(
            rotations, translations, intrinsics, sizes)):
        camera = points @ rotation.T + translation
        projected = camera @ intrinsic.T
        keep = supported & (visibility[..., c] >= .3)
        frame_support = keep.reshape(len(keep), -1).sum(axis=1) >= 12
        if keep.sum() < 100 or frame_support.mean() < .5:
            raise ValueError('Too few shared visible surface tracks to validate camera geometry')
        positive = float((camera[..., 2][keep] > 0).mean())
        error = np.linalg.norm(projected[..., :2]/np.maximum(projected[..., 2, None], 1e-8)
                               - uv[..., c, :], axis=-1)[keep]
        median, p90 = np.percentile(error, [50, 90])
        diagonal = float(np.linalg.norm(size))
        if positive < .98 or median/diagonal > .01 or p90/diagonal > .025:
            raise ValueError('Automatic cameras do not explain the visible motion across the take')
        rows.append(dict(camera_index=c, tracks=int(keep.sum()),
                         supported_frame_fraction=float(frame_support.mean()),
                         positive_depth_fraction=positive,
                         median_pixels=float(median), p90_pixels=float(p90)))
    return rows


def infer(work, entries, frames, rotations, emit):
    import gc
    import torch
    from .models import BY_KEY
    from .storage import atomic_json
    from vggt_omega.models import VGGTOmega
    from vggt_omega.utils.load_fn import load_and_preprocess_images
    from vggt_omega.utils.pose_enc import encoding_to_camera
    emit('progress', current=0, total=0, message='Validate background floor depth across cameras and times')
    with torch.device('meta'):
        model = VGGTOmega().eval()
    state = torch.load(BY_KEY['flow_vggt'].path, map_location='cpu', mmap=True, weights_only=True)
    model.load_state_dict(state, assign=True)
    del state
    # Preserve dense-head features: the camera-only optimization discards them.
    for layer in model.aggregator.modules():
        if isinstance(layer, (torch.nn.Linear, torch.nn.Conv2d)):
            # Upload each converted layer immediately: retaining a second CPU
            # copy while the checkpoint mmap is live exceeds 16 GiB GUI hosts.
            layer.to(device='cuda', dtype=torch.bfloat16)
    rows = []
    try:
        model.cuda()
        emit('progress', current=0, total=len(frames), message='Background depth model loaded; checking floor samples')
        groups = [list(range(len(entries)))] if len(entries) <= 4 else [[0, c] for c in range(1, len(entries))]
        for f in frames:
            for group in groups:
                paths = [str(work/'camera-images'/f'{f:06}-{c}.png') for c in group]
                images = load_and_preprocess_images(paths, mode='balanced', image_resolution=512).cuda()
                with torch.inference_mode():
                    result = model(images)
                    _, intrinsic = encoding_to_camera(result['pose_enc'], images.shape[-2:])
                for j, c in enumerate(group):
                    if any(r['camera'] == entries[c]['id'] and r['frame'] == f for r in rows):
                        continue
                    normal, diagnostics = fit_plane(result['depth'][0, j, ..., 0].cpu().numpy(),
                        result['depth_conf'][0, j].cpu().numpy(), intrinsic[0, j].cpu().numpy(),
                        images[j].cpu().numpy())
                    rows.append(dict(camera=entries[c]['id'], frame=int(f),
                        up=unit(rotations[c].T @ normal).tolist(), **diagnostics))
                del result, images, intrinsic
        checked = consensus(rows, [e['id'] for e in entries], frames)
        atomic_json(work/'floor-orientation.json', dict(source='VGGT background depth planes',
            observations=rows, consensus=checked, metric_floor_height_measured=False))
        return unit(checked['up'])
    except Exception as error:
        atomic_json(work/'floor-orientation-rejected.json', dict(error=str(error), observations=rows))
        raise
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()
