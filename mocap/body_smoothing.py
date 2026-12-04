"""Optional offline body smoothing, before contacts; finger channels untouched."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

def rotations(values, fps, strength_ms=40):
    if strength_ms not in (40, 60, 80):
        raise ValueError("Body smoothing strength must be 40, 60 or 80 ms.")
    values = np.asarray(values)
    if not np.isfinite(fps) or fps <= 0 or not np.isfinite(values).all():
        raise ValueError('Body smoothing requires finite rotations and positive FPS.')
    shape = values.shape
    if len(shape) < 2 or shape[-1] != 3 or not len(values):
        raise ValueError('Body smoothing requires nonempty axis-angle frames.')
    rv = values.reshape(len(values), -1, 3)
    sigma = max(.5, fps*strength_ms/1000)
    radius = int(np.ceil(3*sigma))
    output = np.empty_like(rv)
    # Bounded matrix windows, independent of recording length.
    for start in range(0, len(rv), 128):
        lo, hi = max(0, start-radius), min(len(rv), start+128+radius)
        matrices = Rotation.from_rotvec(rv[lo:hi].reshape(-1, 3)).as_matrix().reshape(hi-lo, -1, 3, 3)
        for i in range(start, min(len(rv), start+128)):
            ids = np.arange(max(lo, i-radius), min(hi, i+radius+1))
            center = matrices[i-lo]
            relative = center.swapaxes(-1, -2)@matrices[ids-lo]
            tangent = Rotation.from_matrix(relative.reshape(-1, 3, 3)).as_rotvec().reshape(len(ids), -1, 3)
            weights = np.exp(-.5*((ids-i)/sigma)**2)
            mean = center@Rotation.from_rotvec(np.average(tangent, axis=0, weights=weights)).as_matrix()
            output[i] = Rotation.from_matrix(mean).as_rotvec()
    return output.reshape(shape)


def apply(params, fps, strength_ms=40):
    """Return new body/root tensors, retaining the exact original hand tensors."""
    import torch
    result = dict(params)
    for key in ('body_pose', 'global_orient'):
        source = params[key]
        value = source.detach().cpu().numpy()
        result[key] = torch.from_numpy(rotations(value.reshape(len(value), -1, 3), fps, strength_ms).reshape(value.shape)).to(source)
    source = params['transl']
    value = source.detach().cpu().numpy()
    if not np.isfinite(value).all():
        raise ValueError('Body smoothing requires finite translation.')
    result['transl'] = torch.from_numpy(gaussian_filter1d(value, max(.5, fps*strength_ms/1000), axis=0, mode='nearest')).to(source)
    return result
