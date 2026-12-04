"""Offline visible-finger detail for the AMD HandFlow profile.

HaMeR observations and temporal predictions are physical, handed rotations.
Only finger rotations enter this module; body/wrist motion is never filtered.
"""
import numpy as np
from scipy.spatial.transform import Rotation

POLICY = 'visible-detail-gaussian-v1'


def refine(temporal, observations, valid, confidence, fps, sigma_seconds=.06):
    """Centered SO(3) smoothing within observed runs, with temporal fallback.

    A time-based symmetric kernel avoids a causal filter's playback delay.
    Never bridge a missing detection. Confidence selects between estimators;
    it is detector confidence, not a promise of pose accuracy.
    """
    temporal = np.asarray(temporal)
    observations = np.asarray(observations, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    confidence = np.asarray(confidence, dtype=np.float64)
    n = len(temporal)
    if (temporal.shape != (n, 2, 15, 3, 3) or observations.shape != temporal.shape
            or valid.shape != (n, 2) or confidence.shape != (n, 2)):
        raise ValueError('Finger detail inputs have incompatible shapes.')
    if not np.isfinite(fps) or fps <= 0 or not np.isfinite(sigma_seconds) or sigma_seconds <= 0:
        raise ValueError('Finger detail requires positive finite timing.')
    if not np.isfinite(temporal).all() or not np.isfinite(observations[valid]).all() or not np.isfinite(confidence).all():
        raise ValueError('Finger detail inputs must be finite.')
    result = temporal.copy()
    sigma = max(float(fps) * sigma_seconds, .5)
    radius = int(np.ceil(3 * sigma))
    for side in range(2):
        edges = np.diff(np.r_[False, valid[:, side], False].astype(int))
        for start, stop in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
            for i in range(start, stop):
                indices = np.arange(max(start, i-radius), min(stop, i+radius+1))
                center = observations[i, side]
                weights = np.exp(-.5*((indices-i)/sigma)**2) * np.clip(confidence[indices, side], 0, 1)
                if weights.sum() <= 0:
                    continue
                relative = center.swapaxes(-1, -2) @ observations[indices, side]
                tangent = Rotation.from_matrix(relative.reshape(-1, 3, 3)).as_rotvec().reshape(-1, 15, 3)
                smooth = center @ Rotation.from_rotvec(np.average(tangent, axis=0, weights=weights)).as_matrix()
                blend = float(np.clip((confidence[i, side] - .5) / .3, 0, 1))
                base = temporal[i, side].astype(np.float64)
                delta = Rotation.from_matrix(base.swapaxes(-1, -2) @ smooth).as_rotvec()
                result[i, side] = base @ Rotation.from_rotvec(delta * blend).as_matrix()
    return result
