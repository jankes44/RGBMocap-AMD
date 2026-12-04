"""Optional extra wrist/finger smoothing before contact correction."""
import numpy as np
from .body_smoothing import rotations


def apply(params, body, fps, strength_ms=40):
    import torch
    result = dict(params)
    pose = params['body_pose']
    result['body_pose'] = pose.clone()
    values = pose[:, 57:63].detach().cpu().numpy().reshape(len(pose), 2, 3)
    result['body_pose'][:, 57:63] = torch.from_numpy(
        rotations(values, fps, strength_ms).reshape(len(pose), 6)).to(pose)
    bm = getattr(body, 'bm', body)
    for side in ('left', 'right'):
        field = side + '_hand_pose'
        source = params.get(field)
        if source is None or source.shape != (len(pose), 45):
            raise ValueError('Hand smoothing requires full HandFlow finger poses.')
        mean = getattr(bm, side+'_hand_mean').detach().cpu().numpy()
        physical = source.detach().cpu().numpy() + mean
        smoothed = rotations(physical.reshape(len(pose), 15, 3), fps, strength_ms).reshape(len(pose), 45)
        result[field] = torch.from_numpy((smoothed-mean).astype(physical.dtype)).to(source)
    return result
