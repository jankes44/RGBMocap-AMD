"""Image-space stance evidence for fixed-camera InstantHMR.

The model's 2D head is independent of its camera-depth estimate. A stationary
image foot must not be released solely because monocular 3D depth jitters.
Unknown observations leave the shared geometric detector in control.
"""
import numpy as np
from scipy.signal import savgol_filter

VERSION = 1


def image_evidence(joints, boxes, fps, width, height):
    joints=np.asarray(joints);boxes=np.asarray(boxes)
    n=len(joints)
    if joints.shape!=(n,70,2) or boxes.shape!=(n,4) or n<4 or not np.isfinite(fps) or fps<=0:
        raise ValueError('Invalid InstantHMR contact observations')
    # Average ankle, toes and heel; do not treat a heel pivot alone as a step.
    feet=np.stack((joints[:,[13,15,16,17]],joints[:,[14,18,19,20]]),axis=1)
    scale=boxes[:,3]-boxes[:,1]
    valid=(np.isfinite(feet).all((2,3)) & np.isfinite(scale[:,None]) & (scale[:,None]>32)
           & (feet[...,0]>0).all(2) & (feet[...,0]<width).all(2)
           & (feet[...,1]>0).all(2) & (feet[...,1]<height).all(2))
    points=feet.mean(2)
    window=min(max(5,round(fps*.3)//2*2+1),n if n%2 else n-1)
    evidence=np.full((n,2),np.nan,dtype=np.float32)
    from .correction import intervals
    for foot in range(2):
        # Never interpolate across occlusion/out-of-frame gaps.
        for start,end in intervals(valid[:,foot]):
            if end-start<max(window,5):continue
            xy=savgol_filter(points[start:end,foot],window,2,axis=0)
            size=np.maximum(32.,savgol_filter(scale[start:end],window,2))
            speed=np.linalg.norm(np.gradient(xy,axis=0),axis=1)*fps/size
            planted=False
            for i,value in enumerate(speed,start):
                # Body heights/second: tight entry, looser exit suppresses
                # classifier chatter while allowing genuine foot travel.
                planted=value < (.08 if planted else .04)
                evidence[i,foot]=float(planted)
    return evidence,dict(version=VERSION,method='InstantHMR 2D foot velocity with 3D height/flight guards',
        stationary_frames=np.sum(evidence==1,axis=0).tolist(),moving_frames=np.sum(evidence==0,axis=0).tolist(),
        unknown_frames=np.sum(~np.isfinite(evidence),axis=0).tolist(),
        entry_body_heights_per_second=.04,exit_body_heights_per_second=.08)


def for_project(project, state):
    with np.load(project/'motion.npz',allow_pickle=False) as data:joints=data['joints_2d']
    with np.load(project/'tracking.npz',allow_pickle=False) as data:boxes=data['boxes']
    return image_evidence(joints,boxes,state['fps'],state['width'],state['height'])


def stabilize_root(probes, evidence, active):
    """Integrate horizontal camera-drift removal only across observed stances.

    Unobserved frames retain their source displacement. Carrying the correction
    through release avoids snapping back to the ambiguous camera translation.
    Actual pelvis movement relative to planted feet remains in the articulated
    pose. Never remove height, flight or image-observed foot travel.
    """
    points=np.asarray(probes).reshape(-1,2,2,3).mean(2)
    trusted=np.asarray(active,dtype=bool)&(np.asarray(evidence)==1)
    delta=np.zeros((len(points),3),np.float32)
    for frame in range(1,len(points)):
        delta[frame]=delta[frame-1]
        shared=trusted[frame]&trusted[frame-1]
        if shared.any():
            movement=(points[frame]-points[frame-1])[shared].mean(0)
            delta[frame,[0,2]]-=movement[[0,2]]
    return delta
