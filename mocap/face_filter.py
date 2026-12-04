"""Optional offline face filtering, shared by preview and export."""
import json
import numpy as np
from scipy.ndimage import gaussian_filter1d
FILE='face_filter.json'


def settings(root):
    path=root/FILE
    value=json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
    ms=value.get('strength_ms',40)
    if ms not in (40,60,80):raise ValueError('Face smoothing must be 40, 60 or 80 ms.')
    return dict(enabled=bool(value.get('enabled',False)),strength_ms=ms)


def filter_values(values,valid,fps,ms,*,channels=None):
    """Reject isolated excursions, then centered smoothing within detected runs.

    Eye expression channels skip impulse rejection to preserve genuine blinks.
    Gaps remain unobserved, retaining the existing held-expression semantics.
    """
    if not np.isfinite(fps) or fps<=0 or ms not in (40,60,80):raise ValueError('Invalid face filter timing.')
    output=values.copy();mask=np.asarray(valid,bool)
    edges=np.diff(np.r_[False,mask,False].astype(int))
    previous=None
    for start,stop in zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1)):
        raw=values[start:stop].copy();clean=raw.copy()
        if len(raw)>2:
            middle=(raw[:-2]+raw[2:])*.5
            if channels is not None:
                spike=(np.abs(raw[1:-1]-middle)>.3)&(np.abs(raw[2:]-raw[:-2])<.15)
                spike[:,[i for i,n in enumerate(channels) if n.startswith('eye')]]=False
                clean[1:-1]=np.where(spike,middle,raw[1:-1])
            else:
                # Reject whole-frame face warps, not individual moving eyelids.
                residual=np.median(np.linalg.norm(raw[1:-1]-middle,axis=-1),axis=-1)
                neighbors=np.median(np.linalg.norm(raw[2:]-raw[:-2],axis=-1),axis=-1)
                spike=(residual>.045)&(neighbors<.04)
                clean[1:-1][spike]=middle[spike]
        filtered=gaussian_filter1d(clean,fps*ms/1000,axis=0,mode='nearest')
        if previous is not None and start>previous+1:
            count=min(stop-start,max(2,int(np.ceil(3*fps*ms/1000))))
            mix=np.linspace(0,1,count).reshape((count,)+(1,)*(values.ndim-1))
            filtered[:count]=output[previous]*(1-mix)+filtered[:count]*mix
        output[start:stop]=filtered
        previous=stop-1
    return output


def values(archive,slot,raw):
    options=settings(archive.root)
    return filter_values(raw,archive.valid[slot],float(archive.info['fps']),options['strength_ms'],channels=archive.channels) if options['enabled'] else raw
