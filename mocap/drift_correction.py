"""Optional offline horizontal detrending for approximately stationary takes."""
import numpy as np
from scipy.ndimage import gaussian_filter1d


def apply(params, fps, strength=100):
    import torch
    strength=float(strength)
    if not np.isfinite(strength) or not 0 <= strength <= 100:
        raise ValueError('Drift correction strength must be between 0 and 100%.')
    if not np.isfinite(fps) or fps <= 0:raise ValueError('FPS must be positive.')
    source=params['transl']
    if strength==0 or len(source)<3:return params
    xy=source.detach().cpu().numpy()[:,[0,2]].astype(np.float64)
    t=np.linspace(0,1,len(xy))[:,None]
    line=xy[0]+t*(xy[-1]-xy[0])
    slow=gaussian_filter1d(xy-line,max(.5,float(fps)),axis=0,mode='nearest')
    # Pin the estimated trend at both endpoints: at 100%, net travel is zero.
    # The residual retains faster weight shifts; this is not a fixed root.
    slow-=slow[0]+t*(slow[-1]-slow[0])
    shift=(line+slow-xy[0])*(strength/100)
    result=dict(params);result['transl']=source.clone()
    result['transl'][:,[0,2]]=torch.from_numpy(xy-shift).to(source)
    return result
