import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation as R
from mocap.hand_wrists import refine,PARENTS
from mocap.correction_settings import correction_options

def setup(n=21):
 rng=np.random.default_rng(42)
 p=dict(body_pose=torch.tensor(rng.normal(0,.15,(n,63)),dtype=torch.float32),global_orient=torch.tensor(np.tile([.2,-.4,.1],(n,1)),dtype=torch.float32),transl=torch.zeros(n,3),left_hand_pose=torch.randn(n,45),right_hand_pose=torch.randn(n,45))
 cam=np.tile(R.from_euler('xyz',[.3,.4,-.2]).as_matrix(),(n,1,1))
 obs=np.tile(R.from_euler('xyz',[1.,.1,-.2]).as_matrix(),(n,2,1,1))
 return p,cam,obs,np.ones((n,2),bool),np.ones((n,2))

def test_world_to_forearm_conversion_and_preservation():
 p,c,o,v,s=setup();before=p['body_pose'].clone();q=refine(p,c,o,v,s,30)
 assert torch.equal(p['body_pose'],before)
 assert torch.equal(q['body_pose'][:,:57],before[:,:57])
 for k in p:
  if k!='body_pose':assert q[k] is p[k]
 local=R.from_rotvec(np.concatenate([q['global_orient'].numpy()[:,None],q['body_pose'].numpy().reshape(-1,21,3)],1).reshape(-1,3)).as_matrix().reshape(-1,22,3,3)
 local[:,0]=c@local[:,0]
 for j in range(1,22):local[:,j]=local[:,PARENTS[j]]@local[:,j]
 np.testing.assert_allclose(local[:,20:22],o,atol=2e-7)

def test_missing_or_untrusted_hands_keep_exact_source():
 p,c,o,v,s=setup();v[8:12]=False;s[:,0]=.2;o[~v]=np.nan
 q=refine(p,c,o,v,s,30)
 assert torch.equal(q['body_pose'][:,57:60],p['body_pose'][:,57:60])
 assert torch.equal(q['body_pose'][8:12],p['body_pose'][8:12])

@pytest.mark.parametrize('bad',[0,float('nan'),-1])
def test_invalid_fps(bad):
 with pytest.raises(ValueError):refine(*setup(),bad)

def test_reflection_rejected():
 p,c,o,v,s=setup();o[:,:,0]*=-1
 with pytest.raises(ValueError):refine(p,c,o,v,s,30)

def test_wrist_observation_receipt_detects_changed_video(tmp_path):
 from mocap.hand_wrists import save_observations,observations
 for name in ('input.mp4','tracking.npz','gvhmr_keypoints.pt','camera.pt'):
  (tmp_path/name).write_bytes(b'original')
 p,c,o,v,s=setup()
 save_observations(tmp_path,o,v,s)
 actual,mask,confidence,sources=observations(tmp_path)
 np.testing.assert_array_equal(actual,o)
 assert len(sources)==2
 (tmp_path/'input.mp4').write_bytes(b'changed source')
 with pytest.raises(ValueError,match='Reconstruct 3D'):observations(tmp_path)


def test_observation_checksum_detects_corruption(tmp_path):
 import json
 from mocap.hand_wrists import save_observations,observations
 for name in ('input.mp4','tracking.npz','gvhmr_keypoints.pt','camera.pt'):
  (tmp_path/name).write_bytes(b'original')
 p,c,o,v,s=setup();save_observations(tmp_path,o,v,s)
 record=json.loads((tmp_path/'hand_wrists.json').read_text())
 (tmp_path/record['file']).write_bytes(b'corrupted')
 with pytest.raises(ValueError,match='Reconstruct 3D'):observations(tmp_path)
