"""AMD observed-vertex SMPL-X evaluation for guarded single-person fitting.

Produces the same selected surface points and complete joint set. Full mesh
evaluation remains the normal path for output/export and collision fitting.
"""
import torch
from smplx.lbs import (blend_shapes,vertices2joints,batch_rodrigues,
                      batch_rigid_transform,vertices2landmarks,
                      find_dynamic_lmk_idx_and_bcoords)

class SparseGeometry:
 def __init__(self,model,select):
  if model.use_pca or model.joint_mapper is not None:raise ValueError('Unsupported SMPL-X mapping')
  self.model=model
  faces=[model.lmk_faces_idx.flatten()]
  if model.use_face_contour:faces.append(model.dynamic_lmk_faces_idx.flatten())
  needed=torch.cat([select,model.vertex_joint_selector.extra_joints_idxs,model.faces_tensor[torch.cat(faces)].flatten()]).unique(sorted=True)
  self.ids=needed;mapping=torch.full((model.v_template.shape[0],),-1,dtype=torch.long,device=needed.device);mapping[needed]=torch.arange(len(needed),device=needed.device)
  self.select=mapping[select];self.extra=mapping[model.vertex_joint_selector.extra_joints_idxs]
  self.faces=mapping[model.faces_tensor]
  self.posedirs=model.posedirs.reshape(model.posedirs.shape[0],-1,3)[:,needed].reshape(model.posedirs.shape[0],-1).contiguous()
  self.weights=model.lbs_weights[needed].contiguous()
  self.shapedirs=torch.cat([model.shapedirs,model.expr_dirs],dim=-1)
  import os
  self.rigid=batch_rigid_transform
  if os.environ.get('MAMMA_AMD_KINEMATICS'):
   from mocap.mamma_amd_kinematics import Kinematics
   self.rigid=Kinematics(model.parents,os.environ['MAMMA_AMD_KINEMATICS']=='grouped')
 def __call__(self,g,b,lh,rh,j,le,re,beta,t):
  m=self.model;n=len(b);dtype=b.dtype;device=b.device
  pose=torch.cat([g,b,j,le,re,lh,rh],dim=1)+m.pose_mean
  expression=torch.zeros(n,m.num_expression_coeffs,device=device,dtype=dtype)
  shape=torch.cat([beta,expression],-1)
  v_shaped=m.v_template+blend_shapes(shape,self.shapedirs)
  joints=vertices2joints(m.J_regressor,v_shaped)
  rot=batch_rodrigues(pose.reshape(-1,3)).reshape(n,-1,3,3)
  feature=(rot[:,1:]-torch.eye(3,dtype=dtype,device=device)).reshape(n,-1)
  v_posed=(feature@self.posedirs).reshape(n,-1,3)+v_shaped[:,self.ids]
  joints,A=self.rigid(rot,joints,m.parents,dtype=dtype)
  T=(self.weights.unsqueeze(0).expand(n,-1,-1)@A.reshape(n,-1,16)).reshape(n,-1,4,4)
  vh=torch.cat([v_posed,torch.ones(n,len(self.ids),1,dtype=dtype,device=device)],-1)
  vertices=(T@vh.unsqueeze(-1))[:,:,:3,0]
  lmk_faces=m.lmk_faces_idx.unsqueeze(0).expand(n,-1).contiguous()
  bary=m.lmk_bary_coords.unsqueeze(0).repeat(m.batch_size,1,1)
  if m.use_face_contour:
   dyn,db=find_dynamic_lmk_idx_and_bcoords(vertices,pose,m.dynamic_lmk_faces_idx,m.dynamic_lmk_bary_coords,m.neck_kin_chain,pose2rot=True)
   lmk_faces=torch.cat([lmk_faces,dyn],1);bary=torch.cat([bary.expand(n,-1,-1),db],1)
  landmarks=vertices2landmarks(vertices,self.faces,lmk_faces,bary)
  joints=torch.cat([joints,vertices[:,self.extra],landmarks],1)+t[:,None]
  return vertices[:,self.select]+t[:,None],joints
