"""AMD same-formula SMPL kinematics, avoiding GPU scalar parent reads."""
import torch
import torch.nn.functional as F
from smplx.lbs import transform_mat

class Kinematics:
 def __init__(self,parents,grouped=True):
  self.parents=parents;self.python_parents=parents.cpu().tolist();self.grouped=grouped
  levels=[[0]];depth=[0]
  for i,p in enumerate(self.python_parents[1:],1):
   if not 0<=p<i:raise ValueError('Non-topological skeleton')
   d=depth[p]+1;depth.append(d)
   while len(levels)<=d:levels.append([])
   levels[d].append(i)
  self.groups=[];order=[0]
  for previous,current in zip(levels,levels[1:]):
   slots=[previous.index(self.python_parents[i]) for i in current]
   self.groups.append((torch.tensor(current,device=parents.device),torch.tensor(slots,device=parents.device)))
   order.extend(current)
  self.inverse=torch.tensor([order.index(i) for i in range(len(order))],device=parents.device)
 def __call__(self,rot,joints,parents=None,dtype=torch.float32):
  joints=joints.unsqueeze(-1);relative=joints.clone();relative[:,1:]-=joints[:,self.parents[1:]]
  local=transform_mat(rot.reshape(-1,3,3),relative.reshape(-1,3,1)).reshape(-1,joints.shape[1],4,4)
  if self.grouped:
   levels=[local[:,:1]]
   for ids,slots in self.groups:levels.append(levels[-1][:,slots]@local[:,ids])
   transforms=torch.cat(levels,dim=1)[:,self.inverse]
  else:
   chain=[local[:,0]]
   for i,p in enumerate(self.python_parents[1:],1):chain.append(chain[p]@local[:,i])
   transforms=torch.stack(chain,dim=1)
  posed=transforms[:,:,:3,3]
  relative=transforms-F.pad(transforms@F.pad(joints,[0,0,0,1]),[3,0,0,0,0,0,0,0])
  return posed,relative

def install(grouped=True):
 import smplx.lbs as lbs
 cache={}
 def forward(rot,joints,parents,dtype=torch.float32):
  key=(parents.data_ptr(),str(parents.device))
  if key not in cache:cache[key]=Kinematics(parents,grouped)
  return cache[key](rot,joints,dtype=dtype)
 lbs.batch_rigid_transform=forward
