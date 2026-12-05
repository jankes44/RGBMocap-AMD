"""AMD per-stage immutable observation plan, same projection/loss formula."""
import torch

class Projection:
 def __init__(self,pts2d,K,extrinsics,kind,visibility,clip,weight):
  from losses.losses import mse_loss,tukey_loss,huber_loss,geman_mcclure_loss
  self.losses={'mse':mse_loss,'tukey':tukey_loss,'huber':huber_loss,'geman_mcclure':geman_mcclure_loss};self.kind=kind;self.weight=weight;self.cameras=[]
  for i,obs in enumerate(pts2d):
   pred=weight*(obs[:,:,:2].sum(-1,keepdims=True)>0)
   if visibility is not None:pred=torch.clip(visibility[i][...,None],min=clip)*pred
   sigma=1
   if obs.shape[-1]==3:
    sigma=obs[...,2:]/2*512
    if sigma.min().item()>15:sigma=sigma/2.
    sigma=torch.clamp(sigma,min=1.,max=50.)
   self.cameras.append((obs[:,:,:2],extrinsics[i][:,:3,:3].permute(0,2,1),extrinsics[i][:,:3,3].unsqueeze(1),K[i].permute(0,2,1),pred,sigma))
 def __call__(self,points,weight):
  if weight!=self.weight:raise ValueError('Loss weight changed inside immutable stage')
  result=0
  for obs,r,t,K,pred,sigma in self.cameras:
   xyz=points@r+t;uv=xyz@K;uv=uv/uv[:,:,2][:,:,None]
   if self.kind=='mse':error=self.losses[self.kind](uv[:,:,:2],obs,weight=pred,uncertainties=2*sigma)
   elif self.kind=='huber':error=self.losses[self.kind](uv[:,:,:2],obs,weight=pred,uncertainties=sigma,delta=6.)
   elif self.kind=='geman_mcclure':error=self.losses[self.kind](uv[:,:,:2],obs,weight=pred,uncertainties=sigma,delta=8.)
   else:error=self.losses[self.kind](uv[:,:,:2],obs,weight=pred,uncertainties=sigma)
   if torch.isnan(error).any() or torch.isinf(error).any():error=torch.tensor(0).to(error.device)
   result=result+error/len(self.cameras)
  return result
