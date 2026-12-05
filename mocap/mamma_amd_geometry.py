"""AMD feasibility prototype: bounded point/triangle distance and winding sign."""
import torch

def signed_distance(points,triangles,point_chunk=64,face_chunk=512):
 closest_batches=[];sign_batches=[]
 with torch.no_grad():
  for p,t in zip(points.detach(),triangles.detach()):
   closest_parts=[];sign_parts=[]
   for q in p.split(point_chunk):
    best=torch.full((len(q),),float('inf'),device=q.device);closest=torch.zeros_like(q);winding=torch.zeros_like(best)
    for tri in t.split(face_chunk):
     a,b,c=tri.unbind(1);ab=b-a;ac=c-a;ap=q[:,None]-a
     d00=(ab*ab).sum(-1);d01=(ab*ac).sum(-1);d11=(ac*ac).sum(-1)
     d20=(ap*ab).sum(-1);d21=(ap*ac).sum(-1);den=d00*d11-d01*d01
     v=(d11*d20-d01*d21)/den.clamp_min(1e-20);w=(d00*d21-d01*d20)/den.clamp_min(1e-20)
     plane=a+v[...,None]*ab+w[...,None]*ac
     inside=(v>=0)&(w>=0)&(v+w<=1)&(den>1e-20)
     dist=((q[:,None]-plane)**2).sum(-1).masked_fill(~inside,float('inf'));near=plane
     for x,y in [(a,b),(b,c),(c,a)]:
      edge=y-x;f=((q[:,None]-x)*edge).sum(-1)/(edge*edge).sum(-1).clamp_min(1e-20)
      cp=x+f.clamp(0,1)[...,None]*edge;d=((q[:,None]-cp)**2).sum(-1);select=d<dist
      near=torch.where(select[...,None],cp,near);dist=torch.minimum(dist,d)
     d,idx=dist.min(-1);cp=near[torch.arange(len(q),device=q.device),idx];take=d<best
     closest=torch.where(take[:,None],cp,closest);best=torch.minimum(best,d)
     r0=a-q[:,None];r1=b-q[:,None];r2=c-q[:,None];n0=r0.norm(dim=-1);n1=r1.norm(dim=-1);n2=r2.norm(dim=-1)
     num=(r0*torch.linalg.cross(r1,r2)).sum(-1)
     denom=n0*n1*n2+(r0*r1).sum(-1)*n2+(r0*r2).sum(-1)*n1+(r1*r2).sum(-1)*n0
     winding+=(2*torch.atan2(num,denom)).sum(-1)/(4*torch.pi)
    closest_parts.append(closest);sign_parts.append(torch.where(winding<.5,1.,-1.))
   closest_batches.append(torch.cat(closest_parts));sign_batches.append(torch.cat(sign_parts))
 closest=torch.stack(closest_batches);sign=torch.stack(sign_batches)
 distance=(points-closest).norm(dim=-1)*sign
 return distance,distance<0

def connected_components(mask):
 import cv2,numpy as np
 labels=[];counts=[]
 for m in mask.detach().cpu().numpy()[:,0]:
  _,lab,stats,_=cv2.connectedComponentsWithStats(m.astype(np.uint8),connectivity=8)
  areas=stats[:,cv2.CC_STAT_AREA].copy();areas[0]=0
  labels.append(lab);counts.append(areas[lab])
 return (torch.from_numpy(np.stack(labels)[:,None]).to(mask.device),torch.from_numpy(np.stack(counts)[:,None]).to(mask.device))
