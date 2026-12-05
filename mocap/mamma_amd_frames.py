"""AMD bounded frame store and encoder batching for AMD experiments."""
from contextlib import contextmanager
from collections import OrderedDict
import os

@contextmanager
def direct_video_frames(pipeline_type,video_source_type,sam_video,progress):
 import torch,cv2,numpy as np
 from PIL import Image
 original_resolve=pipeline_type._resolve_sam_video_source;original_load=sam_video.load_video_frames;registered={}
 class Frames:
  def __init__(self,source,size,kwargs):
   self.source=source;self.shape=(len(source),3,size,size);self.cache=OrderedDict()
   self.mean=torch.tensor(kwargs.get('img_mean',(.485,.456,.406)))[:,None,None]
   self.std=torch.tensor(kwargs.get('img_std',(.229,.224,.225)))[:,None,None]
  def __len__(self):return self.shape[0]
  def __getitem__(self,i):
   if i in self.cache:self.cache.move_to_end(i);return self.cache[i]
   bgr=self.source.reader.read_bgr(i)
   if bgr is None:raise ValueError(f'Cannot decode frame {i}')
   with Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)) as im:
    with im.resize((self.shape[2],self.shape[3])) as resized:arr=np.array(resized)/255.
   x=torch.from_numpy(arr).permute(2,0,1).float();x-=self.mean;x/=self.std
   self.cache[i]=x
   while len(self.cache)>2:self.cache.popitem(last=False)
   return x
 def key(p):return os.path.normcase(os.path.abspath(os.fspath(p)))
 def resolve(self,frames,cam_data=None):
  if not isinstance(frames,video_source_type):return original_resolve(self,frames,cam_data)
  registered.clear();registered[key(frames.video_path)]=frames;return str(frames.video_path)
 def load(video_path,image_size,offload_video_to_cpu,async_loading_frames=False,compute_device=torch.device('cuda'),**kwargs):
  source=registered.get(key(video_path))
  if source is None:return original_load(video_path=video_path,image_size=image_size,offload_video_to_cpu=offload_video_to_cpu,async_loading_frames=async_loading_frames,compute_device=compute_device,**kwargs)
  assert offload_video_to_cpu
  bgr=source.reader.read_bgr(0);h,w=bgr.shape[:2]
  return Frames(source,image_size,kwargs),h,w
 pipeline_type._resolve_sam_video_source=resolve;sam_video.load_video_frames=load
 try:yield
 finally:pipeline_type._resolve_sam_video_source=original_resolve;sam_video.load_video_frames=original_load
