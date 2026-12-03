"""Experimental InstantHMR DirectML adapter for the pinned upstream checkout.

This produces native MHR data, not a supported RGB MoCap/SMPL project.
See docs/INSTANTHMR_AMD_TRIAL.md for setup and tested limitations.
"""
import sys,json,time,base64
from pathlib import Path
import numpy as np,cv2,onnxruntime as ort
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root/'third_party/InstantHMR'))
from instanthmr import InstantHMR
class AMDInstantHMR(InstantHMR):
 def __init__(self,path,device='dml',pose_filter=None,profile=False):
  options=ort.SessionOptions();options.enable_mem_pattern=False;options.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL;options.intra_op_num_threads=4;options.inter_op_num_threads=1;options.log_severity_level=3;options.enable_profiling=profile;options.profile_file_prefix=str(root/'work'/('instant-'+Path(path).stem))
  providers=[('DmlExecutionProvider',{'device_id':0}),'CPUExecutionProvider'] if device=='dml' else ['CPUExecutionProvider']
  if device=='dml' and 'DmlExecutionProvider' not in ort.get_available_providers():raise RuntimeError('No AMD DirectML provider')
  self.network=ort.InferenceSession(str(path),sess_options=options,providers=providers);self.network.disable_fallback();meta=self.network.get_modelmeta().custom_metadata_map
  self.input_size=int(meta.get('image_size',288));self.cliff_focal=meta.get('cliff_focal','true')=='true';self.n_crops=int(meta.get('crops',0));self.scales=tuple(float(v) for v in meta['crop_scales'].split(',')) if self.n_crops else (1.,)
  self.provider=self.network.get_providers()[0];self.focal=None;self.max_batch=1;self.pose_filter=pose_filter;self._binding=None
  self.body=ort.InferenceSession(str(root/'models/instanthmr/mhr-body.onnx'),sess_options=options,providers=providers);self.body.disable_fallback();self.faces=np.frombuffer(base64.b64decode(self.body.get_modelmeta().custom_metadata_map['mesh_faces']),'<i4').reshape(-1,3)
