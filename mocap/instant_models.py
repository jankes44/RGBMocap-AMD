"""Pinned public ONNX files; the registered MHR rig is shared with SAM."""
REV='fcde80ffe1181c946ef99251484c80083e8faede'
BASE='https://huggingface.co/momolesang/InstantHMR'
ASSETS=[dict(key=key,name=label,relative='instanthmr/'+name,url=BASE,
             minimum_bytes=size,download_url=f'{BASE}/resolve/{REV}/{name}',expected_sha256=digest)
    for key,label,name,size,digest in (
        ('instant_pose','InstantHMR Medium Fit2','instanthmr-medium-fit2.onnx',83250873,'47bc5b64616bb5993f579be6f92a8ed37b79ee0b0dcf4848d4922f4be43d33f3'),
        ('instant_body','InstantHMR MHR body graph','mhr-body.onnx',12676712,'eca2224d724f91b9e4f4bd7c86f6eafc74ab59ff0494bfb462e375cd04dac0fb'))]
KEYS=('yolo','instant_pose','instant_body','flow_mhr')
