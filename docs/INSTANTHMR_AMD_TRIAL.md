# InstantHMR AMD experiment — 2026-12-03

InstantHMR medium-fit1 ran successfully on the RX 7600 through ONNX Runtime
DirectML. This is a standalone native-MHR experiment, **not yet an RGB MoCap
dropdown workflow**. ExMR and GVHMR remain available normally. MHR's landmarks,
mesh and pose parameters must not be interpreted as SMPL-X animation.

## Reproducible local runtime

The tested source is [Naturalpad-studio/InstantHMR](https://github.com/Naturalpad-studio/InstantHMR),
commit `6b187eada5cf1deac6a2eaa1a85edcad7bfba660`, checked out in
`work/InstantHMR-source`. Keep its Apache-2.0 and SAM license files with it.
The adapter imports this checkout without changing its code.

The isolated `.venv-instanthmr-amd` uses Python 3.12.13 and
`onnxruntime-directml==1.24.4`, `numpy==2.5.5`, `opencv-python==5.1.0.95`,
`huggingface-hub==2.5.0`. ONNX 1.23.2 was used to inspect graphs.
Do not install upstream's CUDA ONNX Runtime into either AMD environment.

Model repository/revision, byte sizes and publisher SHA-256 values are in
`installer/instanthmr-trial-models.json`. Files are stored in
`models/instanthmr`. All three downloaded files matched their hashes.
The full test uses medium-fit1 and mhr-body only. Model weights are not in Git.

The repeatable developer entry point is:

```powershell
.venv-instanthmr-amd/Scripts/python.exe tools/benchmark_instanthmr_amd.py INPUT.mp4 NEW_OUTPUT_FOLDER
```

It refuses an existing output folder, copies the input, tracks the actor using
the existing AMD PyTorch/YOLO runtime in a separate process, then runs DirectML
with one-euro pose filtering. Output includes native MHR parameters, joints,
camera translations and a 448-frame mesh array for the tested clip. The default
DirectML adapter is device 0, tested on this single-GPU system; multi-GPU device
selection has not been validated. Provider profiling confirmed DML execution,
with some body-graph operations assigned to CPU. Automatic whole-session CPU
fallback is disabled. Sessions use sequential execution and disable memory
patterns as required by DirectML.

## Measured result and limitations

Same normalized 448-frame, 30 FPS clip: 42.543 seconds including fresh tracking,
model loading, decoding and native output writes. Tracking was 31.848 seconds;
model prediction calls totaled 7.409 seconds. All output poses/meshes were finite.
This timing excludes preview rendering, contact correction and FBX export.
The earlier optimized GVHMR timing includes correction and preview, so these
are explicitly different workflow scopes, not a pure model speed ratio.

Sampled projections follow the main poses. Pelvis-relative second differences
over matched major limb landmarks average 13.96 mm for InstantHMR versus
2.87 mm for corrected GVHMR FP16. This roughness proxy includes real motion,
uses different landmark definitions and is **not an accuracy score**.
There is no ground-truth motion capture for this clip.

The raw camera-relative root translation has no world/ground stabilization.
Normal GUI project loading, native MHR rig/FBX export, contact correction and
retargeting remain future integration work; do not advertise this experiment
as a drop-in replacement. The evidence supports fast previews as a promising
use, while GVHMR FP16 is the currently verified export workflow.

Private evidence: `work/instanthmr-dml-trial.json`,
`work/instanthmr-full.json`, `work/instanthmr-quality.json`;
results and comparison video: `projects/AMD-InstantHMR-15s`.
These user-derived files are intentionally excluded from Git.
