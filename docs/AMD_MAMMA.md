# MAMMA on AMD

Select **MAMMA (AMD Optimized)**, then use **File > Open Video** to select
two or more camera videos of the same performance. Cameras must stay fixed.
The videos must already be synchronized; this integration does not record
cameras or automatically synchronize separate recordings. Automatic synchronization
is tracked in [issue #1](https://github.com/jankes44/RGBMocap-AMD/issues/1).

Choose **Manual Camera Data** and import calibration, or select
**Automatic (no calibration board)** after installing both camera models.
Automatic calibration estimates geometry and uses Reference Height for scale;
it is not equivalent to measured calibration. Use overlapping views with
visible, textured backgrounds and a level floor. On AMD, background depth planes
supply floor orientation when spatial, camera and time holdouts agree. GeoCalib
remains a separately checked fallback. Camera samples span the take; visible
surface tracks across every frame validate reprojection, positive depth and
useful triangulation angles. Poor or inconsistent geometry is rejected.
Neither the supplied sample calibration nor a calibration board is used for
inference. Reference Height still supplies approximate metric scale; predicted
floor orientation does not measure absolute floor height.
Manual input requires undistorted video, pinhole intrinsics, world-to-camera
extrinsics in metres, and a Z-up world. See [MAMMA](MAMMA.md) for the format.

Set People (0 means automatic), trim the common timeline, and press
**Reconstruct 3D**. The stages are video preparation, person masks, surface
landmarks, camera estimation/import, 3D fitting, and correction/preview.
Completed results have their own generation folder. Cancelled or failed work
does not replace the displayed result. Matching verified inference can be reused.

The RX 7600 profile uses SAM BF16 with supported fast attention and a two-frame
CPU cache; surface landmarks FP16 batch 1; fitting FP32 with exact vertex
selection, grouped skeleton calculations and cached camera observations.
The faster partial-mesh fitting path is restricted to one person and compatible
losses. Final output is a full mesh. Other cases retain the full geometry path.
Solver iteration limits and early stopping remain unchanged.

Native MAMMA hand/finger poses are fitted. This is not a HandFlow pass, and it
does not imply detailed finger accuracy at low image resolution. No dedicated
facial expression pass is included in MAMMA reconstruction.

## Runtime maintenance

The local AMD environment is explicitly registered in
`.setup/mamma-amd-runtime.json`, separately from the upstream NVIDIA receipt.
The configured interpreter, engine, SAM source and helper code are checked.
Do not delete the configured folders or replace packages in another runtime.
The registered provider assets and engine remain private and are not shipped.

`tools/configure_mamma_amd.py` validates an already prepared AMD environment;
it is not a clean-install downloader. It runs ROCm operations and geometry
checks before registration. The upstream `Setup_MAMMA.cmd` remains the NVIDIA
installer and must not be used to repair this AMD runtime.

See [AMD performance](AMD_PERFORMANCE.md) and [current validation state](team/state.md)
for measured timings, completed tests and remaining limitations.

## Validation on this PC

A fresh two-camera, 101-frame reconstruction started with the GUI button took
4m28s on the RX7600. Playback, camera switching, motion correction and corrected
FBX export passed. The test project is `projects/AMD-MAMMA-GUI-Fresh`.

Automatic calibration passed on two real scenes on this PC:

- Indoor dome: two cameras, 101 frames. Complete automatic reconstruction passed
  in 303.5 seconds; final start/middle/end camera validation passes all frames.
  Relative camera rotation error is about 2 degrees against supplied calibration.
  Fresh GUI-button reconstruction passed in4m51s, including21.7s calibration.
  Playback and switching both camera previews passed. MAMMA AMD uses Automatic
  resource routing; forcing CPU offload exceeded RAM on this16GiB PC. Resource
  Safety remains enabled. The final loader recheck preserved camera estimates.
- Outdoor interaction: four cameras, two people, 426 frames. Calibration took
  66.3 seconds including process startup. All frames passed geometry checks;
  median reprojection errors were 1.14–2.50 pixels at 1920×1080. Relative camera
  rotation errors were at most 1.10 degrees, floor direction errors 0.50–0.76
  degrees. Reference cameras were used only for evaluation. The full two-person
  motion fit was stopped at the user's request to prioritize GUI verification;
  this is not a completed outdoor motion-result test. Final camera-only recheck
  took39.2s and produced identical camera estimates after the loading changes.

GeoCalib alone failed on the dome scene on both CPU and AMD. Its checks were not
loosened. The new depth-based orientation has separate spatial and multi-view
validation. Six CPU tests cover clean/outlier planes, rejected walls/missing or
nonplanar depth, missing/conflicting observations, bad reprojection and duplicate
view geometry. This is approximate calibration, not measured rig accuracy.

The local GeoCalib registration tool is `tools/configure_mamma_amd_camera.py`;
it verifies existing source/weights with actual GPU image calibration. It is not
a general camera installer. This local runtime does not make the NVIDIA setup
command compatible with AMD.
