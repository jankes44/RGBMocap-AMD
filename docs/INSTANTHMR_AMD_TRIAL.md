# InstantHMR on AMD — 2026-12-03

InstantHMR is an experimental GUI workflow with contact correction, native MHR
preview and Generic FBX skeleton export. ExMR, GVHMR FP16 and GVHMR FP32 remain
separate choices with separate results. GVHMR FP16 remains the better quality
recommendation on the tested clip: InstantHMR is faster but has residual crouched
pose bias and foot sliding.

## Install and use

1. Complete **Setup_AMD.cmd** and close the editor.
2. With Git installed and on PATH, double-click **Setup_InstantHMR_AMD.cmd**.
   This installs a separate DirectML environment, pinned upstream source and
   hash-verified public ONNX files, then runs actual inference.
3. Launch **RGBMoCapAMD-GUI.cmd**, choose **InstantHMR**, then **Model Manager**.
   Required rows are YOLO, Medium Fit2, the MHR body graph and the registered
   **SAM Body Geometry / MHR** asset (`mhr_model.pt`). Import an approved asset
   if absent. InstantHMR does not use the SAM feature checkpoint, SMPL-X or MANO.
4. Open a single-person, fixed-camera video, reconstruct, preview and export.
   **Motion Correction** and **Apply Correction** work with the native rig.
   The comparison uses **Strong** correction. Normal remains the app default;
   Strong can alter poses more and is not universally better.

The input range is 4–1800 frames at 30 FPS (up to 60 seconds). Only a 448-frame
clip has full local validation. Moving-camera stabilization, multi-person
reconstruction, native BVH, Blender bundles and mannequin retargeting are not
implemented for InstantHMR. Export offers Generic FBX. Model licenses and access
requirements remain separate from this code.

## Processing and quality

The default is **medium-fit2** (two crops) with upstream one-euro filtering.
Before geometry preparation, the adapter fixes identity shape/scale to the clip
median and applies a symmetric 9-frame, degree-2 Savitzky–Golay filter to unwrapped
pose angles and root translation. Short clips use a smaller odd window; fewer
than five frames skip this extra filter. Mesh and bones come from the same
filtered native parameters. Original means before contact correction, but already
filtered; inference parameters are preserved separately in `motion.npz`.

The rig has **127 native joints**, not the model's 70 landmark predictions.
Contact correction maps anatomical roles to the shared solver, validates the
leg chains and rebakes native skeleton and mesh. Extra spine/foot joints make
this an approximate anatomical bridge. It cannot repair bad pose estimation.

Flat-ground contacts now use the model's 2D foot observations to distinguish
stationary feet from unreliable monocular 3D translation. Velocity is normalized
by tracked person height, with separate entry/release thresholds. Height and
flight checks remain active. Image-confirmed support removes horizontal root
drift before the anatomical solve; actual image-observed foot travel is released.
Out-of-frame or invalid observations fall back to the existing 3D detector.
Manual timings retain precedence. No other model's contacts or clip-specific
frame numbers are used. Multi Level retains its existing geometric detector.

On the same fit2 output, filtering reduced pelvis-relative joint second-difference
magnitude from **10.11 to 3.15 mm** on average (about 69%). Corrected roughness
fell from 10.64 to 3.38 mm. This metric includes real motion and is not an accuracy
score. Detected-contact sole-speed p95 was **0.226 m/s** with Normal correction
and **0.172 m/s** with Strong. These use each solver's detected contact intervals;
they are not whole-clip slip or ground-truth scores. Residual foot motion and
crouching remain. At one examined frame, InstantHMR estimated about 73 degrees
of knee flexion before correction, versus about 59 degrees in GVHMR. Two crops
did not resolve that pose bias. There is no ground-truth accuracy evaluation.

Those historical residual-speed measurements hid false unlocks. In the fixed
standing evaluation window (frames 0–227), the image-contact/root-stabilization
fix reduced ankle-speed p95 from **1.82/1.53 to 0.084/0.067 m/s** (left/right),
including unlocked frames. Early locks are continuous and release at visible
steps. Later feet leave the image, so their contact timing remains uncertain.
Synthetic checks cover real steps, raised feet, jumps, missing observations,
manual overrides and preservation of motion outside observed support. Full
GUI reconstruction with this fix took **78.402 seconds**; correction, playback
and corrected FBX roundtrip passed. This is still experimental motion estimation.

Native mesh conversion matched upstream body output within 1.3 micrometres on
eight checked frames. Corrected FBX reimport in Blender 4.5 passed 127 bones and
all 448 frames, matching saved joint positions within 3 micrometres. This verifies
conversion/export, not motion quality.

## Reproducibility

Source: [Naturalpad-studio/InstantHMR](https://github.com/Naturalpad-studio/InstantHMR),
commit `6b187eada5cf1deac6a2eaa1a85edcad7bfba660`, installed in ignored
`third_party/InstantHMR`. Keep its Apache-2.0 and SAM license files with it.
The adapter imports this checkout without changing its code.

The isolated `.venv-instanthmr-amd` uses Python 3.12.13 and
onnxruntime-directml 1.24.4. The 25-wheel set is hash-pinned in
`installer/instant-amd-runtime-lock.json`. Model revision, sizes and hashes are
in `installer/instanthmr-trial-models.json`. ROCm and DirectML inference run in
separate processes. Do not install upstream CUDA ONNX Runtime over either.
DirectML adapter 0 was tested on a single-GPU RX 7600. Profiling confirmed DML
execution with some CPU body operations; whole-session CPU fallback is disabled.
Multi-GPU selection is unverified. Setup retry passed; this optional setup has
not been tested on a fresh Windows installation.

Earlier standalone fit1 inference took 41–43 seconds, excluding correction and
native preview. The first integrated fit1 run took 81.540 seconds but its motion
quality was rejected. See [final measurements](AMD_PERFORMANCE.md) for the final
fit2/filtering workflow; these timings have different scopes.

Private evidence: `work/instant-quality-followup.json`, `work/instant-final-gui.json`,
`work/instant-final-fbx-verification.json`. The local comparison workspace is
`projects/AMD-final-model-comparison`. The newer contact-fix comparison is
`projects/AMD-InstantHMR-contact-fix`; evidence is in `work/instant-contact-*`
and `work/contact-fixed-timeline-*.png`. Videos, weights and outputs stay out of Git.
