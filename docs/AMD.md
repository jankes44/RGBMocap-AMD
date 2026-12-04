# Windows AMD setup and validation

## Install

Extract the repository to a writable folder on a local drive, then double-click
**Setup_AMD.cmd**. A short path is preferable; paths containing spaces are
included in the clean-folder test. Do not use the upstream install.cmd or
update.cmd for AMD. Close this installation's GUI before rerunning setup.

The AMD setup downloads and verifies a private Python 3.12.13 through pinned
uv, builds `.venv-amd`, installs the reviewed package set from
`installer/amd-runtime-lock.json`, adds FFmpeg/ffprobe and the checked-in Python
3.12 CPU correction module, then runs GPU math, torchvision NMS and application
import checks. It does not change system Python, drivers or CUDA profiles.
Package URLs, sizes and SHA-256 values are pinned; interrupted downloads can
resume and completed files are rechecked on retry. Setup must finish with a
successful verification before it writes `.setup/amd/installed.json`.

Allow at least 25 GiB free for setup and additional space for model downloads,
video projects and caches (60 GiB free is a useful starting allowance). Windows
x64, an AVX-capable CPU, OpenGL 4.3 graphics, a compatible AMD driver and the
Microsoft Visual C++ x64 Redistributable are prerequisites. If the latter is
missing, setup directs you to Microsoft's installer. No compiler is needed.
Windows 11 is the intended platform; the tested Windows 10 configuration is
experimental. Install current drivers from AMD if the GPU check fails; the
setup never installs drivers automatically.

Double-click the **RGB MoCap AMD** desktop shortcut after setup. If that shortcut
already belongs to another installation, it is preserved and the new shortcut
is placed in the new app folder. RGBMoCapAMD-GUI.cmd also launches the editor.
`Setup_AMD.cmd --no-shortcut` is available for unattended verification.

## GPU profiles

The tested RX 7600 profile now uses FP16 for GVHMR's ViTPose/HMR2 feature
forwards, with FP32 temporal motion. The 448-frame test fell from 4m44s to
2m14s including correction/preview. See [measurements](AMD_PERFORMANCE.md).
InstantHMR has a separate [DirectML setup and GUI workflow](INSTANTHMR_AMD_TRIAL.md).
Run **Setup_InstantHMR_AMD.cmd** after the base setup, with the editor closed
and Git on PATH. It preserves the separate ROCm environment. The registered
MHR geometry asset is required; the SAM feature checkpoint is not.

| GPU family | Package architecture | Validation |
| --- | --- | --- |
| RX 7600 / 7600 XT | gfx1102 | RX 7600 tested; XT untested |
| RX 7700 XT / 7800 XT | gfx1101 | Candidate profile; hardware untested |
| RX 7900 XT / XTX / GRE | gfx1100 | Candidate profile; hardware untested |
| RX 9060 XT | gfx1200 | Candidate profile; hardware untested |
| RX 9070 / XT / GRE | gfx1201 | Candidate profile; hardware untested |

Profiles use AMD's versioned Windows packages from
https://stable.repo.amd.com/rocm/whl-next/ . Package availability is not proof
that ExMR works on every listed card. Setup refuses unmatched mobile, older
and integrated GPUs and ambiguous mixed-architecture configurations instead of
installing CUDA or silently falling back to CPU. GPU verification must pass on
the actual card. The runtime package set is torch 2.15.0+rocm10.2.0,
torchvision 0.29.2+rocm10.2.0 and ROCm packages 10.2.0.

## Obtain model files

Open **Model Manager** with **ExMR** selected. **Download All** fetches missing
public assets for that workflow, including ExMR, Sapiens and HaMeR. Downloads
are checked by the existing importers and hash pins. Optional person-discovery
weights may also appear; they are not necessary for the single-person test.

Three manual sources remain. The Model Manager rows contain download links
and **Import** actions:

- **SMPL-X Neutral:** register at https://smpl-x.is.tue.mpg.de/ and obtain
  `models_smplx_v1_1.zip`. Extract it and import
  `models/smplx/SMPLX_NEUTRAL.npz`. Select the NPZ, not the ZIP or PKL variant.
- **MANO Right:** register at https://mano.is.tue.mpg.de/ and obtain
  `mano_v1_2.zip`. Extract it and import `mano_v1_2/models/MANO_RIGHT.pkl`.
- **SAM 3D Body:** request access to
  https://huggingface.co/facebook/sam-3d-body-dinov3 . Download and import
  `model.ckpt`, `model_config.yaml` and `assets/mhr_model.pt` into their
  corresponding rows. Already-owned compatible files can also be imported;
  the importer rejects mismatched pinned files.

Each user must obtain access and accept the model providers' terms themselves.
This repository does not bundle registered models, credentials or checkpoints.
An installed runtime is not yet a ready-to-reconstruct model installation.

When required rows are Ready, open a short video with one clearly visible
person. Use Static Camera and the selected Low Memory mode. Keep Resource
Safety enabled and close unused memory-heavy apps. Reconstruct, preview, then
export FBX. Contact correction is available without a compiler.

## GVHMR body workflow

The AMD **AI Motion Model** selector offers **ExMR**, **GVHMR FP16**,
**GVHMR FP32** and **InstantHMR**. Switching
models keeps separate results inside the same project. Other workflows are
hidden in the AMD selector and retained in source for future adaptation; the
standard CUDA selector is unchanged.

For GVHMR, rerun **Setup_AMD.cmd** after updating, select either GVHMR option and use
**Model Manager > Download All**. Its body workflow requires GVHMR, HMR2 and
ViTPose checkpoints, shared YOLO tracking and the registered **SMPL-X Neutral**
file. It does not need SAM 3D Body, Sapiens, MANO or HaMeR. Setup obtains the
small hash-pinned GVHMR inference support files separately from checkpoints.

This AMD route uses a static camera. FP16 uses mixed-precision ViTPose/HMR2
features on the tested RX 7600 profile, keeping temporal inference and CPU
decoding FP32. FP32 retains the original feature precision. Other untested
hardware profiles retain FP32 even with the FP16 choice. **HTD Refine** remains disabled. Optional **FootMR** ankle refinement is now
available on AMD; see below. **Motion Correction**, preview and export remain available.

### Optional HandFlow finger tracking

Update and rerun **Setup_AMD.cmd**, choose **GVHMR FP16** or **GVHMR FP32**,
then tick **HandFlow** and use **Model Manager > Download All** for its missing
weights. Import the registered **MANO Right** file if it is not already ready.
HandFlow also needs HaMeR, its configuration/mean parameters, the hand detector,
and HandFlow weights/statistics. Setup installs the pinned inference packages;
no separate training runtime is needed.

Click **Reconstruct 3D** to add fingers. The checkbox selects the corresponding
preview/export; ticking it alone does not run inference. Existing body results
are reused when current. HandFlow retains GVHMR body motion except the two wrist rotations and writes a
separate finger variant, with its own correction and FBX export. Turning it off
selects the body-only result again. It defaults off for new AMD work because it
adds processing time; saved selections are retained.

On AMD, the HandFlow option preserves visible finger detail from HaMeR, with
centered rotation smoothing (60 ms Gaussian width). Weak detections blend toward
HandFlow; missing detections retain its temporal prediction. Smoothing does not
cross missing detections and does not change the existing finger policy. This
reduces premature finger curling and jitter in the tested gesture clip, but
detector confidence is not a guarantee of correct finger pose. Fast gestures can
still be softened. The standard CUDA HandFlow path is unchanged.

On AMD, enabling HandFlow also uses HaMeR wrist orientation, converted from
camera space into each forearm's local frame. Weak or missing hand observations
fall back to GVHMR. There is no separate wrist checkbox. This fixes palm direction
in the tested palms-together passage; it does not move the arms or force the
palms into contact. Existing projects need **Reconstruct 3D** once.
The previous finger algorithm and its smoothing are unchanged.

After updating, use **Reconstruct 3D** once to generate the new finger result;
existing saved animation does not change merely by opening it.

The tested RX 7600 profile uses FP16 HaMeR image features with FP32 hand-head,
geometry and temporal inference. Other hardware retains FP32. HandFlow does not
use experimental fast attention. Empty parameter initialization reduces its
checkpoint-loading RAM peak; Resource Safety and OOM batch recovery remain on.
See [measured performance](AMD_PERFORMANCE.md). Finger estimates can still be
wrong when hands are small, blurred or hidden; this is not validated sign-language
capture.

HTD refers to temporal body refinement and remains disabled on AMD. FootMR
refines feet/ankles and is optional. Neither is required for HandFlow or Motion
Correction.

### Body smoothing

For subtle body jitter in GVHMR or ExMR, enable **Motion Correction > Body
Smoothing**, choose **40, 60 or 80 ms**, and click **Apply Correction**. Higher
values smooth more but may soften fast movements. Existing projects default to
40 ms. The option is off by default and
saved per project/model. The offline centered filter smooths body rotations and
root movement before contacts are solved; it does not rerun inference or change
finger pose channels, body shape or face capture. Hands follow the smoothed arms.
Keep Enable Correction on to view/export the processed result. To undo, uncheck
Body Smoothing and Apply Correction again; the original prediction stays intact.
CLI: `correct ... --body-smoothing --body-smoothing-ms 60` or
`--no-body-smoothing`. Changing the selector alone keeps the last processed
preview visible until Apply Correction finishes.

### Face capture alongside body and fingers

Enable **Track Face** on a prepared project. It starts CPU face capture without
rerunning body or finger inference. The first use automatically downloads the
hash-pinned MediaPipe packages and model into a separate cache; it does not
replace packages in the AMD environment. Later captures reuse that runtime.

Enable **Animate Face** (on by default) to deform the default SMPL-X character's
face from the saved capture. **Face Overlay** separately displays contour lines.
Neither changes the saved body or finger motion. Disable Animate Face to restore
the original mesh. This local rig uses 100 native expression shapes plus jaw and
two eyelid controls; it fits captured landmarks and is an approximate expression
reconstruction, not a fully calibrated production facial rig. It adds no teeth,
tongue or iris assets. Unseen body parts still use the body model's predictions.

In **Generic FBX** export, enable **Export Face** and **Facial Rig Mesh** to include
the skinned character and its 103 animated shape keys. Keep **Smooth Face** on.
Turn off armature-only **FBX Compatibility** and the inserted reference frame.
Other target rigs, BVH and Blender bundle export do not support this option.
Without Facial Rig Mesh, Export Face still writes TXT or Live Link CSV sidecars.
The facial shapes use native names, not an ARKit-52 retargeting convention.

Facial mesh export requires Blender (tested with 4.5 LTS). The managed runtime,
standard Blender 4.5 installation and PATH are discovered automatically. For a
custom location, set `RGBMOCAP_BLENDER` to `blender.exe`, or set
`blender_executable` in local `config/local.json`. Registered model geometry and
generated exports stay local; redistribution remains subject to model terms.
FBX reimport in Blender preserved all 271 frames, body/finger bones and 103 facial
controls in the signing test. The exported skinned body does not bake every
per-frame SMPL-X pose corrective. Other applications and multiple actors have
not been validated for this new mesh export.

The tested 9-second signing clip captured all 271 working frames in 10.09 seconds
on the CPU after setup. Mouth and blink channels varied, and both export formats
matched the smoothed playback values and timing. Detection coverage is not an
accuracy guarantee. `tongueOut` is unsupported and remains zero. See the
[face capture guide](USER_GUIDE.md#face-capture) for calibration and import steps.

## Troubleshooting and updates

- Failed download: rerun Setup_AMD.cmd. Verified files are reused; interrupted
  package downloads resume when supported. Do not delete models or projects.
- GPU check failure: inspect `.setup/amd/setup.log` and the error on screen.
  Confirm a matching GPU/driver. Only RX 7600 has end-to-end testing here.
- Startup failure: see `cache/amd-gui.log`; the AMD launcher also shows a dialog.
- Low RAM: close unused applications; leave Resource Safety enabled. Setup
  verification does not prove a long capture will fit in memory.
- Runtime files blocked by Windows application controls: use the upstream
  [installation troubleshooting guide](USER_GUIDE.md#installation-verification-and-repair).
  This setup does not disable OS security features.
- Update source with a normal Git fast-forward pull after preserving local
  changes, then rerun Setup_AMD.cmd. The upstream update.cmd is CUDA-specific.
  ZIP users can install a new extracted copy and import their existing model
  files. Keep projects and models backed up; do not overwrite user data.

The reviewed package combination retains one known metadata conflict:
pyrender 0.1.45 requests PyOpenGL 3.1.0, while the verified GUI uses 3.1.10.
Packages are installed without dependency re-resolution from the exact lock;
imports and rendering are tested separately. The observed requirements snapshot
is historical evidence, not the installer input.

## Validation — 2026-12-03

RX 7600 / 8 GB VRAM, Ryzen 5 5500 / 16 GB RAM, Windows 10 Home 19045.
Existing installation: real 30-frame static-camera CLI and GUI reconstruction,
playback, correction, and FBX export/reimport passed. Blender 4.5 found 65 bones
and 30 finite, changing animated frames. This validates operation, not motion
accuracy, other GPUs or long-video reliability.

Clean-folder runtime test: a fresh source checkout in a path containing a space,
with no copied Python environment, independently downloaded Python and all 106
pinned packages. Setup passed FP32/FP16 matrix multiplication and convolution,
attention, GPU NMS, correction import, FFmpeg and GUI/ExMR imports. Cached retry
passed, including a profiler check that the experimental flash-attention kernel
actually executed. The existing desktop shortcut remained byte-identical;
the new installation received its own app-folder shortcut.

Existing licensed model files were imported into that independent runtime.
It reconstructed a fresh 448-frame / 14.93-second static-camera project in
324.096 seconds, including correction and preview preparation. Clean-runtime
GUI playback and corrected FBX export/reimport passed; the final project was
also opened and exported from the main installation. Blender 4.5 verified 65
bones and all 448 animated frames finite. The CPU correction module was rebuilt
independently in the clean folder and passed 15 body-contact tests. The final
targeted suite passed 53 tests, including AMD/CUDA queue routing.

This uses the existing host driver and OS prerequisites, not a clean Windows
installation. See [performance measurements](AMD_PERFORMANCE.md) for batch,
precision, other-stage comparisons and numerical differences.

## Implementation and native rebuild

`RGB_MOCAP_BACKEND=rocm` selects the opt-in profile. The GUI checks Torch in a
child process so it does not retain inference memory. Unsupported worker stages
fail explicitly. Sapiens uses strict per-tensor GPU checkpoint loading; SAM and
HaMeR initialize on GPU to reduce host RAM peaks. Modified loader/runtime hashes
enter ExMR cache identities. On the tested gfx1102 runtime, scoped experimental
attention accelerates Sapiens and SAM while preserving their existing precision
and batches (4 and 8 respectively). AMD ExMR phases run in separate processes
to avoid a measured SAM slowdown after Sapiens in a shared worker. HaMeR and
motion precision are unchanged. Standard CUDA profiles are preserved.

Restart the editor after updating so its queue uses the new routing. Existing
projects remain available; changed processing identities may require rebuilding
cached stages when explicitly reconstructing again.

Correction is a CPU module built from the included modified Kimodo source.
Its ABI, hash, compiler and notices are under `prebuilt/motion-correction-amd/`.
To rebuild, use `.venv-amd\Scripts\python.exe tools\build_amd_correction.py`
in an x64 Visual Studio developer terminal with CMake and Git installed.
No NVIDIA GPU or CUDA toolkit is needed for this module.

See [project state](team/state.md) for milestones and remaining work.

## GVHMR validation — 2026-12-03

The updated setup passed in the existing separate clean-test runtime, adding
five pinned packages and eight GVHMR support assets (111 runtime packages).
A fresh 448-frame Low Memory project completed in 284.274s, including
correction and preview preparation. Compared with ExMR's 324.096s, that is
39.822s / 12.3% less time. Corrected FBX reimport passed Blender 4.5 with 65
bones and all 448 finite animated frames. Main-installation GUI playback had
zero video/mesh frame difference and no rendering errors. The model dropdown
and switching passed real-window unit checks; the user stopped the final
manual desktop check. Targeted tests: 95 passed, 1 skipped, 46 subtests passed.


## HandFlow wrists and optional hand smoothing

With HandFlow enabled, AMD GVHMR uses hand observations for wrist orientation
as well as fingers. The AMD matcher considers handedness and chooses distinct
hand detections, avoiding proximity-driven swaps when hands cross. Wrist fusion
rejects locally unsupported rotation flips and stabilizes confidence transitions;
brief compatible gaps may be interpolated. This is not a guarantee of correct
occluded anatomy or palm contact: overlapping hands remain difficult.

Under Motion Correction, **Hand Smoothing** adds optional wrist and finger
smoothing at **40, 60 or 80 ms**. It is off by default. Choose a strength and
click **Apply Correction**; no AI inference is required for changing smoothing.
Higher strengths can soften fast signs. Body smoothing is a separate control.
The selected corrected preview and FBX export use the same filtered motion.

Older HandFlow results need **Reconstruct 3D** once for the revised assignment
and wrist policy. Original project files are not automatically regenerated.


### Crossed-hand placement and face smoothing

When detected hands overlap, AMD HandFlow also makes a bounded shoulder/elbow
adjustment toward the hand model's image-space wrist positions. Finger poses and
world-space hand orientation are retained. The adjustment keeps GVHMR's inferred
depth; it is not a new depth estimator or a hand collision/contact solver. It can
improve crossed wrists without forcing a predefined X gesture. A reconstruction
updates older hand observations for this placement step.

**Face Smoothing** sits below Track Face. Enable it, choose 40/60/80 ms and click
**Apply Face**. It updates preview and smoothed facial exports without retracking
or rerunning body correction. The setting belongs to the source face archive
(shared by its actors). Default is off, preserving the existing light filter.
The extra filter rejects isolated expression/landmark spikes and blends back
from held expressions after detection gaps. Eye channels skip expression-spike
rejection to retain genuine blinks; all channels receive the selected smoothing.
Stronger filtering can soften speech and fast expressions. Occluded expressions
may still be wrong or held. Keep **Smooth Face** checked in export to match
preview; unchecking it deliberately exports the raw captured expressions.

### Hand depth separation and palm contact

With AMD HandFlow and Motion Correction enabled, **Apply Correction** now also
runs a bounded hand-interaction pass after body/hand smoothing. Confident
crossing hands retain a stable body-inferred front/back order over each overlap
interval, with up to 6 cm of total surface separation. Sustained nearby,
opposing palms are aligned and brought into surface contact using fixed-length
arm IK. Finger joint angles are retained; shoulders, elbows and wrists may move.
The selected corrected preview and FBX use the same result. No new model
weights or reconstruction are needed for existing current HandFlow observations.

This is geometric cleanup, not a new image-based depth estimator. It cannot
guarantee which hidden hand is truly in front, and small thumb/finger collisions
can remain. The palm constraint deliberately avoids separating the entire hands
just because one inferred thumb protrudes. Raw HandFlow results remain available;
turning off Motion Correction bypasses this pass. CUDA workflows are unchanged.

### Horizontal drift correction for dancing in place

On AMD ExMR/GVHMR, Motion Correction includes **Drift Correction** with an
adjustable **0–100%** strength. It is off by default. Change the percentage and
click **Apply Correction**; no AI reconstruction is needed. The corrected
preview and export share the result.

This removes a slow horizontal root-position trend (one-second Gaussian scale)
while retaining faster weight shifts. 0% retains the original travel; 100%
removes net horizontal travel before contacts. Height, heading, body rotations
and fingers are unchanged by this step; the subsequent contact solver may adjust
legs/root as usual. Foot contact targets are rebuilt on the adjusted trajectory.
This is a user-selected in-place assumption, not measured camera recovery: it
can remove deliberate walking or travel. Use a lower percentage or disable it
for moving performances. Original inference files remain untouched.


### GVHMR background camera estimation and video overlay

AMD GVHMR FP16/FP32 now estimate camera rotation from the working video's
background during **Reconstruct 3D**, automatically. No extra weights are
needed. Registered actor boxes are excluded from feature matching. Calibrated
geometry handles parallax; rotation-only fits handle stationary/panning footage.
Unreliable intervals hold the last orientation and are reported in the Console
and camera preview. Mostly blank backgrounds, occlusion, zoom and scene cuts
can defeat this estimate. It is not metric camera-position recovery or full SLAM.
Legacy GVHMR static/moving camera labels do not override this automatic AMD
classification. The standard CUDA workflow keeps its previous fixed-camera path.

This supplies GVHMR's native rotation input; it does not guarantee accurate world
travel. On the tested shuffle, the background confirms a stationary camera and
the raw body result is unchanged. **Drift Correction** remains a separate,
optional stationary-performance assumption, off by default.

Single-actor AMD GVHMR video overlays now use the original paired camera-space
pose mapping instead of projecting every world-space frame through frame one's
reference camera. This mapping is a diagnostic coordinate conversion, not the
background camera path; it is never exported as measured camera motion. The
selected body's correction still appears in the overlay, so drift/contact
correction can move it away from the image. Shared-scene overlays retain their
existing shared-camera behavior.

Local validation covered all 435 shuffle frames, 313 canonical frames of the
[upstream tennis example](https://github.com/zju3dv/GVHMR/blob/main/docs/example_video/tennis.mp4)
with mild handheld movement, and playback of the previous 271-frame signing
clip. This does not establish accuracy on fast camera travel, zooms or cuts.

### Video-guided world position (AMD GVHMR)

Enable **Video Position** under Motion Correction, select the camera mode, then
press **Apply Correction**. No full AI reconstruction is needed if the existing
body observations and camera receipt are available. The original motion is kept.

- **Auto camera** applies this correction only when background tracking verified
  a stationary camera.
- **Stationary camera** explicitly assumes a fixed camera.
- **Moving camera** bypasses this position fit. It does not rerun or override the
  separate background rotation estimator used during reconstruction.

This fits root translation to confident body observations in the video through a
fixed camera. It preserves observed walking rather than forcing zero travel.
It changes no finger rotations. Optional **Drift Correction** remains separate
and can still remove genuine travel; leave it off for walking comparisons.

The full 435-frame shuffle and a 180-frame pedestrian sample were tested through
GUI correction and preview. Shuffle lateral range before contacts fell from
58.3 to 25.3 cm; residual depth drift remains (23.1 cm net). Walking retained
4.68 m lateral travel in the estimated scene scale. These are reconstruction
measurements, not ground truth. Camera calibration, depth and floor height remain
approximate; the elevated, low-resolution walking test still has foot-floor errors.
A cropped body or unreliable observations cause the fit to retain original motion.

### Multi-person workflow on AMD

Use **Find person**, check the people to reconstruct, then **Reconstruct 3D**.
Select a person's row to inspect that person's take and contact timings; selecting
and checking are separate actions. The checked reconstructed people share the
3D scene. Each actor increases processing time and output size.

The AMD tracker now supports the installed Ultralytics constructor and callable
ReID interfaces; CLI shared-camera preparation uses the AMD runtime. A six-second
OpenCV pedestrian clip was discovered, two people reconstructed with GVHMR FP16,
and all180 timeline frames rendered in a shared scene. The selected identities
remained separate in sampled visual checks. This is not validation of crowded
occlusions, close interaction, finger tracking on several people, or accurate
inter-person distances. The test used HandFlow off and original world placement.

### FootMR ankle refinement on AMD

For heel/toe angle errors, enable **FootMR** with GVHMR FP16 or FP32, then run
**Reconstruct 3D**. **Apply Correction** alone does not run foot detection.
FootMR is optional and defaults off. Download its checkpoint and ViTPose WholeBody
through Model Manager; this is approximately2.73GB of additional weights. The
full-body model, finger tracking and foot locking are separate stages.

On the verified RX 7600 runtime, WholeBody detection uses FP16 with up to four
source frames per batch. Heatmap decoding and temporal FootMR remain FP32; every
frame, mirrored-image testing and full temporal context are retained. Other AMD
profiles retain FP32/batch1. Low memory reduces batching, with existing OOM retry.
Only ankle rotations are replaced;
HandFlow then merges fingers/wrists and contact correction runs afterward.
The original result remains available by unchecking FootMR.

RX7600 full435-frame shuffle trial: the original FP32 foot detection/refinement
took133.8s; the optimized path took26.5s, or32.7s including normal worker setup.
Maximum ankle rotation difference from the original FootMR result was0.014degrees
over both feet/all frames. This is numerical agreement on one clip, not a general
accuracy guarantee. Peak allocated VRAM was2.54GiB. Median
projected heel-to-forefoot angular disagreement with WholeBody observations fell
16.45->8.02degrees; screenshot frame320's raised foot fell24.32->4.26degrees.
These are image-observation checks, not independent 3D ground truth or proof every
frame improves. Shoes and the barefoot avatar also differ geometrically.

The full GUI integration test also completed with cached body/finger observations,
correction and prepared export (4m03s total). All435 frames were replayed with the
mesh loaded. Corrected finger arrays match the original exactly. Both FootMR-on
and off results are prepared in projects/AMD-Shuffle-FootMR for checkbox comparison.
137 scoped tests plus4 subtests passed. No standalone FBX import was run.
Reconstruction now retains optional video-position, drift and smoothing settings
through the prepare/person worker handoff.
