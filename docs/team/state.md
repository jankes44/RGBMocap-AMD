# Current state

## Implemented and verified — 2026-12-03

Experimental native Windows AMD ExMR profile based on upstream
7ddc40767db3c35651112250eb392b1467af3506. Standard CUDA profiles preserved.
Test machine: RX 7600 8 GB, Ryzen 5 5500, 16 GB RAM, Windows 10 Home 19045.
Runtime: CPython 3.12.13, torch 2.15.0+rocm10.2.0, torchvision
0.29.2+rocm10.2.0, HIP 7.17.26434. See ../AMD.md for setup limitations.

- Real 30-frame static-camera ExMR reconstruction passed through CLI and GUI.
- GUI open-video/reconstruct/export workflow took 4m08s on the test clip.
- Initial and corrected FBX reimports passed in Blender 4.5: 65 bones,
  30 finite, changing animated frames.
- GUI diagnostics report AMD ROCm and the RX 7600. Playback smoke test passed
  with zero video/3D frame difference and no bone/mesh render errors.
- CPU contact correction rebuilt with MSVC for Python 3.12; correction and
  corrected FBX export passed. GUI controls now enable with a matching module.
- Latest targeted test run: 53 passed, including attention policy, AMD/CUDA
  queue routing, installer boundaries, GUI/loading and contact regression tests.
- Installation relocated to a dedicated D: ToolsAndAI/ RGBMocap-AMD folder,
  with app-local Python and environment. Desktop shortcut updated.

Earlier tests: 29 tests plus 39 subtests covering GUI routing, low-memory
loading and CLI workflows. Required model files imported/verified locally.
Raw machine receipts remain local under evidence/ and are excluded from Git.

## Remaining limits

ExMR and GVHMR body/static-camera workflows are verified. Other models,
clips beyond 15 seconds, moving cameras, motion-quality assessment, additional
GPUs and a fresh Windows installation are unverified. No universal AMD or production-release
claim is justified. Runtime packages and models stay local; the verified cp312 CPU correction
module is the explicitly versioned native binary exception.
The original adjacent RGBMocap installation is separate and unchanged.

2026-12-03 archive consolidation: remaining workspace exports, trial files and
verification records moved into local-workspace/ (locally Git-excluded).
All migration-inventory items exist at the destination. The old C: workspace
contains only the redundant work/RGBMocap installation; deletion was blocked
by tool policy and is left to the user. D: Python base and RX 7600 GPU check
passed after moving the archive. Historical trial scripts retain old paths.


## AMD installer milestone - verified (2026-12-03)

Implemented Setup_AMD.cmd, isolated uv/Python bootstrap, hash-pinned package
lock, five desktop GPU candidate profiles, packaged cp312 correction, FFmpeg,
GPU/import verification, retry support and non-overwriting shortcut creation.
RX 7600 is still the only hardware-tested profile. Registered weights remain
manual Model Manager imports; runtime readiness is recorded separately.

Fresh source checkout under work/clean install (path contains a space) used
new Python and 106 independently downloaded pinned packages. Runtime GPU math,
NMS, correction import, video tools and GUI/ExMR imports passed. Installer and
AMD GUI/loading unit tests: 22 passed. Logs and receipts stay local in work/.

Clean runtime subsequently reconstructed all 448 frames of the user's 14.93s
clip, using imported existing licensed weights. Correction passed; clean GUI
playback had zero video/3D frame difference and no bone/mesh render errors.
FBX reimport in Blender 4.5 verified 65 bones and all 448 frames finite, with
changing poses. Result: projects/AMD-optimized-15s. Receipts:
work/optimized-playback.json and work/optimized-fbx-verification.json.
Native correction independently rebuilt in the clean checkout; 15 body-contact
unittests passed against that runtime. That binary is packaged with its hash.
Cached installer retry passed, including actual flash-kernel execution. Desktop
shortcut hash stayed unchanged; the clean copy received an app-folder shortcut.
Distribution includes Setup_AMD.cmd, the pinned runtime lock and the verified
CPU correction binary; see README.md for the supported installation route.

## Full-run performance — verified (2026-12-03)

User authorized complete workflow optimization, including other-stage attention.
See ../AMD_PERFORMANCE.md for paired batch/precision timings and comparisons.
Final policy: Sapiens FP16/batch 4 and SAM BF16/batch 8 with scoped experimental
attention, only on the tested gfx1102/torch combination. HaMeR and motion retain
existing settings; measured gains from changing them were negligible.

Two joined-worker attempts reproduced severe SAM slowdown after Sapiens. AMD
queues now isolate phases; CUDA connected queues and per-phase actor batching
are preserved. The driver-level cause is not established. 53 targeted tests pass.

Fresh independent-runtime run: projects/AMD-optimized-final, 448 frames / 14.933s,
324.096s end to end including correction and preview preparation, no cached
project stages. Evidence: work/optimized-final-run.json and .log. Sapiens/SAM/
HaMeR loops were about 70/103/25s. Final GUI playback had zero video/3D frame
difference and no rendering errors (work/final-playback.json). Corrected FBX
reimport passed 65 bones and all 448 finite, changing frames
(work/final-fbx-verification.json). The final GUI is reopened on this project.

Cross-install preview identities required refreshing the main-installation
preview before its final FBX export; do not treat test-copy caches as portable
across different installed model paths. Earlier completed control project
AMD-optimized-15s remains available; AMD-optimized-full-run is an interrupted
benchmark. The original user project was preserved. No checkpoints, video,
project artifacts or raw benchmark features are published.

## GVHMR adaptation — verified (2026-12-03)

AMD GUI/CLI now offer GVHMR body motion alongside ExMR. The selector hides
unadapted workflows; their code and CUDA behavior remain. HTD, FootMR and
HandFlow are disabled; static-camera FP32, correction and export are supported.
The last supported model choice is remembered. Unsupported saved models fail
with an explanation instead of creating an invalid selector state.

Five pinned Python dependencies and eight pinned inference support assets were
added to setup. The separate clean-test installation passed the updated setup,
actual GPU verification and ExMR/GVHMR imports (111 packages total). This was
an extension/retry of the earlier independent clean environment, not another
fresh Windows or new-from-zero runtime installation.

Fresh 448-frame Low Memory run in that independent runtime passed in 284.274s
(4m44s), versus ExMR 324.096s: 39.822s / 12.3% less wall time. Both include
correction and preview; standalone FBX writing is excluded. No cached stages.
An earlier Automatic-mode attempt stopped on missing support data; its resumed
success is a compatibility check, not an uninterrupted timing measurement.

Final project: projects/AMD-model-comparison, with separate gvhmr/ and copied
exmr/ results for the same clip. Original ExMR project remains untouched.
Main-install preview refreshed; GVHMR corrected FBX reimport passed Blender
4.5, 65 bones and all 448 finite, changing frames. GUI playback smoke passed
zero video/mesh frame difference and no bone/mesh errors. Real-window unit
checks verify two selector entries and switching with unsupported refinements
off. Physical desktop switching check was interrupted by the user's Escape;
no further desktop inputs were sent. Normal GUI launch was requested before
that interruption; do not claim a final interactive switching check.

Sampled front-projection body poses broadly follow the clip in both models,
with arm/foot differences. This is visual inspection, not ground-truth accuracy.
GVHMR has no articulated finger inference. Local evidence: work/gvhmr-final.json,
work/gvhmr-fbx-verification.json, work/gvhmr-playback.json and
work/gvhmr-exmr-comparison.png. All user-derived artifacts stay out of Git.
Targeted suite: 95 passed, 1 skipped, 46 subtests passed. The skip is retained;
actual correction and export were independently exercised in the full run.

## GVHMR precision and InstantHMR experiment — verified 2026-12-03

GVHMR now defaults to scoped FP16 ViTPose/HMR2 forwards only on the tested
Windows gfx1102/ROCm Torch build. CPU decoding and temporal inference remain
FP32. FP32/BF16 overrides are available through RGB_MOCAP_GVHMR_PRECISION;
unverified GPUs and CUDA remain FP32. Precision is in preprocessing/stage cache
identities. Old results are preserved when observations are invalidated.

Both half precisions passed the 16-frame paired trial, batch 4. FP16 was slightly
faster and numerically closer to FP32 than BF16. Full fresh FP16 reconstruction
passed in 134.449s (2m14), versus FP32 284.274s. Keypoints differed by 0.00948
pixels on average; corrected joints by 1.864 mm mean / 5.899 mm maximum.
These are differences from FP32, not accuracy against ground truth.
Project: projects/AMD-GVHMR-FP16. Main-install preview refreshed. Corrected FBX
passed Blender reimport, 65 bones, all 448 finite and changing animation frames.
25 focused precision/attention/GUI/queue tests passed. No new interactive GUI
playback check was performed for this precision change.

## InstantHMR integration and contact fix — 2026-12-03

Implemented: ExMR, GVHMR FP16, GVHMR FP32 and InstantHMR choices with separate
saved model identities. Native MHR127 geometry/preview, CPU contact correction,
Generic FBX export and isolated DirectML setup. Standard CUDA profiles retained.
Pins, setup and limitations: ../INSTANTHMR_AMD_TRIAL.md. Historical baseline
cdf1197 predates this integration. Do not equate working export with pose accuracy.

Final Instant policy: medium-fit2, clip-median identity, symmetric 9-frame
pose/root filtering. Normal remains the app default; local comparison uses
Strong. Earlier user-rejected outputs had jitter, crouching and sliding feet.
Filtering reduced mean roughness 10.11 -> 3.15 mm, but crouched pose bias remains.

Contact diagnosis: screenshot comparison showed false early releases. During
standing, 3D horizontal foot speed exceeded 0.7 m/s while image feet stayed
stationary; height/vertical-motion/flight gates did not cause these gaps.
Depth-only extra smoothing did not fix this. Using image evidence without root
stabilization was tested and rejected: the solver fought global drift and slip
worsened. Do not claim that intermediate detector-only patch as a solution.

Final fix: Instant's own 2D foot observations, normalized by tracked person
height, classify stance with 0.04/0.08 body-heights/sec entry/release thresholds.
Only image-confirmed support stabilizes horizontal root displacement before
anatomical correction. Preserve height/flight guards, true image foot travel,
manual override precedence and unknown-observation fallback. No other model's
contacts, video-specific times or comparison labels are read by the algorithm.
Multi Level keeps the prior geometric path. Observation input stamps are tracked
in correction receipt v2; original files and prior generations are retained.

Paired fixed standing window frames 0–227: corrected ankle-speed p95
1.817/1.526 -> 0.0843/0.0674 m/s, left/right, INCLUDING unlocked frames. Early
continuous stance now releases at observed steps. Source-frame inspection found
feet leave the image during approach later in the clip; fallback contact timing
there remains uncertain. Residual pose bias, foot slip and lack of ground truth
remain explicit limitations. GVHMR FP16 is still the quality recommendation.

Fresh full 448-frame GUI reconstruction passed in 78.402 seconds, followed by
Apply Correction. Prior final run was 85.917s; variation is not a speedup claim.
Corrected FBX reimport: 127 bones/448 frames, max position error 2.883 micrometres.
Playback: zero video/bone/mesh offsets, no render errors, no inference imports.
76 regression tests passed (one skipped without AMD env); separate native AMD
body/contact tests passed all 23, exercising the installed correction backend.
Tests include steps, raised feet, jumps, unknown evidence, manual overrides,
root drift removal and preserving displacement outside observed support.

Latest workspace: projects/AMD-InstantHMR-contact-fix. Fresh Instant result:
instanthmr/results/5680a31a5fa8449bb2b6669425967936. ExMR/GVHMR comparison copies
are also registered here. Originals in AMD-final-model-comparison are retained.
FBX: exports/InstantHMR-contact-fixed.fbx. Evidence: work/instant-contact-gui.json,
instant-contact-comparison.json, instant-contact-fbx-verification.json,
instant-contact-playback.json/png, contact-fixed-timeline-*.png. All private.

Shared correction API gained optional image evidence; other pipelines pass None
and retain numerical behavior. Its code fingerprint invalidates old prepared
correction caches, so comparison copies were refreshed successfully with normal
Apply Correction/preview, without rerunning inference. User originals preserved.
Optional HTD/FootMR remain unavailable on AMD; HandFlow adaptation is in progress below.
Instant setup retry passed pinned fit2 DirectML smoke; fresh Windows optional
setup is unverified. Only RX 7600 has end-to-end hardware evidence.

Final comparison refresh and four-way GUI switching/export availability passed.
ExMR, GVHMR FP16 and GVHMR FP32 refreshed joints and rotations are numerically
identical to their pre-change results (maximum difference exactly zero). Evidence:
work/contact-fix-other-model-regression.json. Final staged review and publication
use the standing user authorization; keep the comparison workspace for review.


## HandFlow AMD adaptation — verified locally (2026-12-04)
User resumed the paused task and prioritized usable finger-tracking speed/RAM.
Optional HandFlow now works on both GVHMR precision choices (default off on AMD).
HTD/FootMR remain disabled; CUDA behavior is preserved. GUI selection, saved
choices, worker routing, CLI scheduling and setup imports include HandFlow.
Four pinned dependencies added (scikit-image/lazy-loader/tifffile/torchdiffeq).
Official HandFlow/stats/detector downloads hash verified. Existing registered
MANO uses the ExMR array conversion without modifying its source.

Measured FP32 full baseline: HandFlow 156.203s, cached-body GUI add-on/correction/
preview 200.299s. Production candidate: 70.016s / 117.246s, starting with 3.18 GiB
RAM free, Resource Safety ON. HaMeR backbone FP16, other computation FP32;
batch 8 with OOM reduction, math attention. Short batch/precision experiments
and phase timings: ../AMD_PERFORMANCE.md. Experimental fast kernels showed too
little benefit to enable here. No claim of fresh full-body runtime from these
cached-body measurements.

Initial attempts hit RAM safety while loading HaMeR. Final loader constructs
empty parameters while retaining real CPU constants/buffers, validates all
checkpoint keys/shapes, transfers mmap groups of 16 tensors to GPU and releases
each mapping. Actual full run now passes. Preserve safety, strict loading and
hardware-specific precision fallback. Cache identity includes actual precision
and helper code hash. Inference-only crop import bypasses training WebDataset.

Full-clip finger difference from FP32: mean 0.0116 degrees, p95 0.0300, max 0.3427;
detection masks identical (92.4% left, 99.3% right). Body/wrist/identity/root
source tensors bit-identical. No ground truth: this verifies numerical
agreement, not finger accuracy. GUI correction passed. FBX imported in Blender:
65 bones, 448 frames, all 30 finger bones animated in parent-local coordinates.
Playback zero video/bone/mesh offsets, no render errors. 53 scoped regression
tests passed; updated setup verification passed GPU math/NMS and model imports.
No fresh clean-folder installation repeated for this update.

Review workspace: projects/AMD-GVHMR-HandFlow; export:
exports/GVHMR-HandFlow.fbx. Original user workspace untouched. Private evidence:
work/handflow-gui.json, handflow-final-comparison.json, handflow-fbx-verification.json,
handflow-playback.json/png, handflow-final-tests.log, handflow-setup-verification.json.
FP32 baseline preserved in work/handflow-full-fp32. Final scripts:
work/verify_handflow_gui.py, compare_handflow_final.py, verify_handflow_fbx.py.
Old work/benchmark_handflow.py predates production precision defaults; adapt
before reusing, otherwise its fp32 option would be downcast by production code.

Final diff checks passed; the review project is opened in the GUI for the user.
Publish only source, tests and docs. Private weights, work files and generated
Ultralytics settings remain excluded. Further quality tuning should use footage
with clearly visible fingers; current numerical agreement is not ground truth.

## Sign-language finger-pose diagnosis — experiment (2026-12-04)
User correctly identified an open right hand being reconstructed as a fist in
Pexels 5907337, the "what / why" clip. Asymmetric hand coverage is expected:
"why" uses one hand. Whole-clip detection coverage is not pose accuracy and
must not be used to dismiss this failure.

Actual working video and saved model intermediates inspected. At working frame
156 (zero-based, 5.20 s), right detection is valid/high confidence and HaMeR's
image-stage fingers are extended; HandFlow's temporal output curls them. The
error exists before SMPL-X conversion/overlay. Larger temporal overlap (8/12)
and more ODE steps (8) did not resolve it. Upstream demo uses the same standard
temporal inference route. No evidence that this is the FP16 optimization defect.

Private experiment projects/AMD-Sign-HandDetail-test retains smoothed HaMeR
physical finger rotations on confident detections, blending to HandFlow on
weaker detections and leaving missing observations unchanged. This is a hybrid
experiment, not a pure HandFlow fix or production default. No production source
changes. Original project preserved. Experimental cache identity is separate;
Reconstruct 3D with current production code will replace the experimental hands.

GUI frames 152/156/160 now show the open hand; later curl at 164/168 remains.
Body/wrist tensors bit-identical; rotations valid; missing observations unchanged.
Across detected right-hand pairs, mean/p95 rotation changes increased from
2.05/7.07 to 3.28/12.35 degrees, while max fell from 97.63 to 43.93. These are
motion magnitudes, not a complete jitter/accuracy measure. Broader quality and
transition testing is required before selecting a default or publishing code.
Correction/preview passed. exports/Sign-HandDetail-test.fbx imports in Blender
4.5: 271 frames, 65 bones, all 30 finger bones animated. Private evidence:
work/sign-handflow-diagnostics/, sign-why-detail.jpg, sign-detail-gui-*.png,
sign-detail-verification.json, sign-detail-fbx-verification.json. Reproducers:
work/diagnose_sign_handflow.py, replay_sign_handflow.py, test_sign_hand_detail.py,
capture_sign_detail.py, verify_sign_detail.py. Next: evaluate full-clip visual
jitter and detection transitions, test another clip, then decide an explicit
visible-detail policy/UI option; preserve standard CUDA behavior.
Playback validation of this private candidate also passed: 271 presented frames,
zero video/bone/mesh frame offsets, no render errors; work/sign-detail-playback.json.

## Visible finger detail and smoothing — integrated (2026-12-04)
User reviewed the private hybrid and approved reducing its jitter and integrating
it. Supersedes the experimental-only hold above. AMD HandFlow now retains HaMeR
physical finger observations, mirrors the left hand, smooths rotations with a
centered confidence-weighted Gaussian (sigma 60 ms), and blends weaker detections
toward HandFlow. Missing frames retain HandFlow; no filtering crosses gaps. Both
GVHMR precision choices use this optional checkbox; CUDA numerical path unchanged.
Helper hash participates in inference, worker and saved-result freshness.
Tooltip and AMD guide describe the hybrid, limitations and reconstruction step.

Fresh normal GUI reconstruction passed in projects/AMD-Sign-HandDetail-Smooth.
Active take: gvhmr/clips/ab81774f26c3e5 (do not inspect the copied parent take by
mistake). 271 frames, 4m16.49s total including newly prepared video/body; hand
inference 111.422s, smoothing only 0.141s. Original and first test preserved.
Body/wrist tensors match the new GVHMR body source bit-for-bit. GUI frames
152/156/160 retain extension; 164/168 retain the curl. Index middle-joint rotation
at 156 is 12.70 degrees versus original HandFlow 97.43; at 168 it is 80.26.
Compared with the first hybrid, detected-run mean angular acceleration changes
fell 63.6% left / 60.6% right. This is a jitter proxy, not ground-truth accuracy.
The 45-degree curl crossing shifts from frame 163 to 164 (33 ms). Wider sigma
80 ms smooths more but softens gesture peaks more; use the tested 60 ms compromise.

FBX exports/Sign-HandDetail-Smooth.fbx imported in Blender 4.5: 271 frames,
65 bones, all 30 fingers animated. Evidence: work/sign-smooth-gui.json,
sign-smooth-verification.json, sign-smooth-gui-*.png, sign-smooth-fbx-verification.json.
Only this gesture clip has visual quality evidence for the new policy; tiny,
blurred, occluded hands and fast gestures remain limitations. No new clean
installation or second-GPU test. Relevant synthetic tests cover jitter/gesture
retention, gap isolation, confidence fallback, mirrored hands, FPS consistency
and invalid timing. Further clips should be assessed before stronger quality claims.
Final checks: 79 scoped tests plus 42 subtests passed. Full-clip playback presented
271 frames with zero video/bone/mesh offsets and no render errors; evidence
work/sign-smooth-playback.json. Fresh run used Resource Safety ON.

## Face capture on AMD — verified locally (2026-12-04)
User requested face tracking alongside the smoothed fingers in the signing clip.
AMD previously rejected face_track. Route it to the isolated CPU face boot using
AMD Python; bypass CUDA runtime activation. Stage the existing hash-pinned
MediaPipe overlay before importing face_data/NumPy. The AMD venv has no pip, so
use the verified uv bootstrap to install into the optional cache, never into
body/hand packages. Release host returned HTTP 403 here; official PyPI uv 0.13.1
wheel fallback has a pinned wheel hash and the same executable SHA-256 as the
upstream runtime lock. CUDA boot and pip path remain unchanged.

Actual Track Face checkbox succeeded on AMD-Sign-HandDetail-Smooth, active take
gvhmr/clips/ab81774f26c3e5. First optional runtime installation and asset hash
checks succeeded. Capture took 10.09 seconds after setup, 271/271 frames detected;
repeat checkbox run reused capture in 0.65s. Body/finger tensor hashes unchanged.
Face capture is CPU/XNNPACK, independent of GPU motion inference. Saved Track Face
is on. Close-up screenshots confirm animated mouth and blink contours; the base
mesh is not facially deformed by this feature.

exports/Sign-Hands-Face.fbx is body/fingers; Sign-Hands-Face_face.csv and .txt are
separate facial animation sidecars. 271 rows, 52 expression channels; tongueOut
unsupported/zero. Values finite and bounded, timecodes correct; smoothed values
match prepared playback including reverse-order seeks. jawOpen varies 0.0004–0.517;
left/right blink peaks 0.722/0.605. Not a calibrated facial accuracy measurement.
No external character/MetaHuman importer test performed. To animate a character's
face, use compatible facial controls and the documented sidecar import workflow.

Evidence: work/face-first-capture-console.log, face-gui.json,
face-export-verification.json, face-gui-{60,88,160}.png. Reproducers:
work/verify_face_gui.py, verify_face_exports.py, capture_face_gui.py. No body/finger
rerun was needed. Original first hybrid and other source projects preserved.
Final face integration checks: 83 scoped tests plus 42 subtests passed. Playback
with face overlay showed zero video/body/mesh frame offsets and no render errors
(work/face-playback.json); facial channel/sample alignment was checked separately
against export values. Overview saved at frame 89 (2.93s), with Track Face and
Face Overlay on, to inspect body, fingers and expression together.

## Facial mesh rig — verified locally (2026-12-04)
Supersedes the previous static-preview limitation. AMD Animate Face deforms the
SMPL-X preview using 100 native expression directions plus jaw and two custom
blink shapes, fitted to the existing smoothed capture. Face Overlay remains
separate. No body/finger inference or stored tensors changed. Disabling restores
the original mesh; reverse seeking is deterministic. Shape geometry is derived
locally from the registered model, never bundled in Git.

Generic FBX has optional Export Face > Facial Rig Mesh, using Blender 4.5 to attach
103 animated shape keys to the unchanged captured skeleton. Other formats/target
rigs, armature-only compatibility and prepended reference frames fail explicitly.
Local config blender_executable points to the existing sibling installation's
runtime_character/blender.exe; it is not a public machine-specific default.

Evidence: work/face-rig-gpu-verification.json: maximum CPU/GPU delta error
1.73e-7 m; 5,559 unaffected vertices bit-identical; toggle and reverse-seek passed.
work/face-rig-playback.json: 271 presented frames, 27.61 effective FPS, zero
video/mesh offsets, no render errors, ~715 MiB peak process RAM. Export/reimport
work/face-rig-fbx-verification.json: 271 frames, 65 bones, 103 facial controls;
max body/finger matrix difference 2.26e-5, facial coefficient difference 8.04e-6.
Local review files exports/Sign-FacialRig.fbx and Sign-FacialRig.blend.

The initial knee comparison was invalid: original-full.png rendered the legacy
rebound export surface, not the native surface actually selected by gui.py.
The following investigation supersedes that diagnosis and the initial exported
mesh. No teeth/tongue/iris assets or external-engine/multi-actor validation.
The fit metric is not a facial accuracy guarantee.

## Knee export regression — corrected and verified (2026-12-04)
User requested investigation. GUI deliberately sets selected_mesh=None and uses
native *_mesh.json frames, while new face_rig_export incorrectly selected the
legacy *_mixamo.json display_binding_file/display_mesh_file. That intermediate
rebound surface introduced the sharp knee twist before Blender import; it was
not evidence of a bad inferred lower-body pose. Native corrected preview renders
normally at the reported frame. Do not blame missing legs for this export bug.

Exporter now evaluates the actual source LBS surface, including shape, pose
correctives and translation, then binds it to the unchanged exported armature.
Facial deltas use native skin transforms as the GUI does. A synthetic regression
checks rotated joints, shape/pose offsets and world translation independently.
Five sampled frames (0,60,88,160,270) compared with independent native preview
geometry: old leg vertex maximum error 122–124 mm, corrected maximum <=6.49 mm;
reported frame88 max 4.88 mm / mean1.58 mm. First frame max0.00076 mm. Remaining
small differences are the documented skinning/pose-corrective approximation,
not an exact per-frame surface bake. Corrected full-body render visually checked.
271 frames, 65 body/finger bones and 103 facial channels preserved on Blender
reimport; animation differences remain <=2.26e-5 matrix /8.04e-6 coefficient.
65 tests plus46 subtests passed. No source result was modified.
Evidence: work/knee-export-comparison.json, knee-fixed-fbx-verification.json,
native-face-rig/native-corrected-full.png and knee-fixed-full.png. Corrected
local files: exports/Sign-FacialRig-KneeFix.fbx and .blend; earlier files retained.

## Body jitter discussion / smoothing trial (2026-12-04)
User clarified remaining first-sign jitter is BODY, not hands. Preserve the
approved finger smoothing. Torso/neck/arm local rotations are bit-identical in
GVHMR source, HandFlow merge and contact-corrected result; body jitter predates
correction. Private centered SO(3) Gaussian trials at 40/60/80 ms reduced first
sign upper-body angular acceleration mean by 58.3/66.1/71.5 percent. These are
numerical proxies, not validated visual improvements. At 40 ms, 95 percent of
upper-joint rotation changes <=0.354 degrees; maximum1.49 degrees. Translation
filter maximum change4.19 mm. Fingers remain unchanged in candidate tensors.
Evidence: work/body-jitter-baseline.json and body-smoothing-comparison.json.
No smoothing implementation/default or project results changed. Proposed next
step: optional light body smoothing BEFORE contact correction, with A/B visual
review and foot-lock checks; do not smooth an already corrected mesh afterward.

## Optional body smoothing - implemented and tested (2026-12-04)
User authorized the 40 ms option and a separate GUI comparison, preserving finger
tracking. Body Smoothing (40 ms) is off by default, stored in correction options,
and shown for AMD GVHMR FP16/FP32 and ExMR. Apply Correction filters native body
and root rotations with centered SO(3) means, and root translation with a centered
Gaussian, BEFORE the existing contact solve. Source files, finger tensors, shape
and facial capture remain unchanged. No AI rerun. Missing/false option retains
legacy settings identity and numerical route. Enabled results track helper hash.
CLI correct accepts --body-smoothing / --no-body-smoothing. Other model routes
are not advertised. Export's preservation audit now compares explicitly smoothed
results against a separately recomputed smoothed source, retaining its checks.

Actual GUI checkbox + Apply Correction passed in projects/AMD-Sign-BodySmooth40,
active gvhmr/clips/ab81774f26c3e5, corrected_handflow_initial. 271 frames, 23.28s
including preview preparation. Original AMD-Sign-HandDetail-Smooth retained;
only its derived preview was refreshed for comparison. First-sign upper-body
angular acceleration mean fell58.29% (proxy, not visual ground truth). Finger
tensors exactly match baseline, and source body/hand/face files have equal hashes.
542 contact samples remain; maximum full-lock surface error0.248 mm vs0.249 mm
before, zero >1cm penetrations, no correction warning. Playback:271 frames,
zero video/mesh offsets, no render errors,27.80 effectiveFPS. GenericFBX reimport
passed:271 frames,65 bones,30 animated finger bones; face CSV also exported.
Tests:68 passed,1 skipped,11 subtests. User visual comparison remains pending.

Evidence: work/body-smoothing-gui.json, body-smoothing-verification.json,
body-smoothing-playback.json, body-smoothing-fbx-verification.json,
body-compare-False.png and body-compare-True.png. Review project reopens with
Track Face/Animate Face and Body Smoothing ON; baseline smoothing OFF. During
copy validation Track Face was off in copied view settings; restored via GUI,
which reused the intact existing capture. Both projects framed from the front
at frame73. exports/Sign-BodySmooth40.fbx is the smoothed skeleton export.

## Adjustable body smoothing - verified (2026-12-04)
User requested GUI strength selection without finger changes. Added 40/60/80 ms
selector beside Body Smoothing. Saved per-project correction strength defaults
to40 for old projects, persists even while disabled, and is shared by correction
and export's independent source-preservation audit. Changing selection marks the
old result stale; Apply Correction is required. CLI --body-smoothing-ms mirrors
GUI choices and rejects unsupported values. Finger policy/model unchanged.

Actual GUI runs on AMD-Sign-BodySmooth40 completed60,80,40 ms in27.30,26.52,26.55s.
All271-frame correction/preview preparations passed. Both finger tensors and
shape are exactly equal to the original at all strengths. Each retained542
contact samples, no warnings; full-lock surface error max0.248/0.247/0.246mm for
40/60/80. First-sign angular acceleration proxy0.08854/0.07190/0.06048 respectively.
Evidence: work/body-strength-gui.json and body-strength-verification.json. Saved
options checked after each GUI selection. UI restore test verifies all strengths
and legacy40 default without unwanted signals. Regression suite79 passed,1skip,
11subtests; additional GUI restore test passed afterward (80 total scoped tests).
Project reopened/checked at40 ms with the new selector, face capture enabled and
front review camera. User can change strength then Apply Correction; no AI rerun.

## Hand-derived wrists and finger power trials - verified (2026-12-04)
User reported horizontal palms during palms-together in Hunchback (480 frames,
854x480). At frames270-280 raw HaMeR wrists differed ~70-100deg from retained
GVHMR wrists. Camera-space hand projections confirmed upright palms; this was
an integration limitation, not solely finger inference. User explicitly rejected
an extra wrist correction checkbox: wrists belong to enabled HandFlow by default.
The proposed correction option was removed before delivery.

AMD HandFlow now caches mirrored physical HaMeR root orientations and detector
confidence, transfers them through paired camera/forearm rotations into the two
local wrists, smooths within observed runs (60ms), and falls back to original
GVHMR for missing/weak observations. Other body joints/root/shape and the existing
finger policy are untouched. Standard CUDA finger-only processing remains.
Hash/stat receipts bind observations and output to the source; old AMD results
need Reconstruct 3D. No new models or per-frame hand-network evaluations needed.

Verified: Hunchback full production inference/merge and earlier 271-frame sign
actual diagnostic inference replay through production merge. Both finger tensors
are bit-identical to their original clips, as are all other body joints/root/shape.
GUI Apply Correction and prepared exports passed on separate AMD-Hunchback-Wrists
and AMD-Sign-Wrists projects. Palms upright at frame272 (zero-based271); earlier
straight gesture retained at157. Palm spacing is not fixed: no arm IK/contact was
added. Original user projects preserved. FBX Hunchback-Wrists.fbx reimported in
Blender4.5:480 frames,65bones,30animated finger bones. Forty scoped tests passed.
Additional existing test_local_choices tests fail (12 including subtests) because
expected export option dicts omit the already-committed face_rig option; unrelated
to this change, not repaired here. Evidence: work/wrist-regression.json,
AMD-*-Wrists-gui.json/screenshots, wrist-fbx-verification.json. Private reproducers:
diagnose_hunchback_hands.py, diagnose_sign_wrists.py, verify_wrist_gui.py.

Power trials:52 sampled difficult frames across both clips,88 detected hands.
640->960 detector kept exactly the same masks (warm medians26.0 vs34.6ms/frame).
960 detection with crops1.5/2.0/2.5 and a three-crop SO(3) ensemble showed small,
inconsistent changes, not a clear visual improvement. Three image passes took
27.7s vs9.95s for one on these samples (image phase only, excludes loading).
Cached temporal right-hand/480-frame trials:3 steps0.82s warm,8 steps2.30s,
16 steps4.41s, overlap8/steps8 took3.18s. Initial3-step warmup2.95s excluded.
These are stage benchmarks, not fresh full-run timings or calibrated accuracy.
No power GUI selector/default change justified by this evidence. Evidence:
work/hand-power/{timings,comparison,temporal-timings}.json and comparison images.

Separate deferred issue: user's original Hunchback project records Find person
failure BOTSORT.__init__ unexpected frame_rate after OSNet installation. Multi-
actor AMD operation is NOT verified; user deferred it. Do not claim it works.

Final correction checks: finger tensors remain bit-identical after correction;
automatic foot timings unchanged in both clips. Full-lock surface errors1.035mm
(Hunchback) and0.249mm (sign), no correction warnings. Evidence:
work/wrist-correction-verification.json.


## Hand crossing stability follow-up (2026-12-04, verified with limits)

User rejected the prior sampled visual validation: full Hunchback has flicker
at GUI151-153 (X pose),338-339 and382-383. The earlier section verifies plumbing
and the sampled palms pose, NOT stable whole-video accuracy. Full raw inference
was rerun for480 Hunchback frames and271 earlier WHAT/WHY frames in separate
AMD-Hunchback-StableHands and AMD-Sign-StableHands projects; originals preserved.

Root causes found: greedy body-wrist proximity overrode detector handedness,
sometimes selecting weak duplicate boxes; framewise confidence blending snapped
between HaMeR and GVHMR; SO(3) averaging anchored on a flipped frame was unstable.
AMD-only one-to-one matcher now weighs handedness/confidence. Wrist policyv2
uses local geodesic-medoid consensus, rejects unsupported >75deg observations,
bridges <=100ms compatible gaps and smooths reliability; longer gaps retain body
fallback with boundary fades. These thresholds are heuristics, not pose certainty.
CUDA matching remains unchanged. Assignment hash enters input/result identity.

Full-sequence actual inference was replayed through production merge while
iterating fusion (no repeated network inference claims). Final merged world-wrist
max adjacent jumps: Hunchback157/100deg ->20/33deg; sign54/88deg ->20/37deg.
No >60deg steps remain in either sequence. This is a stability metric, not
accuracy ground truth. Earlier sign finger tensors remain bit-identical across
all271 frames before optional smoothing; non-wrist body/root/shape exact on both.
Evidence: work/stable-hand-regression.json, stable-hands-{480,271}/features.npz,
merge_stable_hands.py and diagnose_stable_hands.py.

Optional Hand Smoothing GUI40/60/80ms added defaultoff; physical finger rotations
include SMPL-X means before filtering. Wrists also filtered, other body unchanged.
Applies before contacts and is mirrored in export source-preservation checks.
Verified GUI Apply Correction, prepared export and sequential rendering of every
frame: Hunchback480 frames at40/60/80ms; earlier sign271 frames at40ms. No mesh
errors. 47 scoped regression tests passed (hand stability/assignment, wrists,
finger detail, AMD HandFlow and body/hand GUI restoration). Final Hunchback FBX
reimported in Blender4.5:480 frames,65bones,30animated finger bones, finite matrices.
Evidence: work/AMD-*-StableHands-gui-{40,60,80}.json (sign40 only), selected frame
screenshots, stable-fbx-verification.json. Visual inspection covered all reported
problem regions and earlier straight gesture; every GUI frame was exercised by
script, not a claim that every frame was manually assessed for pose accuracy.

Review projects left with40ms optional hand smoothing enabled. Prior originals
remain separate. Existing sign raw fingers are exact; optional filtering naturally
changes the corrected fingers. Some occluded/crossed hand poses and arm placement
remain imperfect; no hand-contact/arm IK solver was added. A stale-source guard
correctly rejected one sign export preparation when a validation source was
updated concurrently; rerunning sequentially passed. No clean install or other
GPU test performed for this follow-up.


## Crossed-hand placement and face continuity (2026-12-04, verified locally)

User clarified that flicker reduction did not fix the X pose or face glitches.
Projected comparison of GUI151-164 showed incorrect GVHMR wrist spacing against
HaMeR image observations. The pipeline already infers3D body/hand orientation;
the old merge omitted hand-derived wrist position. New AMD overlap-only placement
uses confident intersecting hand boxes and observed wrist pixels for bounded
shoulder/elbow two-bone IK, preserving hand world orientation and finger tensors.
It retains body-inferred depth; NOT a new depth estimator or hand collision solve.
Hunchback adjusts159 frames, maximum requested camera-plane shift5.81cm; X pose
visibly crosses in GUI153. Earlier sign qualifies for zero adjustments and its
entire raw body/finger motion is exactly unchanged. Hunchback torso/legs/root/
shape/fingers exact; wrist world change <0.00001deg. Maximum shoulder step remains
~10deg, elbow~20deg across all480 frames. Evidence: placement-regression.json,
xpose-{source,projections,placement-projections}.jpg and HandsFace screenshots.

Fresh production AMD HandFlow inference/merge ran all480 Hunchback frames with
new saved image-wrist observations (work/hands-face-fresh.log). Earlier271-frame
sign reused its actual full diagnostic predictions through production merge;
no claim of another fresh network pass for that clip. Original StableHands and
older projects preserved. New projects: AMD-Hunchback-HandsFace, AMD-Sign-HandsFace.

Face capture remains348/480 valid Hunchback frames and271/271 sign frames. Added
optional Face Smoothing40/60/80ms + Apply Face below Track Face, defaultoff.
Filters raw observations before existing light adaptive filtering, rejects
isolated non-eye expression spikes / whole-face landmark warps, and eases
reacquisition from the held expression. Eye expressions skip impulse rejection
so blinks are not automatically discarded. Stored per source face archive in
face_filter.json; playback key includes it. Raw captures unchanged. Preview,
smoothed CSV/TXT and facial FBX share filtering/neutral calibration. Raw face
export bypasses both filters as before; export tooltip documents the choice.

Whole-clip facial coefficient-step norm maximum Hunchback25.33->8.34 at40ms
(6.19 at60,5.04 at80); sign4.74->2.46 at40. These are control continuity metrics,
not expression accuracy. Occluded faces can still be wrong or held; smoothing
can soften speech/blinks. Evidence: face-stability-comparison.json and
face-strength-comparison.json; preview/export values compared at every frame.

Verified both GUI Apply Correction/preview exports and rendering every frame:
480 Hunchback and271 sign at40ms hands/face; face GUI60/80/40 settings reloaded
and generated finite full-sequence coefficients on each. No mesh errors.
70 scoped tests passed. Actual Hunchback-HandsFace.fbx imported in Blender4.5:
480 frames,65bones,30finger bones,103face controls. Every frame's facial weights
matched prepared preview (<2.4e-7 error), bone matrices finite. Face CSV matches
all480 preview frames (<5e-8 error). Evidence: work/*HandsFace-gui.json,
hands-face-fbx-verification.json. New review projects saved with Track Face on,
hands/face40ms, X-pose frame153. ExMR/GVHMR FP32 runtime behavior not rebenchmarked;
CUDA hand placement stays unchanged. No new weights or dependencies required.

## Hand interaction correction — 2026-12-04

Implemented AMD corrected-HandFlow-only hand_interaction.py after body/hand
smoothing. Stable median body-inferred depth over confident overlap intervals,
sampled surface separation capped6cm total, sustained palm-patch alignment,
fixed-length shoulder/elbow IK and bounded wrist alignment. No new learned RGB
depth/occlusion model; hidden-hand ordering can still be wrong. Raw inference,
finger angles, non-arm pose, root and shape stay unchanged. Export audit repeats
the same transform; correction freshness includes helper/dependency hashes.
CUDA paths remain unchanged. Current source hash: 1cec28df3a39e5243d4c6f64303d949d718203151b987ea6a7a005ea4e0e6aff.

Verified final code with all480 Hunchback and271 earlier signing frames through
GUI Apply Correction, prepared preview/export data and every-frame rendering.
No mesh errors; face40/60/80/40 controls also passed. Hunchback body40ms,
hands40ms; earlier clip body smoothing remains off, hands40ms. Earlier clip is
an exact numerical no-op under the new helper. Hunchback122 adjusted frames,
12 sustained palm-contact frames; max actual wrist shift3.63cm. Bone length
change <2e-7m; finger/non-arm parameters exact. 75 scoped tests passed.

Blender BVH surface checks over480 frames: intersection-bearing frames83->56;
GUI153 triangle-pair intersections129->0, GUI278466->149. Remaining palm-contact
intersections are mostly thumbs; do NOT call the result collision-free. Palm
centre mismatch at27838mm->10mm. Whole-hand separation was rejected visually
because protruding thumbs pushed palms apart. Current palm-patch constraint
keeps them close while retaining finger tracking. No ground-truth depth claim.
Evidence: work/interaction-verification.json, hand-intersection-counts.json,
*HandContact-gui.json and screenshots. A low-RAM final sign test was safely
stopped; it was rerun successfully after headroom recovered (7.4GiB free).

Review projects: projects/AMD-Hunchback-HandContact and AMD-Sign-HandContact.
Original HandsFace projects preserved. No fresh AI inference was needed: these
are correction/re-export tests on existing complete HandFlow results.

Final FBX export verified in Blender4.5: all480 frames,65bones,30finger bones,
103facial controls; finite bone matrices throughout. Facial controls match
preview within2.4e-7. Export: exports/Hunchback-HandContact.fbx (user-owned,
not published). Evidence: work/hand-contact-fbx-verification.json. Face CSV
export also completed. No ExMR/GVHMR inference performance claims added.

## Adjustable shuffle drift correction — 2026-12-04
Implemented optional Drift Correction0–100% in AMD GVHMR/GVHMR FP32/ExMR Motion
Correction GUI, default off. Click Apply Correction after edits. Settings persist
per actor/project; source inference remains unchanged. One-second horizontal
trend removed after smoothing and before contacts; contact targets rebuilt.
Export source audit repeats the helper and freshness checks its code hash.
No CLI flag added. Do not equate this stationary-take prior with recovered camera
motion; it removes deliberate travel too, and retains faster inferred swaying.

Verified all435 shuffle frames at0/50/100% through GUI correction, preview and
prepared export data, rendering every frame without mesh errors. Net horizontal
travel after contacts54.82/27.87/1.48cm respectively. X peak-to-peak58.8/52.7/47.5cm;
Z48.3/28.7/11.0cm: residual lateral swaying is intentionally retained, not zero.
Heading, shape and both finger channels match across settings; no NaN/Inf.
Helper preserves height/pose exactly; subsequent contacts can adjust root/legs.
Max contact goal error<4.5e-8m (solver consistency, not measured physical accuracy).
82 scoped tests passed including fast-sway retention, adjustable-strength linear
travel removal, input validation, saved GUI control restoration and regressions.
No fresh inference or standalone FBX/Blender import was run for this change.
Evidence: work/shuffle-drift-{gui,measurements}.json and screenshots.

Review copy: projects/AMD-Shuffle-DriftComparison, saved100%, frame323. Original
projects/videoplayback_4e1ed1a5c06f9c_project preserved. Lower percentages or0% +
Apply Correction allow comparison within the copy. Existing body/hand/face40ms
preferences retained. No previous signing/Hunchback projects regenerated.


## GVHMR background camera and overlay correction — 2026-12-04
Implemented AMD-only automatic CPU masked background rotation estimation in
mocap/gvhmr_camera.py. SIFT plus forward/backward LK fallback, robust rotation
fit with held-out residuals, calibrated COLMAP for parallax, ~4Hz sampling and
SO(3) interpolation. All registered actor boxes excluded. Unknown intervals
hold rotation and are disclosed. Stationary classification >=80% accepted and
<0.1deg accumulated excursion; then identity input suppresses tracking noise.
Supplies GVHMR angular velocity and static_cam policy, including OOM fallback.
Rotation/motion SHA256 receipt validated by preview and stage-cache reuse.
No metric camera translation; no new model or package download. CUDA math
unchanged. Drift correction remains separate and optional, default off.

Single-actor AMD GVHMR video overlay now uses original per-frame global/incam
root mappings, separately from camera gizmos/export. No corrected-pose fitting
and no modification of motion. Corrections can still offset the overlay.
Shared-scene overlay behavior unchanged. Native incam joint error on shuffle
median16.10px; previous raw-world/fixed-camera110.37px; corrected mapping16.10px.
With body/contact correction, drift0 improves120.38->37.81px median across435
frames; drift100 still83.75px because it deliberately alters world travel.
Comparison is to confident ViTPose joints, not ground-truth motion capture.

Verified fresh shuffle reconstruction+HandFlow+correction/export on RX7600;
435frames,48/55 background intervals accepted,7 uncertain (blank walls), measured
excursion0.0163deg => stationary. Raw body parameters exactly match the old
fixed-camera result: camera estimation does NOT cure its world trajectory drift.
Fresh official GVHMR tennis sample:313 canonical30fps frames,39/39 intervals
accepted,0.8806deg handheld rotation; moving-camera GVHMR completed. Final
motion/correction/preview pass also ran with bound camera receipt. Tested mild
handheld footage, not large translations/zooms/cuts; no quality ground truth.

99 scoped tests passed. GUI playback/render checked all435 shuffle,313 tennis,
and271 previous signing frames with matching video/3D indices and no mesh
errors. Final shuffle restored body/hand40ms, drift off; Apply Correction and
prepared export passed, face tracking refreshed435/435 frames automatically.
No standalone FBX/Blender import was run for this change. Previous signing
motion was only replayed, not re-inferred. Evidence: work/background-camera-gui.json,
camera-regression-tests.log, shuffle-overlay-{errors,fixed-errors}.json,
camera-shuffle.log, camera-tennis*.log and per-project camera receipts.
Review projects: projects/AMD-Shuffle-BackgroundCamera and AMD-Camera-Tennis.
Original shuffle and AMD-Shuffle-DriftComparison preserved.

Final CLI/attention/camera regression run:34 tests and39 subtests passed (includes
six camera tests already counted above). Both earlier-sign271 and new-shuffle435
face archives pass source-identity validation. Final review copy has body/hand
40ms enabled and drift disabled. No finger/face inference algorithm was changed.

## Video-guided translation — 2026-12-04 (current work)
Implemented optional AMD GVHMR Video Position correction and Auto/Stationary/Moving
camera control. Defaults off; Moving bypasses fit. Control gates correction only,
not reconstruction camera estimation. Robust perspective translation fit to
confidence-weighted torso/leg observations, first original paired camera, 80ms
translation filter; no endpoint pin/zero velocity prior. Before contacts/drift,
after existing smoothing. Export audit repeats same helper, unwraps body adapter.
Single-actor overlay uses fixed fit camera when this corrected result is selected.

Verified GUI Apply Correction/prepared export and rendering all435 shuffle and
180 walking frames. Input walking: first6s of official OpenCV samples/data/vtest.avi,
10fps decoded to30fps; not a high-framerate accuracy test. Shuffle435/435 fits,
median12.38px, X range58.3->25.3cm, netZ23.1cm remains. Walking158/180 fits,
median1.86px, netX4.68m, netZ2.72m; preserves travel but scale not ground truth.
Walking inferredY rises82cm before contacts and contact warning reports residual
noncontact floor penetration. Do not claim accurate depth/floor. Fixed-Y fitting
was tried and rejected: it worsened depth drift on both clips. Original projects
preserved. Evidence work/video-position-gui.json and screenshots. 109 scoped
regressions passed, then48 focused including new tracker adapter passed.
Comparison copies: projects/AMD-Shuffle-VideoPosition and AMD-Walking-VideoPosition.

Multi-actor follow-up underway: discovery failed on installed newer Ultralytics
BOTSORT frame_rate constructor. Added signature-compatible construction, equivalent
FPS-scaled lifetime, callable OSNet adapter converting xywh to xyxy; legacy
inference protocol retained. Discovery now completes180frames with8 tracks;
IDs3 and4 visually consistent in sampled frames, selected for shared reconstruction.
Pending shared-scene GUI verification; do not claim completed multi-actor validation.

Multi-actor milestone: fixed CLI shared-scene preparation pointing at absent
runtime/python.exe; AMD now uses isolated interpreter, CUDA route unchanged.
Fresh two-person GVHMR FP16 reconstruction + correction + prepared export now
complete (retry reused cached image features). Full180-frame shared GUI scrub
passed, IDs3 and4 visible separately when their takes overlap; no scene warnings
or mesh errors, minimum estimated root separation2.70m (not ground truth).
Sampled screenshots show same IDs on respective pedestrians. HandFlow/face off;
no close-interaction/occlusion accuracy claim. Evidence work/multiactor-retry.log,
position-multi-review.json, review-AMD-MultiActor-Walking-*.png. Both singleactor
comparison clips rechecked with Follow Actor off; widened camera for walking.
Final corrected shuffle Xrange26.53cm/netZ23.43cm; walking Xnet4.681m/Znet2.695m,
Ynet11.85cm after contacts; floor warning remains. Shuffle left/right finger
parameters exactly equal before/after. work/video-position-final-metrics.json.
Final checks:122 scoped tests plus4 subtests passed (work/final-position-regressions.log).
Actual GUI Apply Correction/prepared export tested Moving(no fit), Stationary(fit),
Auto(fit), then restored Auto. work/video-position-modes.log. No standalone FBX
import tested. Review opens shuffle comparison with Video Position on, drift off,
Follow Actor off. Current limitations above remain; multi-actor improvement repairs
runtime compatibility, not a new joint multi-person reconstruction model.

## Foot angle investigation — 2026-12-04 (in progress)
User reports toe-lift/foot-orientation mismatch around shuffle GUI frame320.
Compared original GVHMR vs corrected HandFlow global ankle rotations at array
frames318-320: angular differences <0.000002deg; report maximum correction
ankle change0.0000045deg. Error originates upstream of contact correction,
not new translation fit. Do not solve by flattening or pinning toes.
FootMR is the existing ankle-only observation-based refinement; currently GUI
still disabled on AMD. Official foot checkpoint downloaded and hash-verified.
3,636,844-parameter ankle module loads on RX7600. Synthetic435-frame temporal
CPU/GPU check finite, max component difference2.265e-6 (0.453s CPU/0.969s GPU,
cold short test; not quality or total-runtime benchmark). WholeBody detector
2.55GB download pending. Isolated trial script work/trial_shuffle_footmr.py will
copy current comparison to projects/AMD-Shuffle-FootMR; original preserved.
No production FootMR support enabled and no real-foot quality result yet.

FootMR trial completed all435 frames on RX7600:133.797s (FP32, image batch1).
WholeBody checkpoint hash verified dbed01fd...16c; downloaded from catalog URL,
registered via existing import validator after ranged download. Temporary download
segments removed after validation. Optional AMD route now implemented (not yet
final GUI handoff): stage allowlist, checkbox, CLI, FP32/FP16 scheduling, bounded
batch1; CUDA resource plan unchanged, defaults remain off. Actual ankle-only
parameters preserve root, shape and all non-ankle body pose exactly. Adjacent
local ankle rotation p95 increases7.01->8.87deg, max13.60->18.59deg; refinement
is not a smoothing guarantee. Whole clip image angular median16.45->8.02deg;
array319 raised-foot24.32->4.26deg. This compares projected sole proxies against
the same WholeBody detector that conditions FootMR, not independent ground truth.
Evidence work/footmr-{angle-report,pose-invariants}.json and foot-observations.jpg.

Integrated test exposed preexisting prepare/person job argument omission for new
correction options: reconstruction reset video-position/body/hand smoothing/drift.
Implemented optional validated --correction-options JSON handoff, retains legacy
arguments when no extensions. Applies to single/person preparation; unit roundtrip
passed. GUI FootMR->HandFlow->correction/export underway in separate copy.

FootMR final verification: normal GUI reconstruction completed (243.42s including
cached body/hand observations,138.44s FootMR, correction and prepared export).
Initial automated scrub ran before preview finished loading, so its early
screenshots are NOT valid visual evidence. Reopened and explicitly waited for
loaded joints and camera data, then scrubbed all435 frames with no mesh errors;
work/footmr-review.log and footmr-gui-*.png are the final visual evidence.
Screenshot array319/GUI320 now shows raised toe; frame0/90/180/270/315/323/434
also captured. Original comparison untouched. Final FootMR copy preserves Video
Position on/Auto, hand smoothing40ms, body smoothing off (user's current setting),
drift off. Actual prepare->Apply Correction roundtrip verified these choices.
Corrected left/right finger arrays exactly match original comparison. Both
corrected_handflow_initial and corrected_handflow_footmr_initial pass currentness
and prepared export checks.137 tests+4 subtests passed. No standalone FBX import
or fresh FP32 body inference tested; FP32 scheduling unit-tested, FootMR itself
uses FP32 for both body profiles. Final project projects/AMD-Shuffle-FootMR.


## FootMR optimization — 2026-12-04
Implemented scoped FP16 WholeBody image inference on the pinned RX7600 runtime,
up to4 images/batch; low-memory mode or measured low headroom uses1. Existing OOM
retry retained. Temporal FootMR and heatmap decoding remain FP32; full435 frames,
flip augmentation and temporal context retained. Unverified AMD profiles retain
FP32/batch1; CUDA numerical path unchanged. Cache identities bind helper code,
image precision, runtime and image batch (keypoint cache). Prior user comparison
projects are untouched; trials are isolated in work/footmr-speed-full.

32-frame sweep: FP32b1/b2 8.10/8.02s, FP16b1/b2/b4 1.69/1.35/1.12s,
BF16b2 1.39s. FP16 SDPA b4 1.07s was marginal; rejected extra backend complexity.
Full435-frame production worker:26.5s inner stage,32-33s including startup vs
previous133.8s/138.4s. Peak allocated2.539GiB/reserved2.621GiB; sampled worker
RAM3.022GiB. Foot observation max delta0.125px; ankle angular median0.002deg,
p99 0.006deg,max0.014deg; root, shape and nonankle pose exactly equal. Projected
foot-angle median remains8.02deg; screenshot320 raised foot4.26deg. Reference is
original FP32 FootMR/its image observations, not ground truth. Fingers and final
contact/export logic unchanged; no new FBX import or full GUI replay in this task.
Evidence: work/footmr-speed-{sweep,full,angle-report}.json, final-worker.log,
cache.log. Normal worker fresh inference and immediate cache-hit verified.
Final scoped regressions:49 tests +4 subtests passed. Latest worker31.844s; immediate cache hit.


## MAMMA AMD feasibility — 2026-12-04 (in progress)
User wants fixed-camera multi-view MAMMA first; camera recording/synchronization
is subsequent work, not implemented. Private prototype under work/mamma-amd:
pinned source archives hash-verified, Windows adapters applied once. Isolated
runtime overlay reuses existing AMD packages read-only via .pth; new packages
install only into overlay. No MAMMA runtime registration or GUI enablement yet.
User downloaded checkpoint, verts_512.pkl and locked-head SMPL-X ZIP. Imported
all five assets through hash-validating importer (neutral/male/female bodies).
Deleted exactly these three Downloads files after verification as requested;
old models_smplx_v1_1.zip retained. SAM2.1 Large fetched and hash-verified.
Trained landmark component strict weight load and random-input RX7600 forward
finite (512 outputs); SAM2 Large random-weight image encoder also finite. These
are component tests, not reconstruction accuracy/timing. Private bounded Torch
triangle-distance/winding prototype matches synthetic CPU distance within1.6e-7m,
finite query gradients; OpenCV eight-connected mask cleanup tested. No native
CUDA comparison or production collision integration yet. Missing complete model
entry-point import checks, trained segmentation, actual multi-view fitting and
quality/memory validation. Preserve GVHMR/ExMR and original projects.
Evidence: work/mamma-{components,trained,geometry,overlay-setup}.log and
work/mamma-amd/*probe.json, import-verified.json. No complete MAMMA claim.

MAMMA follow-up: trained SAM2 image segmentation+CPU mask cleanup succeeds on
real shuffle frame319 (confidence0.985; visual inspection matches silhouette).
Full landmark entry point also processes that frame with strict trained weights.
Synthetic full 16-frame, two-camera fit completed using existing iteration
schedule: median vertex error2.78mm,p95 10.0mm,max32.6mm vs generating mesh.
This fixture supplies perfect projected landmarks, so no real-video accuracy
claim. Complete imports now work in private overlay after pinned dependencies.
Preparing real CMU Panoptic171204_pose1_sample cameras21/12,101 frames each,
with supplied calibration and lens undistortion; cm/Y-down converted to m/Y-up.
Camera00 was rejected for cropped feet. Public sample source links and checksums
recorded privately. Appearance-matching checkpoint download in progress.

MAMMA real two-view milestone: public OpenCLIP and YOLO verified; complete
101-frame masks for cameras21/12 succeeded in204.16s, peakGPU2.858GiB.
Mask count101/view; sampled frames0/50/100 visually match actor. RAM headroom
briefly fell below0.5GiB, so the existing eager SAM frame store is not yet a
comfortable16GiB workflow. Landmark stage51.45s/0.590GiB, all numeric arrays
finite;512 observations/frame/view. Normal full-iteration3D fitting running.
Evidence: work/mamma-amd/real-two-view/{masks,landmarks}-report.json,
observation-check.{json,jpg}, work/mamma-real-{masks,landmarks-pair,fit}.log.
No automatic calibration, multi-person collision, GUI or export verification.

MAMMA real two-view reconstruction VERIFIED (prototype only): full101-frame
fit completed257.125s (optimization251.75s), peakGPU0.442GiB. Standard config
50/500/100/25 maximum iterations unchanged; built-in convergence stopped main
stage at iteration125 (126 executed). Total stages512.735s (~8m33s) for101frames
(~3.37s) from2 fixed calibrated cameras. No inference cache reuse in these stages.
All predicted vertices/joints finite. Fitted512-vertex projection vs predicted2D
landmarks median2.307px(front)/2.324px(side),p95 13.87/7.82px at960x540; this is
internal consistency, NOT independent ground-truth accuracy. Visually inspected
frames0/25/50/75/100 in both views: body follows actor; head/hand precision not
established. Generated full101-frame side-by-side video, not full playback reviewed.
Evidence: real-two-view/{fit-report,reconstruction-check}.json,
reconstruction-check.jpg,reconstruction-comparison.mp4, work/mamma-real-fit.log.
Supersedes earlier pending complete inference/fitting checks. Prototype viability
established for one actor with known calibration, not production GUI readiness.
Next: bounded-memory segmentation, profile fitting/precision with quality
regression, reproducible AMD runtime packaging, normal worker/GUI/export tests.
Automatic calibration, synchronized camera recording, longer sequences and
multi-person collision performance remain unimplemented/unverified on AMD.

## MAMMA AMD optimization — 2026-12-04 (in progress)
User authorized precision/batch testing against completed two-view baseline.
Private hooks/outputs in work/mamma-amd/speed; baseline preserved. Landmark full
202-image sweep: FP32b2/b4 outputs exactly baseline; FP16b1/b2/b4 median 2D delta
0.023px,p95~0.074px,max~0.31px; BF16 max1.9-2.17px with no meaningful speed
advantage. FP16 candidate, final3D comparison pending. Stage totals include
load/startup and are not stable throughput rankings; per-camera profiles retained.
Testing SAM fused attention + bounded exact FP32 frame decoding, then encoder
batch sizes. Fitting candidate replaces one-hot512x10475 downsample matmul with
index selection; full reconstruction equivalence/performance not verified yet.
No production defaults changed or new MAMMA GUI/runtime registration.
Evidence: work/mamma-amd/speed/landmark-sweep.json and per-camera profile JSONs.

MAMMA optimization complete for local prototype fixture: fresh combined stage
sum381.061s vs512.735s (25.7% reduction); wall393.156s including process startup.
Selected SAM BF16/fast attention/batch1/exact lazy2-frame cache; landmarks FP16b1;
fit FP32/full-frame batch/exact one-hot indexing, unchanged iteration settings.
All101 frames in2 views compared; joint median0.368mm,p95 1.664mm,max8.63mm vs
baseline; reprojection/joint-second-difference nearly unchanged. Worst frames
61/62/63 visually inspected, no obvious body regression. Not bit-identical and
not ground-truth accuracy. Exact indexing-only test is fully bit-identical.
Rejected FP16/BF16 fitting, smaller fitting batches, SAM batch2/FP16, landmark
BF16, and traced fitting after measured tests. See docs/AMD_PERFORMANCE.md for
full table/limits. Persisted work/mamma-amd/optimized-profile.json with settings,
source hashes and reports. Baseline remains real-two-view; optimized comparison
speed/combined/reconstruction-comparison.mp4. No production MAMMA registration,
GUI enablement, installer or export claim; existing other pipelines untouched.
Further large gains require work on iterative fitting, now dominant(~245s).

## MAMMA fitting optimization follow-up — 2026-12-04
Verified full101-frame2-view fitting on prior combined observations:244.593s ->
98.156s observed-vertex/grouped-kinematics ->84.500s with per-stage immutable
observation cache. FP32, full frame sequence, original solver limits/early stop.
Internal geometry669 vertices preserves512 observations+all127 joints; final
output remains101x10475x3 full mesh. Guarded single-person supported-loss path;
unsupported/multi-person uses full geometry. No invented full-mesh collision data.
Final cached output bit-identical to98s version. Versus244s fit: joints median
0.158mm,p95 0.860mm,max3.293mm; rotations median0.280deg,max2.166deg; root max
0.619mm; reprojection/acceleration near baseline. Worst48/49/50 checked bothviews.
Random1/7/31-frame geometry/gradient tests passed; all101 outputs finite.
Evidence/settings in docs/AMD_PERFORMANCE.md and work/mamma-amd/optimized-profile.json;
result speed/fit-observed-cached/reconstruction-comparison.mp4. Full pipeline
rerun NOT done; ~221s stage total is estimate using previous masks/landmarks.
Prototype only: still no normal MAMMA GUI/runtime registration or export test.

Clarification after user question: MAMMA's native hand/finger fitting WAS active
in the benchmark. get_params_from_cfg includes left/right hand45D poses in stages
2/3 (confirmed logs). No separate dedicated finger detector is wired in this
installed route; run_ma_3d sets hand_joints_pred_pth=None despite optional external
hand-keypoint input support. Calling the timing body-only was misleading. Missing
validation is native finger accuracy on suitably detailed multiview hand motion,
not execution of MAMMA hand parameters. No dedicated face-expression pass ran.


## MAMMA saved-result GUI review — 2026-12-04
Implemented separate AMD model_viewable gate: MAMMA saved projects now open and
appear as “MAMMA (saved results)”. model_available still rejects MAMMA inference;
run_mamma also guards AMD explicitly, with a saved-result-only notice. Existing
ExMR/GVHMR FP16/FP32/InstantHMR availability unchanged. No runtime registration.
Published optimized full101-frame2-camera result to projects/AMD-MAMMA-Two-Camera
using native mamma_publish (initial, correction off). Import provenance and
prepared videos live inside project; original benchmark preserved. Fixture Y-up
normalized to native Z-up about shaped pelvis, with matching camera matrices.
All101x10475 imported vertices compared to benchmark: max error7.563e-7metres.
Native mesh, rig/BVH preview assets generated; FBX export not tested this turn.
Verified visible GUI mesh, playback/loop and switching both camera thumbnails.
GUI left open on that project. No new reconstruction, correction or face pass.
Private reproducibility scripts: work/import_mamma_gui.py and
work/check_mamma_gui_import.py. Normal AMD MAMMA inference packaging remains next.


## MAMMA AMD reconstruction integration — 2026-12-04
Supersedes saved-result-only scope above: all six GUI stages use an explicitly
registered isolated ROCm runtime; dropdown MAMMA (AMD Optimized). Promoted tested
BF16 SAM, FP16 landmarks, sparse/grouped/cached FP32 fitting. Engine, helpers,
SAM source and package identities checked. Upstream CUDA routing retained.
Guide: ../AMD_MAMMA.md. Five CPU regression checks: tools/test_mamma_amd.py.
Fresh GUI-button reconstruction: 101 frames/3.37s, 2 synchronized calibrated
static cameras, one person, correction off; total267.89s. Process times:
prepare6.73s, masks108.91s, landmarks25.12s, camera0.98s, fit89.80s (solver84.40s),
publish12.53s. All101-frame meshes/joints finite. Project AMD-MAMMA-GUI-Fresh,
generation b11bc2a5b143f5f6cd2c6a3f; resources.json files and
work/mamma-amd/gui-button-test.json. Fixed 5-zero OpenCV / 4-zero capture-schema
calibration conversion, rejecting nonzero distortion. Fixed publication preview
race: internal camera restore allowed while worker finishes; user imports remain
blocked. Qt test reproduced ordering, playback, camera2 and motion correction;
work/mamma-amd/gui-restore-test.json. Reopened normal GUI and visually verified
playback. Corrected FBX exported through native export worker, binary header valid:
work/mamma-amd/gui-test-corrected.fbx (304748bytes). Blender reimport not tested.

VGGT-Omega public mirror installed only after exact4576706117-byte / SHA256
c02da418b18bb01d0392598d3f6147366bcde1bb70fd08a5e3bf7925b0667934 check.
Provenance: work/mamma-amd/vggt-download-receipt.json (1kaiser/vggt-omega-jax,
pinned a8c3a71). Temporary range chunks cleaned, installed weights retained.
GeoCalib separate AMD overlay (kornia0.7.4/kornia_rs0.1.9) passed real GPU image
calibration. Automatic-camera test: ordinary attention spilled5.34GiB shared GPU
memory and was stopped; enable supported AMD fast attention for mamma_camera.
BF16 optimized 6-background-image camera+gravity trial finished38.55s. VGGT
relative rotation error1.93deg vs known cameras (estimated fx638.8/660.0 vs
698.6/697.9). GeoCalib gravity rejected: temporal up disagreement38.0/27.9degrees
in dome room. Kept strict rejection; NOT an approved automatic reconstruction.
Diagnostics retained under projects/AMD-MAMMA-Auto-Camera-Test/mamma/inference/
calibration-fast-attention and work/mamma-auto-camera-fast.log. Worker now saves
gravity-observations.json even when consensus fails. Automatic calibration runs
on AMD but no successful end-to-end automatically calibrated result verified.

Remaining: automatic-camera success/quality on suitable real footage; multi-person
AMD fitting; clean-install distribution of the prepared runtime/engine adapters.
No automatic synchronization, camera recording or dedicated MAMMA face pass.
The app is open on the corrected manual-camera comparison project. No push yet.


### Automatic calibration investigation paused by user (2026-12-04)
User explicitly requested pause; do not resume tests until asked. No calibration
fix shipped and no automatic full reconstruction approved yet. User screenshot
now confirms official VGGT-Omega access granted; installed weights already work.
CPU/AMD GeoCalib ablation agrees: indoor dome gravity errors ~22-63deg are model
failure on this scene, not AMD numerical error. Evidence work/mamma-amd/
gravity-ablation.json and gravity-ablation-cpu.json. Existing checks unchanged.
Added raw camera diagnostic camera-estimates-raw.json in mamma_camera.py;
calibration-geometry trial still rejects gravity. Sole landmark plane prototype
was inaccurate (~10-18deg), not adopted.
Promising UNINTEGRATED prototype: full VGGT dense depth with BF16 aggregator,
FP32 depth/camera heads, AMD fast attention. Two views peak2.87GiB, first
load+inference16.36s. RANSAC background floor fits across frames0/60/90 have
0.76-2.57deg per-camera up error vs reference; spatial holdouts <=0.99deg.
Six directions satisfy existing angular consensus thresholds (camera RMS0.79deg,
p90 residual1.81deg, time holdout0.69deg). This was a diagnostic reuse of angular
checks, NOT production uncertainty calibration or acceptance.
Official public outdoor four-camera example downloaded to work/mamma-amd/
outdoor-example (426frames/30fps each). First-frame dense-depth floor estimates
0.58-0.82deg from supplied reference, relative camera rotations0.75-1.41deg.
Reference calibration used for evaluation ONLY. Scripts: work/probe_mamma_
background_depth.py, probe_mamma_background_depth_temporal.py,
probe_mamma_outdoor_depth.py, probe_floor_robust.py. Outputs background-depth*.npz
and outdoor-example/depth.npz. Public provider certificate expired; downloaded
only public example video data using same certificate exception as official
example script. No credentials sent.
Next: implement defensible floor candidate selection with actor exclusion,
spatial coverage/holdouts, camera/time consensus and physical ground evidence;
reject ambiguous/non-floor surfaces. Validate second-scene temporal samples,
negative cases, full automatic reconstruction and actual GUI flow. Keep manual
calibration and strict GeoCalib checks. Do not claim arbitrary videos simply work.
GUI remains on manually calibrated comparison AMD-MAMMA-GUI-Fresh. No push.


### Automatic calibration resumed (2026-12-04; validation in progress)
User resumed and explicitly requested a real GUI-button reconstruction as well.
Implemented AMD-only depth-plane orientation in mocap/mamma_floor.py, with
spatial planarity/coverage/holdouts and strict all-camera/all-time consensus.
GeoCalib remains an independently checked fallback; CUDA orientation unchanged.
Camera samples now span start/middle/end. Added full-take visible-landmark
reprojection and cheirality checks. New files participate in inference identity.
Six CPU synthetic/rejection tests pass (tools/test_mamma_floor.py); five existing
AMD routing/manual-calibration tests pass. VGGT installed file rehashed against
pinned SHA and registered with app receipt (previously absent), no model change.
First fresh automatic indoor run: all101frames/2cameras,303.469s complete, project
AMD-MAMMA-Automatic-Indoor, generation4275defa419dcb3aa3b70424. GUI playback
visually checked. This generation predates start/middle/end and full-take checks;
final GUI rerun still required. Final camera-only v2 trial passes all101frames,
up error1.59-1.91deg, relative rotation2.04deg vs supplied cameras. Focal estimates
remain about10-12percent low; approximate calibration, not measured accuracy.
First automatic motion vs supplied-calibration run: whole-take root-relative
single-similarity-aligned joint median1.01cm/p901.85cm, alignment scale1.091.
This comparison is NOT motion ground truth or absolute scale accuracy.
Private camera refinement from actor landmarks reduced 2D error but worsened
reference rotation2.04->9.14deg; NOT adopted (probe_mamma_camera_refine.py).
Outdoor full426frame/4camera/2person run started, request
cache/mamma-jobs/a4aef9a70d2f41a79c668cd9a685dfed.json; still in mask processing.
Evidence work/mamma-amd/auto-*-pipeline.json and auto-indoor-*-quality/comparison.
Do not claim outdoor pass, final GUI reconstruction, or export until verified.

Outdoor calibration now PASSED: all426frames,4cameras,2people;66.297s stage
(60.703s worker),3.16GiB peak allocated VRAM. All frames supported in every view,
positive-depth fraction1.0; median reprojection1.14-2.50px,p903.48-6.06px at1080p.
Relative camera rotation errors0.20-1.10deg vs reference. Floor consensus passes;
no GeoCalib fallback needed. Both actors retain matching IDs across all4views.
Mask stage986.532s; landmarks285.218s. Outdoor 3D fitting STOPPED at user request;
request a4aef9a70d2f41a79c668cd9a685dfed, generation417fc9b4c01e4ae41467f75e.
Latest code evidence work/mamma-amd/automatic-calibration-tested-code.json.
User prioritized the indoor GUI test over outdoor full motion. Outdoor calibration
passed; outdoor motion fit/publication is incomplete and is not required now.
Still required: actual GUI-button indoor reconstruction, playback/camera switching. Existing GUI window title AMD-MAMMA-Automatic-Indoor.
No code changes planned before these finish. Do not start competing GPU jobs.

GUI-button run e2c5f278d3c78bb88813dd1c stopped at2m52s during camera loading:
Resource Safety measured1.24GiB free RAM below1.27GiB reserve. No calibration
result was produced; this was not a geometric rejection. User closed apps; free
RAM7.81GiB before fresh GUI retry at21:58. Interrupted stages are retained for
diagnosis but current MAMMA prepare does NOT resume incomplete generations.
Retry evidence work/mamma-amd/gui-automatic-retry.json.

GUI retry also hit RAM safety (0.57GiB) in forced Low Memory mode. Diagnosed
AMD GUI forcing CPU offload, unlike prior automatic worker tests. AMD camera
loader now uses meta assignment even for offload and detaches remaining FP32
mmap tensors; floor layers upload as converted. Low Memory still peaks close
to the system reserve. Automatic camera test with GUI resident passed22.21s,
minimum free RAM2.32GiB; same reprojection results. MAMMA AMD GUI now selects
Automatic adaptively (other AMD workflows retain Low Memory). OOM fallback and
Resource Safety unchanged. New actual GUI-button run started22:10, request
60dd170d87b8463c8cee652062a9666f; evidence gui-automatic-final.json.


### Final automatic calibration GUI handoff (2026-12-04)
COMPLETED fresh GUI-button indoor automatic reconstruction:4m51s,101frames,
generation6374c0b06aa37c372ffed70d in AMD-MAMMA-Automatic-Indoor.
Camera stage21.687s, peak working set6279901184bytes; monitored minimum free
RAM1.946GiB. Resource Safety stayed enabled; no thresholds loosened. All101
frames pass geometry checks and fitted poses/translations are finite. Camera
estimates equal prior successful v2, relative rotation2.04deg vs reference.
GUI playback, pause, camera2 switching and seeking toframe90 visually verified;
new result remains open atframe90/camera2. Settings-changed warning fixed.
Final outdoor camera-only recheck39.169s passed426frames/all4views with identical
camera-world values. Full outdoor fit remains cancelled at user's direction.
Evidence: work/mamma-amd/gui-automatic-final.json,gui-final-ram.json,
auto-indoor-quality.json,auto-outdoor-final-camera.json. Six floor tests and five
AMD routing/calibration tests pass; git diff --check clean. No commit/push made.
Known limits: approximate board-free floor/intrinsics/height scale, fixed
synchronized cameras with overlap/visible floor; no arbitrary-scene guarantee,
no automatic synchronization or direct capture. MAMMA clean installer pending.


### Repository publication (2026-12-05)
User requested publishing all accumulated project changes and deferring automatic
video synchronization as an issue. Enabled the fork's previously disabled issue
tracker and created https://github.com/jankes44/RGBMocap-AMD/issues/1.
Publishing MAMMA AMD GUI/runtime adapters, calibration, fitting optimizations,
verification tools and documentation. Private models, runtime/engine installs,
recordings, exports, caches and machine receipts are excluded. MAMMA automatic
synchronization/direct capture and a clean-install downloader remain unimplemented.
Pre-push checks:11 targeted tests passed;26 changed/new Python files parsed;
git diff --check passed. Prior actual GUI/calibration evidence remains above.
