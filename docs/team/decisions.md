# Decisions

2026-12-03: Try native Windows AMD stable packages first. AMD packages explicitly cover gfx1102; this avoids introducing WSL routing into the Windows application. Windows 10 compatibility remains experimental.

Use the authoritative runtime lock for ExMR dependencies; root requirements files are historical fingerprints per BUILD.md. Do not run the standard installer to replace the AMD trial with CUDA packages.

2026-12-03: Native AMD GPU trial passed on the installed Windows 10/driver. Continue with an opt-in CLI profile; keep managed CUDA verification unchanged. Use upstream ExMR package URLs/hashes where compatible; Hydra requires OmegaConf 2.3.1 in the combined experimental CLI environment.

2026-12-03: Initial Sapiens CPU model allocation exceeded available host RAM. Implement AMD-only Low Memory meta initialization and per-tensor checkpoint transfers; preserve precision and exact checkpoint data. Test strict key/shape checks and conversion equivalence; full real-image run required before claiming this path verified.

2026-12-03: At the initial milestone weights were missing. Body files must come from the user's registered downloads; an accessible SAM mirror is acceptable when every file matches the upstream pinned checksum. Never claim synthetic network/FBX tests are video reconstruction. First full test will omit native contact correction until a cp312 CPU module is built.

2026-12-03: Real 30-frame reconstruction passed tracking and Sapiens, but SAM CPU initialization exhausted host RAM. AMD body-feature loading now initializes on GPU and memory-maps the pinned CPU checkpoint, preserving dtype and state-loading semantics. This passed all 30 SAM frames. HaMeR CPU initialization subsequently hit the RAM guard; its AMD initialization is moved to GPU while checkpoint loading remains on CPU. Full retry is pending. Cache identities include the modified SAM loader; feature-source hashes include both feature loaders.

2026-12-03: HaMeR GPU initialization passed. Complete video-derived ExMR reconstruction and FBX export/reimport passed (65 bones, 30 frames). Retain experimental CLI scope and --no-correction; do not generalize this smoke test to GUI, long videos or motion-quality validation.

2026-12-03 GUI milestone: add tools/amd_gui.py and a desktop shortcut using the isolated environment. Verify ROCm in a child process so the editor does not retain Torch/GPU inference context. Replace only .venv-amd/Scripts/pythonw.exe with the standard CPython venv GUI redirector bundled in this Python installation (uv wrapper opened a console); preserve pythonw-uv.exe backup. AMD GUI selects ExMR and Low Memory, disables unavailable cp312 contact correction and unsupported model selections. Existing CUDA launcher/settings remain unchanged. Preserve loaded camera selection; static camera is the startup default. GUI reconstruction/FBX test is in progress.

2026-12-03: Desktop workflow verified through real Windows UI actions: open video, reconstruct, native FBX export, hardware diagnostic. Blender reimport passes. Keep desktop shortcut as the no-command entry point. Leave the app open with the test result. GUI adaptation is complete for the installed ExMR workflow; correction and other models remain separate work.


2026-12-03 fork/relocation milestone (supersedes earlier correction blocker):
Build the CPU correction module with MSVC/CMake for Python 3.12 and load only
an ABI-matching module from .runtime/native in AMD mode. CLI correction,
corrected FBX reimport and 30 targeted tests passed. GUI controls enable when
that module exists. Publish as RGBMocap-AMD, explicitly experimental; do not
claim other models or clean-machine installation verified. Keep runtime,
registered models, user projects and raw machine evidence out of Git.

2026-12-03 installer decision: use an isolated AMD bootstrap and a separate
reviewed package lock, preserving CUDA installers. Include a pinned cp312 CPU
correction binary so end users need no compiler. Profile availability is not
hardware validation: label all GPUs beyond RX 7600 experimental and reject
unmatched/ambiguous GPUs. Separate runtime success from registered weight
readiness. Clean-folder testing must not reuse the existing Python environment.

2026-12-03 performance: preserve SAM BF16 and use scoped experimental fused
attention only on the measured gfx1102/version combination. FP16 provided no
throughput benefit. User explicitly expanded optimization to the complete run;
test other stages independently before extending the policy. Do not equate
isolated warm timings, resumed runs or finite features with cold-run performance
or validated motion accuracy. Preserve the user's original cancelled project.

2026-12-03 full-run follow-up: extend scoped fast attention to Sapiens after
paired tests measured 34% less inference time and subpixel keypoint differences.
Keep Sapiens batch 4, HaMeR batch 8 and existing motion attention; their larger
batches/other attention settings did not provide a material benefit. Two full
joined-worker runs reproduced slow SAM after Sapiens despite fast standalone
and resumed workers. Isolate ExMR stages on AMD while retaining per-phase actor
batching and the existing CUDA connected pipeline. This is an empirical routing
workaround, not a proven diagnosis of the underlying ROCm behavior. Fresh full
validation passed in 324.096s with no cached project stages; playback and
448-frame corrected FBX reimport passed. Installer retry and shortcut preservation
also passed. 53 targeted tests pass including AMD/CUDA queues.

2026-12-03 GVHMR: add body-only AMD routing without changing upstream FP32
inference, flip testing or temporal context. Keep optional refinements disabled
until separately adapted. Per user request, hide unsupported model workflows
from the AMD selector while retaining implementation and CUDA UI. Preserve
saved results and isolate comparison outputs. Installer now checks/downloads
GVHMR support assets as well as importing the model modules. The 4m44s fresh
run demonstrates only a modest speed gain over ExMR, not a real-time workflow.

2026-12-03 precision follow-up: supersede the tested RX 7600 GVHMR FP32 feature
policy with scoped FP16, retaining FP32 motion/decoding and upstream CUDA.
Both FP16/BF16 passed feature trials; FP16 was faster and closer to FP32.
Full corrected run/export validated. Include precision in cache identities.

2026-12-03 InstantHMR: isolate DirectML from ROCm packages and preserve native
MHR outputs. Two fresh full-video trials passed (~41–43s), but no world/contact
correction or rig export exists. Keep it out of the supported GUI dropdown until
those workflows are implemented and tested. Treat it as a promising fast-preview
experiment; do not infer animation-rig semantics from its 70 landmarks.


2026-12-03 Instant integration follow-up: implement requested GUI/native MHR127
correction and FBX while preserving ExMR and two separate GVHMR precision
choices. Fit2 plus symmetric temporal filtering improves roughness, but does
not fix the underlying crouched pose bias. Operational tests passed including
full GUI reconstruction, Apply Correction, switching and 448-frame FBX roundtrip.
User's timeline screenshot comparison showed fragmented Instant foot contacts
where ExMR/GVHMR agree on long stances. This supersedes any readiness inference
from residual slip metrics. Hold quality-ready publication; do not copy contact
labels from another pipeline or tune against this clip's frame numbers.


2026-12-03 false-unlock fix: replace the Instant flat-ground detector's reliance
on drifting 3D speed with image-space stance evidence where observations are
valid. Keep 3D height/flight guards and unknown fallback. Detection alone failed
because the solver fought camera/root drift; integrate horizontal drift removal
only across image-confirmed support before correction. Actual steps and unknown
intervals retain source displacement. Do not copy other pipelines' lock timings.
Paired fixed-window metrics, synthetic safeguards, fresh full GUI reconstruction
and FBX roundtrip support this fix. The earlier quality-publication hold is
resolved for this defect; publish as experimental with residual pose/occlusion
limits, not as ground-truth-quality capture.


2026-12-03 HandFlow adaptation, paused by user before final validation:
Keep HandFlow optional on GVHMR FP16/FP32, default off for new AMD work.
Preserve body/wrist tensors and separate finger/corrected results. Prefer measured
FP16 image backbone + batch 8; leave head/temporal/geometry FP32 and experimental
attention off because the short trial showed little added benefit. Empty
initialization plus chunked mmap checkpoint transfer addresses RAM pressure
without disabling Resource Safety. Full FP32 GUI baseline passed; optimized
candidate full run was interrupted at user's request. Do not publish readiness
claims until full optimized run, FBX and playback validation complete.


2026-12-04 HandFlow resumed and verified: full optimized GUI run passed with only
3.18 GiB available RAM at startup, Resource Safety ON. Retain the chunked loader,
FP16 image backbone/batch 8, FP32 remaining stages and math attention. Finger
inference 156.203 -> 70.016s; total add-on/correction/preview 200.299 -> 117.246s.
Full numerical comparison, finger-local FBX animation and GUI playback passed.
Resolve yesterday's publication hold for operational adaptation; retain explicit
limits on ground-truth finger quality and untested AMD hardware/clean installs.

2026-12-04 user correction and HandFlow quality experiment: do not infer pose
accuracy from whole-clip hand detection coverage. Source clip and captured
intermediates show HaMeR recognizes the extended right fingers but temporal
HandFlow curls them too early. Window overlap/ODE tuning did not solve this.
Keep the image-detail hybrid in a private comparison project: it improves the
reported pose but raises typical adjacent-frame movement. Do not silently ship
it as a universal correction or claim the model is fixed. Existing production
HandFlow, GVHMR body precision choices and original user project stay intact.

2026-12-04 visible-detail integration approved after user reviewed the hybrid:
use centered 60 ms SO(3) Gaussian smoothing of visible HaMeR observations within
contiguous detection runs. Keep HandFlow weak/missing-observation fallback and
body/wrists unchanged. 40/60/80 ms trials favor 60 ms as a compromise between
jitter and gesture softening; measured curl threshold moves one 30 fps frame.
This becomes AMD's optional HandFlow policy, explicitly documented, without a
new model download or changing CUDA inference. Do not equate acceleration-change
reductions with accuracy, and do not claim a universal sign-language solution.

2026-12-04 AMD face capture: retain upstream CPU MediaPipe and separate facial
sidecars rather than involving ROCm or changing body/hand inference. Load its
isolated optional dependency cache before NumPy import to avoid mixed runtimes.
Use verified uv when the AMD environment has no pip; release-host fallback must
verify both the official PyPI wheel and pinned executable. GUI contours are a
preview, not facial mesh deformation or embedded FBX facial animation. State the
need for a compatible facial rig/importer, and do not claim an external-engine
import test from CSV validation alone.

## 2026-12-04 — Animate the local SMPL-X face and export it
User requested actual default-character facial deformation and export, with
Blender available. Use native expression directions and jaw plus local eyelid
shapes fitted to the existing face capture. Keep face capture, overlay, mesh
animation and export switches distinct. Preserve body/finger motion and keep
registered geometry out of source control. Generic FBX embeds shape keys using
Blender; unsupported export combinations report errors. Native control names are
not advertised as ARKit-52. The first knee comparison mistakenly used legacy rebound geometry. The subsequent
investigation below supersedes that diagnosis. A separate upper-body-only policy
remains future work.

## 2026-12-04 — Export the actual preview surface
The knee regression came from using the legacy rebound display cache, which the
GUI intentionally ignores. Bind the native source surface to the exported rig
instead. Validate exports against independently evaluated native geometry, not
against the same intermediate cache used by the exporter. Keep body/finger
rotations and inferred leg poses unchanged; this is a mesh export fix.

## 2026-12-04 - Body smoothing is explicit and precedes contacts
Keep the approved finger policy untouched. Add a default-off 40 ms body option
inside Motion Correction instead of silently filtering inference or the rendered
mesh. Filter rotations on SO(3), with symmetric time-based windows; preserve
source predictions so unchecking and Apply Correction reconstructs the original
route. Compare the candidate in a separate project and retain source-preservation
export audits against the requested smoothed reference, rather than disabling
the audit. Foot locks must be measured after the smoothing/contact pipeline.

## 2026-12-04 - Three explicit body smoothing strengths
Expose40/60/80 ms rather than changing the approved default. Retain40 for existing
projects and validate supported values centrally. Use the same strength in the
contact input filter and export validation reference. Do not silently update the
preview on selection; retain the normal Apply Correction transaction. Finger
pose tensors remain untouched for every strength.

## 2026-12-04 - Wrist orientation is part of AMD HandFlow
Per user correction, do not expose a separate wrist correction toggle. When
HandFlow is selected, use detected HaMeR orientation for wrists with confidence
fallback, leaving the approved finger policy untouched. Preserve source body
motion in its own result; do not force palms together or fake arm contacts.
Evaluate extra detector/crop/temporal work before offering a quality slider.
The two-clip pilot did not show a consistent benefit, so retain existing costs
and omit a speculative power control. Revisit with stronger evidence.


### 2026-12-04: Fix identity/fusion before optional hand smoothing
User requires whole-video testing and regression of the earlier signing clip,
not only favorable palms frames. HandFlow wrists remain automatic; no separate
wrist correction switch. Implemented AMD handedness-aware assignment and robust
wrist fusion, with optional extra hand/finger smoothing in Motion Correction.
Do not treat lower angular jumps as proof of accurate signs. No power-level UI:
prior crop/diffusion experiments did not demonstrate consistent improvement.


### 2026-12-04: Image-guided overlap placement; face filter controls
User clarified that stable wrong X poses are insufficient. Projection comparison
showed GVHMR wrist spacing disagreeing with HaMeR wrist observations. Implemented
bounded shoulder/elbow IK only around confident overlapping hand detections,
retaining body-inferred depth and hand world orientation. No prescribed X pose,
new depth model or collision solve. Earlier clip has no qualifying overlaps.
Face capture has348/480 valid Hunchback frames; recovery after gaps is a separate
failure from ordinary jitter. Added optional40/60/80ms centered face filtering,
isolated-spike rejection and recovery blends, shared across preview and smoothed
face exports. Raw captures remain untouched. Existing light filter remains with
the option off. Do not equate smooth coefficients with accurate occluded speech.

### 2026-12-04: Bounded hand interaction after smoothing
User identified intersecting palms at Hunchback GUI frame278 and requested
crossing depth. Added hand_interaction.py to AMD corrected HandFlow only, after
optional body/hand smoothing, mirrored in the export source-preservation audit.
Uses stable median body-inferred depth per confident box-overlap interval and
sampled surface separation, capped6cm total. This is NOT a learned RGB depth or
occlusion-order estimator. Sustained near, opposing, parallel palms get bounded
wrist orientation alignment and two-bone arm IK; all finger angles stay exact.
A full-hand contact envelope was rejected after GUI QA: thumbs pushed palms
visibly apart. Palm patches now drive contact; residual thumb collisions are
explicitly accepted as a limitation, not described as collision-free anatomy.
Earlier signing clip with no qualifying overlaps remains an exact no-op.

### 2026-12-04: Adjustable horizontal drift correction
Shuffle clip has435 frames. Raw GVHMR net X/Z displacement -0.278/+0.467m;
contact correction adds at most1.46cm horizontal displacement, so it is not the
main source of travel. User authorized an adjustable GUI correction and full
clip testing. Implemented opt-in0–100% horizontal detrending after smoothing,
before hand interaction/contacts; one-second Gaussian residual trend plus
endpoint linear trend. 100% cancels net travel before contacts; it retains fast
weight shifts instead of freezing root position. Height/heading/fingers and
local pose unchanged by the detrending helper. Recompute foot targets after
this pass. Mirror it in export source audit and hash freshness. Default off
preserves previous motion. User must choose this stationary-performance prior;
it does not infer actual camera motion or distinguish intentional locomotion.


### 2026-12-04: Background rotation and camera-space overlay are separate
GVHMR consumes camera angular velocity, not measured camera translation. AMD
now computes masked SIFT/LK matches on canonical frames at ~4 Hz, with robust
rotation fits validated on held-out correspondences or calibrated COLMAP
two-view geometry for parallax. Insufficient/ambiguous intervals hold rotation
and are reported. Stationary classification requires >=80% accepted intervals
and <0.1 degree accumulated excursion; suppress tiny rotation noise only after
that evidence. Drift correction stays opt-in; do not silently flatten travel.
No new weights/packages; pinned pycolmap3.11.1 was already installed.

The shuffle's camera-space pose has16.1px median joint error, but its original
world prediction through the first-frame camera has110.4px. Fix single-actor
AMD video overlays using original per-frame global/incam root mappings. These
mappings are not visual odometry, do not modify inference, and must never be
used as physical camera gizmos/export paths. Keep selected local/body corrections
visible, even when they worsen image alignment. Preserve upstream CUDA behavior.
Camera receipts bind the rotation file and successful motion output by SHA-256;
missing/mismatched receipts invalidate the AMD GVHMR stage cache.

## 2026-12-04 — Video position is an optional observation fit
Use camera-mode dropdown rather than an ambiguous camera-not-static checkbox:
Auto requires positive background stationary evidence; Stationary is explicit user
assumption; Moving skips fixed-camera translation fitting. Do not pin walking.
Keep legacy drift reduction separate and off in comparisons. Single-view metric
depth/floor accuracy remains unverified. Reject fixed-original-Y fit because actual
shuffle/walking experiments increased depth error. Preserve original motion and
all finger coefficients; corrections/export use identical source-audited fitting.

## 2026-12-04 — Refine foot angles from observations, keep locking separate
Raw GVHMR ankle angle caused shuffle mismatch; existing correction preserved it.
Use optional upstream FootMR heel/toe-conditioned refinement, not forced flat
feet. Full435-frame trial improves image-angle median and reported raised toe;
retain original result and avoid claims of perfect 3D angles or smoother motion.
AMD uses conservative FP32 image batch1; temporal context unchanged. Preserve
new correction preferences through validated prepare/person argument transport.


## 2026-12-04 — Faster FootMR without temporal/observation shortcuts
Supersedes initial conservative FP32 image policy on tested RX7600 only. Use
FP16 WholeBody image evaluation with batch ceiling4; keep CPU heatmap decoding
and learned ankle sequence FP32. Full-clip measured maximum angular deviation
0.014deg justified the automatic optimization. BF16 was less precise without
speed benefit; SDPA gain too small to justify another backend adaptation. No
frame skipping, model replacement, or removal of mirrored-image testing. Keep
original projects/results and conservative behavior on other AMD hardware.

## 2026-12-04 — MAMMA AMD feasibility boundary
Use a private isolated overlay and supplied synchronized fixed-camera calibration
for the first AMD trial. This separates GPU/runtime compatibility from camera
estimation quality and preserves the working GVHMR/ExMR runtimes. Verified one-
actor two-view101-frame reconstruction; do not register the experimental overlay
as a validated CUDA runtime or enable GUI MAMMA on that basis. CPU8-connected
mask cleanup and bounded Torch SDF remain private prototypes; the single-actor
real test does not validate multi-person collision behavior. Recording/autosync
is a later feature. See state.md for measurements and remaining work.

## 2026-12-04 — MAMMA measured optimization selection
Keep fitting FP32 with the full temporal batch and normal convergence settings:
reduced precision/chunking were slower, with larger geometry differences.
Accept exact one-hot downsample indexing (full fit bit-identical); reject tracing
for only11s additional saving and altered rotations. Use SAM BF16/fast attention,
encoder batch1, exact lazy FP32 frame storage; FP16b1 landmark prediction.
Fresh complete two-view test and numerical/visual comparisons recorded in
AMD_PERFORMANCE.md. Selection is a local RX7600 prototype, not a GUI-ready
runtime profile or a guarantee for other clips/GPUs. Preserve baseline outputs.

## 2026-12-04 — MAMMA fitting computation reduction
Accept guarded observed-vertex FP32 evaluation, grouped joint transforms and
immutable per-stage observation caching for the tested single-actor fitting path.
Keep full geometry for multi-person/unsupported losses and final mesh generation.
Preserve iteration/convergence and existing loss/closure semantics. Full101-frame
fit84.5s vs244.6s with submillimetre median joint change; cache itself bit-exact.
Detailed evidence/limitations: AMD_PERFORMANCE.md. This supersedes the earlier
claim that one-hot indexing alone is the selected fitting optimization. Prototype
GUI/packaging scope remains unchanged; do not claim a fresh full-pipeline timing.


### 2026-12-04 — Separate MAMMA result viewing from AMD inference readiness
User requested the completed prototype in the GUI. Reuse native MAMMA publication
and multi-camera review; expose saved results without registering the experimental
runtime or enabling new inference. Preserve the benchmark and record coordinate
conversion in the separate imported project. This supersedes “no GUI enablement”
only for saved-result review; production reconstruction readiness is unchanged.


### 2026-12-04 — Enable explicitly verified local AMD MAMMA inference
User requested processing their own synchronized camera videos from the GUI.
Keep isolated AMD receipt/runtime, preserve NVIDIA installer and paths, promote
only previously measured optimized defaults. Use official landmark-visibility
loss in AMD to preserve the measured fit; CUDA retains its existing weighting
bridge. Automatic camera calibration requires independently verified GeoCalib
support and VGGT weights; do not silently substitute supplied/sample cameras.
Native fixed-camera GUI workflow reused; recording/synchronization remain separate.

AMD camera verification: enable supported ROCm fast attention for VGGT to avoid
math-attention shared-memory spill. Preserve gravity rejection on the dome sample;
never substitute its known cameras into a claimed automatic result. Preserve raw
gravity observations when rejected so failures can be diagnosed.


### 2026-12-04 — Board-free AMD camera orientation from validated background depth
GeoCalib dome errors reproduced on CPU and GPU; do not lower its acceptance
thresholds. Use VGGT dense depth with actor-excluded background proposals,
planarity/spatial holdouts and strict camera/time consensus. Retain GeoCalib as
an independently checked fallback. Validate visible motion over the full take,
including reprojection, positive depth and sufficient triangulation baseline.
Keep reference cameras strictly evaluation-only and retain height as a scale
assumption. Private actor-landmark camera refinement was rejected: better 2D
error but worse camera rotation against reference.
User chose to stop the long outdoor two-person motion fit after its successful
426-frame/four-camera calibration checks and prioritize a real fresh GUI-button
indoor reconstruction. Do not describe the outdoor full motion fit as complete.


### MAMMA GUI RAM routing (2026-12-04)
Forced Low Memory CPU offload twice stopped actual GUI automatic calibration
at the system RAM reserve on the16GiB PC. MAMMA now uses Automatic GPU routing
on AMD; other workflows retain their verified Low Memory policy. Isolated
camera stage with GUI resident passed22.21s with2.32GiB minimum free RAM.
Keep OOM fallback and Resource Safety. Avoid disposable FP32 allocations in
AMD camera loading and upload depth aggregator layers while converting.
This changes allocation/routing, not weights, precision or geometry checks.
Final whole-GUI run passed4m51s with safety enabled (generation6374c0b06aa37c372ffed70d);
full indoor geometry, playback and camera switching verified. Outdoor camera-only
recheck39.169s preserved identical estimates across all426frames.
