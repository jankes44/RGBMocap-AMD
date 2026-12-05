# AMD performance measurements

Tested 2026-12-03 on RX 7600 8 GiB, Ryzen 5 5500, 16 GiB RAM,
Windows 10, torch 2.15.0+rocm10.2.0. Other cards are not covered by these
measurements. All tests preserve input resolution and frame count.

## SAM body feature sweep

Sixteen frames sampled across a 448-frame, 30 fps capture. Fresh processes,
eight warm-up frames, GPU synchronization around timing. Model loading is
excluded. Fast-attention rows report the median of three measured runs.

| Attention | Backbone precision | Batch | Seconds / 16 frames | Peak allocated GiB |
| --- | --- | ---: | ---: | ---: |
| Math | BF16 | 1 | 7.979 | 3.565 |
| Math | BF16 | 2 | 6.902 | 3.789 |
| Math | BF16 | 4 | 6.438 | 4.239 |
| Math | BF16 | 8 | 60.530 | 5.137 |
| Math | FP16 | 4 | 6.530 | 4.236 |
| Math | FP16 | 8 | 60.010 | 5.130 |
| Experimental fused | BF16 | 4 | 3.676 | 3.625 |
| Experimental fused | BF16 | 8 | 3.283 | 3.907 |
| Experimental fused | FP16 | 4 | 3.695 | 3.623 |
| Experimental fused | FP16 | 8 | 3.289 | 3.904 |

BF16 batch 8 with experimental attention was the fastest measured option.
The scoped integration processed all 448 frames in 94.194 seconds after
warm-up, plus 6.515 seconds to load the model. A separate fresh runtime
reproduced the 16-frame result in 3.286 seconds. This is a SAM-only timing,
not an end-to-end reconstruction claim.

The full feature output was finite, shape 448 x 1024. On the sampled frames,
relative L2 difference versus the math/BF16/batch-8 baseline was 0.001092;
minimum frame cosine similarity was 0.99999899. This numerical comparison
does not establish equivalent final motion quality. Math/BF16/batch-4 was
much closer to the baseline (relative L2 7.29e-7) and is the conservative
batch cap when early fast-attention configuration is absent.

The opt-in is gated to the tested Windows gfx1102 runtime. Experimental ROCm
kernel permission must be set before the backend first consults it. Fast
backends remain disabled outside measured feature scopes; a GPU profiler verified
math attention before and after the scope and flash attention inside it.
FP16 did not improve throughput, so the existing BF16 backbone is preserved.

## Other-stage attention and batch tests

Paired tests used the same 16 sampled frames for Sapiens/HaMeR, and all 448
frames with identical cached inputs for ExMR motion. Times below are means of
two synchronized runs after warm-up; model loading is excluded.

| Stage | Math attention | Experimental attention | Decision |
| --- | ---: | ---: | --- |
| Sapiens FP16, batch 4 | 3.501 s | 2.314 s | Enable scoped fast attention |
| Sapiens FP16, batch 8 | 3.642 s | 2.348 s | Keep batch 4 |
| HaMeR FP16, batch 8 | 0.865 s | 0.855 s | Keep existing path |
| HaMeR FP16, batch 16 | 0.856 s | 0.857 s | Keep batch 8 and lower VRAM |
| ExMR motion, 448 frames | 0.399 s | 0.384 s | Keep existing path |

Sapiens fast batch 4 used 3.022 GiB peak allocation versus 3.211 GiB with
math attention. Compared with baseline keypoints at the original 1920x1080
image coordinates, mean displacement was 0.01977 pixels, 95th percentile
0.04692 pixels and maximum 0.4493 pixels. Maximum confidence change was
0.001465. No precision or crop-resolution change was made.

All tested HaMeR outputs were exactly equal; enabling attention backends did
not materially accelerate its existing implementation. ExMR motion saved only
about 15 ms in this short warmed test and introduced a small numerical change
(relative L2 2.36e-5), so no motion-attention change was adopted. These stages
were tested, not assumed to benefit from the SAM optimization.

## Complete workflow

The final fresh-project run took **324.096 seconds (5m24s)** for 448 frames
at 30 fps (14.933 seconds of video), including preparation, tracking,
reconstruction, CPU contact correction and preview preparation. No prior
project-stage outputs were reused. The runtime and driver had already been
exercised by the preceding tests; this is not a first-ever kernel-cache timing.

| Stage | Seconds |
| --- | ---: |
| Tracking | 32.437 |
| Sapiens, including load/save | 84.062 |
| SAM + HaMeR, including load/save | 148.687 |
| ExMR motion, including load/save | 12.750 |
| Contact correction | 3.907 |
| Preview/export preparation | 17.485 |
| Preparation, process startup and other overhead | 24.768 |

Inference-loop timings were approximately 70s for Sapiens, 103s for SAM and
25s for HaMeR. Standalone FBX writing and Blender verification were performed
after the timed reconstruction, not included in 324.096s.

Two earlier joined-worker runs reproduced severe SAM slowdown after Sapiens,
whereas a fresh worker restored about 4.8 fps. The AMD queue therefore keeps
these stages in separate processes, retaining per-phase multi-actor batching.
The uninterrupted final test verified that this avoids the observed slowdown.
The underlying ROCm/driver cause is not established; the CUDA queue is unchanged.

All 448 optimized Sapiens frames were finite. Compared with the completed
math-Sapiens/fast-SAM control, mean keypoint displacement was 0.0210 pixels,
95th percentile 0.0503 pixels and maximum 2.720 pixels. Tracking boxes were
identical. Final world translation differed by at most 0.000449m per component;
body axis-angle component RMS difference was 0.001375 radians. These checks
bound numerical changes on this clip, not ground-truth motion accuracy.

Playback retained synchronized video/mesh frames with no rendering errors.
Corrected FBX reimport in Blender 4.5 verified 65 bones and all 448 animated
frames finite, with changing poses. Only this GPU and short static-camera
workflow have been hardware-tested.

Local benchmark receipts and logs are kept in work/sam-benchmark/ and work/;
they include user-derived outputs and are intentionally excluded from Git.

## GVHMR body comparison — 2026-12-03

Same RX 7600, 448-frame / 14.93-second source, Low Memory mode, static camera,
correction enabled, fresh project with no cached stages:

| Workflow | Wall time including preview | Difference |
| --- | ---: | ---: |
| ExMR, optimized feature attention | 324.096s (5m24s) | reference |
| GVHMR body, original FP32 | 284.274s (4m44s) | 39.822s / 12.3% less time |

GVHMR used ViTPose flip testing and HMR2, batch 4, full temporal context.
It avoids SAM/Sapiens/HaMeR but does not estimate articulated fingers.
Standalone FBX writing and validation were outside both timings. Small CPU
regression checks ran during the GVHMR measurement; timings are single desktop
runs, not repeated controlled laboratory averages.

The updated separate test runtime installed five additional pinned packages
and eight auxiliary files, then passed actual GPU and both-model import checks.
GVHMR corrected FBX reimport passed 65 bones and all 448 finite animated frames.
Main-install GUI playback had zero video/mesh frame difference and no render
errors. Sampled body poses broadly followed the video with differing arm/foot
angles; there is no ground-truth capture and no objective accuracy ranking.
The user stopped the final manual desktop check; switching was verified through
real-window unit tests, not a completed manual interaction test.

Local receipts: work/gvhmr-final.json, work/gvhmr-fbx-verification.json,
work/gvhmr-playback.json. Private comparison project: projects/AMD-model-comparison.

## GVHMR mixed precision and InstantHMR — 2026-12-03

Paired warmed 16-frame feature trials, batch 4, same RX 7600:

| Precision | ViTPose | HMR2 | Keypoint difference from FP32, mean |
| --- | ---: | ---: | ---: |
| FP32 | 3.94–3.96s | 2.03–2.09s | reference |
| FP16 | 0.521s | 0.358s | 0.0078 pixels |
| BF16 | 0.556s | 0.374s | 0.0733 pixels |

All finite; FP16 chosen. Only feature forwards use autocast; weights, CPU heatmap
decode and temporal inference stay FP32. Peak Torch allocated memory was about
2.6 GiB for these feature trials, nearly unchanged across precision modes.
This is not whole-process/driver peak VRAM. Policy is scoped to the tested
Windows gfx1102/Torch build; other runtime defaults remain unchanged.

Fresh full 448-frame FP16 GVHMR run: **134.449s (2m14)** including correction
and preview, 52.7% less time than the earlier FP32 284.274s. Entire-clip
keypoints differ by 0.00948 pixels mean; corrected joints by 1.864 mm mean,
5.899 mm maximum. Separate FBX validation passed 65 bones and 448 animated
frames. Timing remains a single desktop run; lightweight CPU setup/download
work happened concurrently. BF16 was tested on features, not a full reconstruction.

InstantHMR medium-fit1 DirectML: **42.543s**, with a second fresh tracking/run
through the retained developer tool completing in **41.201s**. Prediction calls
totaled 7.409/7.455s; tracking took 31.848/30.466s. These timings include decode,
model load and native MHR output saving, but **exclude correction, preview and
FBX**. This historical standalone measurement predates GUI integration. Its native output is
camera-relative and exhibits substantially greater motion roughness on this
clip. See [trial details](INSTANTHMR_AMD_TRIAL.md) for quality limits, pins and
integration details. No ground-truth accuracy claim is made.

## Final InstantHMR GUI workflow — 2026-12-03

Medium-fit2, fixed identity, symmetric 9-frame pose/root smoothing and Strong
contact correction: **85.917s (1m26s)** through the real GUI job path on the
same 448-frame clip. Includes fresh tracking, DirectML inference, native MHR
bones/mesh, correction and preview loading; excludes setup/downloads and FBX.
This is a single desktop measurement, not a latency guarantee.

Four-way GUI switching and export availability passed for ExMR, GVHMR FP16,
GVHMR FP32 and InstantHMR. Apply Correction passed as a separate GUI action.
Native FBX reimport verified 127 bones and 448 frames with under 3 micrometres
joint-position difference from the saved result.

Filtering reduced the measured mean joint roughness from 10.11 to 3.15 mm
(about 69%) on paired fit2 outputs. Strong contacts reduced detected-contact
sole-speed p95 from Normal's 0.226 to 0.172 m/s. Residual pose bias and sliding
remain; these are diagnostic proxies, not ground-truth accuracy scores.
For this clip, prefer GVHMR FP16 when motion quality matters.

Contact follow-up: image-space stance detection plus horizontal root stabilization
addresses false releases caused by monocular 3D drift. Fresh GUI run:
**78.402s (1m18s)** including correction and preview. Fixed standing-window ankle
speed p95 fell from 1.82/1.53 to 0.084/0.067 m/s (left/right), including all frames
in the window, not only detected contacts. Later image-observed steps release;
out-of-frame feet fall back to the original geometric checks. Native FBX again
passed 127 bones/448 frames, maximum joint-position error 2.883 micrometres.
The timing difference from 85.917s is desktop run variation, not a claimed
speed optimization of the contact change. See the InstantHMR guide for limits.


## Optional HandFlow on GVHMR (2026-12-04)

RX 7600 / 8 GB, Ryzen 5 5500, 16 GB RAM. Same 448-frame, 14.93-second
clip. These measurements **reuse the existing GVHMR body result**; they do not
include fresh body inference, setup/downloads or the separate FBX export.

| HandFlow path | Finger inference | Add-on + correction + preview |
| --- | ---: | ---: |
| FP32 baseline with empty parameter loading | 156.203 s | 200.299 s |
| FP16 image backbone + bounded checkpoint loading | 70.016 s | 117.246 s |

Finger inference fell by 55%; the complete additional GUI work fell by 41%.
Final phase times: detection 22.438s, image-model loading 10.968s, image encoding
33.203s, temporal loading 1.938s, temporal inference 1.469s. These are individual
desktop runs, not guarantees. The optimized full run started with 3.18 GiB RAM
free and passed with Resource Safety ON. Earlier unbounded loading stopped at
low RAM; the new loader releases mapped checkpoint pages in groups of 16 tensors.

Short 32-frame comparisons including model loading: FP32 25.842s; FP16 batch 8
18.003s; FP16 batch 4 27.685s; FP16 batch 1 27.425s. Experimental SDPA fast
backends allowed: FP16 17.731s, BF16 17.962s. This did not establish a meaningful
fast-attention benefit, so HandFlow keeps math attention. Short trials preceded
the final bounded loader; compare the paired full runs above for delivered speed.

Production uses FP16 only in HaMeR's image backbone on the tested RX 7600 profile.
The hand head, feature compressor, geometry and temporal denoiser remain FP32.
Other hardware retains FP32. HandFlow is optional and defaults off on new AMD
work, independently of whether GVHMR body features use FP16 or FP32.

Full-clip FP16 versus FP32 finger rotations: mean 0.0116 degrees, p95 0.0300,
maximum 0.3427. Detection masks identical (left 92.4%, right 99.3% coverage).
Body, wrists, identity and root tensors are bit-identical before correction.
This measures numerical agreement, not motion-capture accuracy or sign-language
quality. Small, blurred or hidden hands can still be estimated incorrectly.

GUI reconstruction/correction passed. FBX reimport in Blender verified 65 bones,
448 frames and all 30 finger bones animated relative to their parents. Playback
had zero video/bone/mesh frame offsets and no render errors. Updated AMD setup
verification passed GPU operations and all model imports. User workspaces and
registered model files were preserved; no fresh clean-folder install was repeated
specifically for this HandFlow update.

## Finger detail cost trial (2026-12-04)
A 52-frame pilot from the Hunchback and WHAT/WHY clips compared 640/960 hand
detection and HaMeR crop scales1.5/2.0/2.5. Both detector sizes found the same
88 hand observations; warm median detection was26.0/34.6ms per frame. A three-
crop rotation ensemble needed27.7s of image inference versus9.95s for one crop.
Visible differences were small and mixed, including on the earlier straight-hand
pose. This does not justify a general quality selector yet.

Cached HandFlow temporal inference on one hand/480frames measured0.82s for3
steps,2.30s for8,4.41s for16; overlap8 with8steps was3.18s. Loading/initial warmup
excluded. Increased steps made small pose changes without resolving the reported
palm-direction error. These are stage-only timings, not full-run benchmarks or
accuracy scores. The actual fix uses already-computed HaMeR wrist orientation;
it needs no extra image evaluations and preserves existing finger predictions.


## FootMR image inference (2026-12-04)
RX 7600, pinned Windows ROCm runtime. A 32-frame sample retained WholeBody's
flip test and identical crops. Warm detection times: FP32 batch1 8.10s, batch2
8.02s; FP16 batch1 1.69s, batch2 1.35s, batch4 1.12s; BF16 batch2 1.39s.
FP16 batch4 foot observations differed by at most0.020px on this sample.
BF16 differed more and did not improve speed. Experimental SDPA batch4 1.07s
was only marginally faster; it is not enabled for FootMR.

Full435-frame fresh production-worker test:26.5s detection/refinement,32.7s
including worker setup, versus prior133.8s/138.4s respectively. Peak allocated
VRAM2.54GiB, reserved2.62GiB, sampled worker RAM3.02GiB (not whole-PC usage).
Local ankle rotation differences versus original FP32: median0.002deg,
p99 0.006deg, maximum0.014deg; root, shape and all other body rotations exact.
Projected sole-angle median stays8.02deg and frame320 raised foot4.26deg against
the original detector observations; these are not independent ground truth.
This changes image inference only. No frame skipping, reduced flip testing,
temporal precision reduction, or finger changes. Cached body/hand/export timings
are excluded. No new standalone FBX import was tested for this optimization.

## MAMMA AMD prototype optimization (2026-12-04)

RX7600 8GiB, pinned torch2.15.0+rocm10.2.0; private runtime overlay.
Fixture: synchronized calibrated static CMU Panoptic171204_pose1_sample cameras
21/12,101 frames each (~3.37s), one actor. No automatic calibration or GUI test.

| Stage | Original | Final fresh run | Selected setting |
| --- | ---: | ---: | --- |
| Segmentation | 204.16s | 105.55s | BF16, fast attention, encoder batch1, bounded exact FP32 frames |
| Landmarks | 51.45s | 30.92s | FP16, batch1 |
| 3D fitting | 257.13s | 244.59s | FP32, full101-frame batch, exact one-hot vertex indexing |
| Stage sum | 512.74s | 381.06s | 25.7% less time |

Final fresh orchestration wall time393.16s includes process startup outside
stage timers. Original8m33 claim was the stage sum; no original comparable wall
measurement was recorded. No skipped frames or reduced solver iteration limits.
Peak allocated VRAM: SAM1.89GiB vs original2.86GiB; landmarks0.59GiB; fit0.44GiB.
Final peak process working set: SAM3.62GiB, landmarks2.23GiB, fit1.44GiB.
Lazy frame store retains2 normalized FP32 frames; direct sampled tensor checks
were bit-exact against eager normalization, including nonsequential reads.

Tested landmark FP32b2/b4, FP16b1/b2/b4, BF16b1/b4. FP16 observation delta
median~0.023px,p95~0.074px,max~0.31px versus FP32. BF16 max1.9-2.17px without
meaningful speed gain: rejected. Stage startup varies; warm second-camera FP16
b1 inference4.32s vs b2 5.77s/b4 4.59s, so batch1 retained. SAM BF16 fast b1
101.23s vs b2 115.91s; FP16 fast b1 112.41s: BF16b1 retained. All202 masks
compared: BF16b1 medianIoU0.99946,min0.98364; worst silhouettes inspected.

Body forward/backward warm probe FP32 batch10159.5ms, batch32109.9ms,
batch16168.6ms; FP16 batch101193.6ms/max3.08mm vertex difference; BF16 batch32
290.5ms/max24.77mm: reduced precision/chunking rejected. Exact one-hot indexing
alone full fit234.06s with bit-identical vertices,joints,translation and rotations.
Traced FP32/index full fit222.92s but max1.89deg rotation difference: modest
additional saving did not justify adoption. Full solver settings/early stop kept.

Combined final versus baseline: joint delta median0.368mm,p95 1.664mm,max8.630mm;
vertex median0.394mm,p95 1.389mm,max8.630mm; root translation max0.738mm; local
rotation median0.268deg,p95 0.961deg,max2.136deg. Joint second-difference p95
19.6686mm vs19.6680mm baseline; max33.961mm vs33.792mm. Projection medians
2.307px/2.326px vs2.307px/2.324px. All101 frames finite and numerically compared;
worst-difference frames61/62/63 visually checked in both views. These measure
baseline consistency, not independent ground-truth accuracy or universal quality.

Local evidence: work/mamma-amd/optimized-profile.json (settings/source hashes),
speed/{landmark-sweep,sam-sweep,fit-precision-probe,lazy-frame-check}.json,
speed/combined/{combined-report,baseline-comparison,reconstruction-check}.json,
worst-frame-comparison.jpg and reconstruction-comparison.mp4. Source hooks and
benchmark launchers remain private prototypes in work; production GUI/runtime
registration, packaging, automatic calibration and multi-person tests remain open.

## MAMMA fitting follow-up (2026-12-04)

Full101-frame2-view fitting on the SAME cached observations as the previous
optimized combined run:244.593s ->98.156s ->84.500s (65.5% less fitting time,
2.89x speed). First improvement evaluates only669 vertices needed for512 surface
observations and the complete127-joint set; also evaluates the kinematic tree
in depth groups, avoiding54 GPU-parent scalar reads per forward. FP32 remains.
Final mesh generation still uses the normal full10475-vertex SMPL-X model.
Second improvement caches immutable camera observations/weights per fitting
stage;84.5s output is bit-identical to98.156s output, including rotations/root.

The observed-vertex path is guarded to one actor, one-hot downsample selection,
vertex fitting and a fixed allowed loss set. Multi-person/unsupported losses
retain full geometry. Single-person intersection is mathematically zero; the
existing zero term and LBFGS closure return semantics are preserved. No optimizer
bug fix, changed early-stop policy, frame dropping or reduced iteration budget.
Diagnostic uncertainty rescaling only affected a fresh advanced-indexed copy;
its unused work is omitted only in this guarded path, enabling immutable caches.

Warm full body forward/backward~60ms vs grouped observed-vertex~10-11ms before
profiler overhead. CPU profile shows54 local-scalar parent reads and180 bmm calls
in full evaluation versus47 bmm calls with the grouped path. Micro-tests check
real poses and perturbed poses; separate1/7/31-frame randomized pose/shape tests
passed, max vertex component difference2.4e-7m, input gradients finite and close.
These are algebraic/gradient checks, not new independent motion ground truth.

Final84.5s result vs prior244.6s combined fit: joint median0.158mm,p95 0.860mm,
max3.293mm; vertices median0.186mm,p95 0.773mm,max3.303mm; root max0.619mm;
local rotation median0.280deg,p95 0.815deg,max2.166deg. Joint second-difference
p95 19.6768mm vs19.6686mm, max34.0616mm vs33.9615mm. Projection medians
2.315/2.334px vs2.307/2.326px. Full101-frame finite mesh/joint outputs verified;
worst-difference frames48/49/50 visually compared in BOTH views, no obvious body
regression. Baseline consistency only, not a universal no-quality-loss claim.

Evidence: work/mamma-amd/speed/fit-observed-{grouped,cached}/fit-report.json,
fit-observed-cached/{baseline-comparison,cache-equivalence,reconstruction-check}.json,
worst-frame-comparison.jpg, reconstruction-comparison.mp4, geometry-regressions.json
and profile-*.txt under speed. work/mamma-amd/optimized-profile.json updated with
settings/source hashes; combined launcher selects the new fitting flags. The
full pipeline has NOT been rerun with these final fitting changes: prior SAM+
landmark timings plus new fitting estimate221s of stage work (~3m41s), excluding
process startup. Prototype still unregistered; no GUI/export or multi-person
reconstruction claim. Existing GVHMR/ExMR runtime paths remain untouched.


### MAMMA AMD GUI reconstruction — 2026-12-04
Fresh Reconstruct 3D button run, two calibrated static cameras,101frames/3.37s,
one person, correction off: **267.89s total** including workers/startup/UI.
Measured stage process times: preparation6.73s, SAM masks108.91s, FP16 landmarks
25.12s, calibration import0.98s, FP32 fit89.80s (solver84.40s), publication12.53s.
Peak stage working set3.46GiB, PyTorch allocatedVRAM1.89GiB; not whole-system
RAM/VRAM usage. All101-frame full meshes/joints finite. Result:
projects/AMD-MAMMA-GUI-Fresh, generationb11bc2a5b143f5f6cd2c6a3f.
Automatic calibration timing and quality are separate from this manual-camera run.

Automatic cameras tested separately: six background images, BF16 VGGT with AMD
fast attention plus GeoCalib38.55s; relative rotation error1.93degrees, but gravity
consensus rejected this dome-room footage. This is not a successful automatic
reconstruction timing. Ordinary math attention spilled5.34GiB shared memory and
was stopped. Manual-camera total above excludes this stage.


### MAMMA automatic calibration GUI verification (2026-12-04)
RX7600/16GiB RAM: fresh101frame/two-camera automatic reconstruction started with
GUI Reconstruct3D completed4m51s. Camera stage21.687s, working-set peak5.85GiB,
GPU allocated peak2.87GiB. Sampled minimum system RAM1.95GiB during final stages.
MAMMA GUI now uses Automatic routing: forced Low Memory CPU offload caused RAM
safety stops despite sufficient VRAM. Same weights, precision and geometry
checks; Resource Safety retained. Outdoor4camera/426frame calibration recheck
39.169s, identical estimates to prior66.297s run (warm cache/loading differs;
not an isolated speedup benchmark). Outdoor full fit stopped per user request.
Evidence work/mamma-amd/gui-automatic-final.json and auto-outdoor-final-camera.json.
