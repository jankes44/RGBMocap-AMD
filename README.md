# RGBMocap-AMD

Experimental native Windows AMD adaptation of [toyxyz/RGBMocap](https://github.com/toyxyz/toyxyz_RGBMocap), supporting **ExMR**, **GVHMR FP16 / FP32 with optional HandFlow fingers** and **InstantHMR**.

## Install on Windows

1. Download this repository with **Code > Download ZIP** and extract it to a
   writable folder, or clone it with Git. Do not run inside the ZIP.
2. Double-click **Setup_AMD.cmd**. It downloads private Python, pinned AMD
   PyTorch and dependencies, FFmpeg and CPU contact correction, then verifies
   actual GPU operations. No system Python, C++ compiler, CUDA Toolkit or
   administrator account is required. Allow at least 25 GiB free for setup,
   plus the model downloads. Existing AMD drivers must support the runtime.
3. Open **RGB MoCap AMD** on the desktop, or **RGBMoCapAMD-GUI.cmd**.
4. Choose **ExMR**, **GVHMR FP16** or **GVHMR FP32**, then open **Model Manager**.
   Use **Download All** for public weights. Both need registered **SMPL-X Neutral**.
   ExMR additionally needs **MANO** and approved **SAM 3D Body** files; import
   those through the corresponding rows. GVHMR body mode does not need them,
   but does not track fingers. Optional **HandFlow** adds finger tracking to either
   GVHMR choice; enable its checkbox, download its public models and import
   registered MANO. Setup does not grant access to restricted data.
5. Use **File > Open Video**, **Reconstruct 3D**, then **File > Export**.

[Detailed AMD setup, models, troubleshooting and validation](docs/AMD.md).
For optional **InstantHMR**, close the editor and run **Setup_InstantHMR_AMD.cmd**
after the base setup (Git required), then import the registered MHR asset in
Model Manager. See [InstantHMR setup and quality limits](docs/INSTANTHMR_AMD_TRIAL.md).
**Use Setup_AMD.cmd, not install.cmd or update.cmd:** the original commands
maintain the upstream CUDA distribution.

## Compatibility and status

The installed workflow was tested on a Radeon RX 7600 (8 GB), Ryzen 5 5500,
16 GB RAM, Windows 10 and Python 3.12. CLI and desktop video reconstruction,
preview/playback, CPU contact correction, and FBX export/reimport passed on a
30-frame static-camera sample and a 448-frame clip. A separate clean-folder
installation passed runtime setup, cached retry, GUI playback, reconstruction,
correction and FBX reimport. The 14.93-second clip took **5m24s** from a fresh
project, including correction and preview preparation. See the
[measured AMD performance results](docs/AMD_PERFORMANCE.md).

GVHMR FP16 completed the same clip in **2m14s**, versus **4m44s** for FP32,
including correction and preview. FP16 applies to feature extraction; temporal
motion stays FP32. Both choices remain available. Final InstantHMR GUI
reconstruction took **1m18s–1m26s** with correction and preview. Smoothing reduced
jitter, but crouched pose bias and foot sliding remain on this clip; GVHMR FP16
is the better quality recommendation. Native InstantHMR FBX was reimported and
checked across all 127 bones and 448 frames. These are single-machine timings.
InstantHMR contact correction now uses its own 2D foot observations to remove
false unlocks from 3D root drift, with height/flight guards and fallback when
feet leave the image. Existing Instant results can use **Apply Correction**.

The installer has pinned candidate profiles for RX 7600/7600 XT, RX 7700 XT /
7800 XT, RX 7900 XT/XTX/GRE, RX 9060 XT and RX 9070/XT/GRE. **Only RX 7600
has hardware testing.** Other profiles are experimental; mobile GPUs, older
cards, APUs and ambiguous mixed-GPU configurations are rejected.

The AMD dropdown shows ExMR, GVHMR FP16, GVHMR FP32 and InstantHMR; other workflows are hidden.
Low Memory is selected. GVHMR optional refinements are not adapted. Clips beyond 15 seconds, moving cameras and motion accuracy remain unverified.
This is not a universal AMD compatibility claim or a fresh-Windows certification.

[Original project documentation](README_UPSTREAM.md) describes the upstream
CUDA distribution. Existing upstream and third-party licenses and attribution
remain applicable. Models, user projects and local runtimes are not distributed
in this repository.
