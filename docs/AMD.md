# Experimental Windows AMD ExMR

## Verified scope — 2026-12-03

Radeon RX 7600 / 8 GB VRAM, Ryzen 5 5500 / 16 GB RAM, Windows 10 Home 19045.
Python 3.12.13, torch 2.15.0+rocm10.2.0, torchvision 0.29.2+rocm10.2.0,
HIP 7.17.26434. No OS or GPU driver change was needed on this machine.
Windows 10 is experimental; these local results are not broader OS certification.

CLI and GUI ExMR reconstruction passed on a 30-frame static-camera sample.
GUI playback and diagnostics passed. Original and corrected FBX files were
reimported in Blender 4.5: 65 bones, 30 finite, changing animated frames.
30 targeted AMD loading/GUI/contact tests passed after enabling correction.
This verifies functionality, not mocap accuracy or long-video reliability.

## Using an installed copy

Double-click the RGB MoCap AMD desktop shortcut, or RGBMoCapAMD-GUI.cmd.
Use File > Open Video, Reconstruct 3D, then File > Export. ExMR and Low Memory
are selected by the AMD profile. Resource Safety remains enabled; close unused
memory-heavy applications before inference. Startup failures appear in a dialog
and cache/amd-gui.log. Moving-camera support has not been tested.

Correction is enabled when `.runtime/native` contains a module matching the
running Python ABI. Without it, correction controls are disabled. The upstream
cp310 binary cannot be loaded by this Python 3.12 runtime. Correction runs on
CPU and does not require NVIDIA CUDA.

## Developer setup (not yet clean-install tested)

This repository publishes source changes and the observed dependency snapshot,
not model weights, a runtime bundle, or a finished AMD installer. Do not run
upstream install.cmd/update.cmd expecting AMD setup: they maintain CUDA profiles.

1. Install 64-bit Python 3.12 and create `.venv-amd` in this checkout.
2. Install compatible Windows AMD ROCm PyTorch/torchvision and GPU kernel
   packages from AMD's index, https://stable.repo.amd.com/rocm/whl-next/ .
   The tested RX 7600 uses gfx1102 (and the recorded gfx110x package).
   `requirements/amd-windows-observed.txt` is the complete observed environment,
   including AMD package versions and source wheel URLs. It is an evidence
   snapshot, not a resolver-tested installation requirements file.
3. Install compatible ExMR dependencies using the upstream runtime lock and
   `requirements/amd-windows-dependencies.txt` (hash-pinned source wheels).
   Keep AMD torch packages isolated from upstream CUDA installation routines.
   The tested combination uses OmegaConf 2.3.1. Upstream pyrender declares
   PyOpenGL 3.1.0 while the tested runtime has 3.1.10; this known metadata
   conflict remains despite successful import and GUI rendering tests.
4. Obtain required ExMR, Sapiens, SAM 3D Body, HaMeR and detection weights,
   plus registered SMPL-X and MANO files. Follow [ExMR model documentation](models/EXMR.md)
   and the model import/check commands in [CLI documentation](CLI.md).
   Existing importers validate pinned hashes where provided. Weights and user
   license acceptance are deliberately not distributed by this fork.
5. For correction, install Visual Studio C++ build tools and CMake. In an x64
   Visual Studio developer terminal, run:

   ```bat
   .venv-amd\Scripts\python.exe tools\build_amd_correction.py
   ```

   This builds the included Kimodo CPU source for the active Python ABI and
   places it in `.runtime/native`. CMake downloads its pinned build dependencies.
6. Run `RGBMoCapAMD.cmd check --model exmr --json`, then launch the AMD GUI.
   `check` includes optional person-discovery assets; reconstruct `--dry-run`
   reports requirements for a specific workflow. A successful GPU check alone
   does not verify end-to-end reconstruction on another machine.

## Implementation

`RGB_MOCAP_BACKEND=rocm` selects the opt-in profile. The GUI verifies Torch in
an isolated child so the editor does not retain inference memory. Unsupported
worker stages fail explicitly. The standard CUDA code paths are preserved.
Sapiens uses meta initialization and strict per-tensor GPU checkpoint loading;
SAM and HaMeR initialize on GPU to reduce host RAM peaks. Runtime and modified
loader hashes enter ExMR cache identities.

See [current project state](team/state.md) for milestones and remaining work.
