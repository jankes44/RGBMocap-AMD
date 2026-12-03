# RGBMocap-AMD

Experimental native Windows AMD adaptation of [toyxyz/RGBMocap](https://github.com/toyxyz/toyxyz_RGBMocap), focused on **ExMR**.

## Install on Windows

1. Download this repository with **Code > Download ZIP** and extract it to a
   writable folder, or clone it with Git. Do not run inside the ZIP.
2. Double-click **Setup_AMD.cmd**. It downloads private Python, pinned AMD
   PyTorch and dependencies, FFmpeg and CPU contact correction, then verifies
   actual GPU operations. No system Python, C++ compiler, CUDA Toolkit or
   administrator account is required. Allow at least 25 GiB free for setup,
   plus the model downloads. Existing AMD drivers must support the runtime.
3. Open **RGB MoCap AMD** on the desktop, or **RGBMoCapAMD-GUI.cmd**.
4. Open **Model Manager**, select **ExMR**, and prepare its weights. Public
   downloads are available through **Download All**. SMPL-X and MANO require
   registration; SAM 3D Body requires approved access or compatible local
   files. Import those through the corresponding rows. Runtime setup does
   not download or grant access to restricted model data.
5. Use **File > Open Video**, **Reconstruct 3D**, then **File > Export**.

[Detailed AMD setup, models, troubleshooting and validation](docs/AMD.md).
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

The installer has pinned candidate profiles for RX 7600/7600 XT, RX 7700 XT /
7800 XT, RX 7900 XT/XTX/GRE, RX 9060 XT and RX 9070/XT/GRE. **Only RX 7600
has hardware testing.** Other profiles are experimental; mobile GPUs, older
cards, APUs and ambiguous mixed-GPU configurations are rejected.

ExMR and Low Memory are selected in the AMD GUI. Other model choices are
disabled. Clips beyond 15 seconds, moving cameras and motion accuracy remain unverified.
This is not a universal AMD compatibility claim or a fresh-Windows certification.

[Original project documentation](README_UPSTREAM.md) describes the upstream
CUDA distribution. Existing upstream and third-party licenses and attribution
remain applicable. Models, user projects and local runtimes are not distributed
in this repository.
