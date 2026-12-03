# RGBMocap-AMD

Experimental native Windows AMD adaptation of [toyxyz/RGBMocap](https://github.com/toyxyz/toyxyz_RGBMocap), focused on **ExMR**.

## Status

The installed workflow was tested on a Radeon RX 7600 (8 GB), Ryzen 5 5500,
16 GB RAM, Windows 10 and Python 3.12. CLI and desktop video reconstruction,
preview/playback, CPU contact correction, and FBX export/reimport passed on a
30-frame static-camera sample. This is a working experimental source fork,
**not a finished universal AMD release or a tested one-click installer**.

- AMD ROCm PyTorch runs ExMR through an isolated `.venv-amd` environment.
- Low Memory loading reduces CPU allocation peaks in Sapiens, SAM and HaMeR.
- Desktop launch: `RGBMoCapAMD-GUI.cmd`; CLI: `RGBMoCapAMD.cmd`.
- Contact correction uses a locally compiled Python-compatible CPU module.
- Other model choices are disabled in the AMD profile. Long clips, moving
  cameras, other AMD GPUs and fresh-machine installation remain unverified.
- Original CUDA profiles are preserved. **The upstream install.cmd/update.cmd
  do not install or maintain the AMD environment.**

See [AMD setup and validation](docs/AMD.md). Model weights and registered body
files are not included. Obtain them under their respective licenses.

[Original project documentation](README_UPSTREAM.md) describes the upstream
CUDA distribution; its platform support claims do not certify this AMD fork.
Existing upstream and third-party licenses and attribution remain applicable.
