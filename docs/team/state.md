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
- Latest targeted test run: 30 passed, no skips (AMD loading/GUI, body contacts,
  contact timeline, retargeting empty contacts).
- Installation relocated to a dedicated D: ToolsAndAI/ RGBMocap-AMD folder,
  with app-local Python and environment. Desktop shortcut updated.

Earlier tests: 29 tests plus 39 subtests covering GUI routing, low-memory
loading and CLI workflows. Required model files imported/verified locally.
Raw machine receipts remain local under evidence/ and are excluded from Git.

## Remaining limits

Only the installed ExMR/static-camera workflow is verified. Other models,
long clips, moving cameras, motion-quality assessment, additional GPUs and a
fresh-machine installer are unverified. No universal AMD or production-release
claim is justified. Runtime packages, models and native build output stay local.
The original adjacent RGBMocap installation is separate and unchanged.
