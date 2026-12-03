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
