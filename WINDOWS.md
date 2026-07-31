# Running TRELLIS.2-4B on Windows

This checkout uses native Windows Python with CUDA 12.8 wheels for the custom
TRELLIS.2 extensions. The tested machine has an RTX 4070 with 12 GB VRAM, so
the sample runner fixes the pipeline at 512 resolution and uses the official
pipeline's staged low-VRAM loading. It also sets `TRELLIS_MODEL_PROFILE=512`,
which skips the two unused 1024-resolution flow checkpoints during startup.
The Windows launchers disable FlexGEMM's eager persistent autotune-cache walk;
that community wheel can otherwise wait indefinitely on its unbounded file
lock while importing. Kernel autotuning still occurs in memory when needed.

## Setup

Run from PowerShell:

```powershell
.\scripts\setup_windows.ps1
```

Microsoft does not publish native Windows wheels for CuMesh, FlexGEMM,
O-Voxel, nvdiffrast, or nvdiffrec. The setup script installs the Python 3.12 /
PyTorch 2.7 / CUDA 12.8 builds published by the ComfyUI-Trellis2 project.

## Prepare an input

The low-VRAM runner disables TRELLIS's gated BRIA RMBG-2.0 dependency. Give it
an RGBA PNG with a real transparent background. The included white- and
green-background samples can be matted with:

```powershell
.\.venv\Scripts\python.exe .\scripts\prepare_rgba.py `
  .\samples\input\retro_robot.png `
  .\samples\input\retro_robot_rgba.png
```

## Generate a GLB

```powershell
.\.venv\Scripts\python.exe .\scripts\run_sample.py `
  --input .\samples\input\retro_robot_rgba.png `
  --output .\outputs\retro_robot.glb
```

The default DINOv3 model in Microsoft's pipeline is gated. The saved local
Hugging Face token on this machine is expired, so the sample runner explicitly
uses the public `camenduru/dinov3-vitl16-pretrain-lvd1689m` mirror. Set
`TRELLIS_DINOV3_MODEL=facebook/dinov3-vitl16-pretrain-lvd1689m` after accepting
Meta's terms and running `hf auth login` if you prefer the official gated repo.

If PBR baking runs out of VRAM, rerun with `--geometry-only`. The geometry still
comes from TRELLIS.2; only texture baking is skipped.

## Open the visualizer

```powershell
.\scripts\start_viewer.ps1
```

Then open:

```text
http://127.0.0.1:8000/viewer/?model=../outputs/retro_robot.glb
```

## Run the image-to-3D web app

Start the native Windows CUDA app from PowerShell:

```powershell
.\scripts\start_webapp.ps1
```

Open `http://127.0.0.1:7860`, drop a PNG, JPEG, or WebP image into the left
panel, and press **Process image**. The page reports preparation, model loading,
generation, texture baking, and STL conversion as separate stages. Processing
is intentionally limited to one queued CUDA job at a time on the 12 GB GPU.

The result panel provides two downloads:

- **GLB** keeps the baked PBR material and is the format displayed by the
  interactive browser viewer.
- **STL** contains the same finalized triangle geometry for printing or CAD,
  but the STL format cannot retain colors or textures.

The first request in a session loads the cached model and takes longer. Later
requests reuse the in-memory pipeline. Uploaded images and results are written
under `outputs\webapp\` and excluded from Git.
Once all three required checkpoint caches are present, the launcher selects
Hugging Face offline mode automatically. This avoids unnecessary network retry
delays while preserving first-run downloads on a new installation.

To convert an existing GLB without rerunning TRELLIS:

```powershell
.\.venv\Scripts\python.exe .\scripts\convert_glb_to_stl.py `
  .\outputs\retro_robot.glb `
  .\outputs\retro_robot.stl
```
