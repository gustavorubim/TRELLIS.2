$ErrorActionPreference = 'Stop'

$RepoRoot = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $RepoRoot '.venv\Scripts\python.exe'
$UvCache = Join-Path $RepoRoot '.cache\uv'
$env:UV_CACHE_DIR = $UvCache

Push-Location $RepoRoot
try {
    if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
        throw 'uv is required. Install it from https://docs.astral.sh/uv/ and rerun this script.'
    }

    if (-not (Test-Path $Python)) {
        uv venv .venv --python 3.12
    }

    uv pip install --python $Python torch==2.7.0 torchvision==0.22.0 `
        --index-url https://download.pytorch.org/whl/cu128

    uv pip install --python $Python `
        'https://raw.githubusercontent.com/visualbruno/ComfyUI-Trellis2/main/wheels/Windows/Torch270/cumesh-1.0-cp312-cp312-win_amd64.whl' `
        'https://raw.githubusercontent.com/visualbruno/ComfyUI-Trellis2/main/wheels/Windows/Torch270/nvdiffrast-0.4.0-cp312-cp312-win_amd64.whl' `
        'https://raw.githubusercontent.com/visualbruno/ComfyUI-Trellis2/main/wheels/Windows/Torch270/nvdiffrec_render-0.0.0-cp312-cp312-win_amd64.whl' `
        'https://raw.githubusercontent.com/visualbruno/ComfyUI-Trellis2/main/wheels/Windows/Torch270/flex_gemm-0.0.1-cp312-cp312-win_amd64.whl' `
        'https://raw.githubusercontent.com/visualbruno/ComfyUI-Trellis2/main/wheels/Windows/Torch270/o_voxel-0.0.1-cp312-cp312-win_amd64.whl'

    uv pip install --python $Python xformers==0.0.30 `
        --index-url https://download.pytorch.org/whl/cu128

    uv pip install --python $Python `
        imageio imageio-ffmpeg tqdm easydict opencv-python-headless ninja trimesh `
        transformers==4.57.3 gradio==6.0.1 tensorboard pandas lpips zstandard `
        kornia timm safetensors huggingface-hub hf-xet `
        'git+https://github.com/EasternJournalist/utils3d.git@9a4eb15e4021b67b12c460c7057d642626897ec8'

    $env:ATTN_BACKEND = 'xformers'
    $env:FLEX_GEMM_USE_AUTOTUNE_CACHE = '0'
    $env:FLEX_GEMM_AUTOSAVE_AUTOTUNE_CACHE = '0'
    & $Python -c "import torch, cumesh, flex_gemm, o_voxel, xformers.ops; import nvdiffrast.torch; from nvdiffrec_render.light import EnvironmentLight; from transformers import DINOv3ViTModel; print('Windows CUDA environment OK:', torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))"
}
finally {
    Pop-Location
}
