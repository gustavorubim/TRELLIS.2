from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
if os.name != "nt":
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
else:
    os.environ.setdefault("FLEX_GEMM_USE_AUTOTUNE_CACHE", "0")
    os.environ.setdefault("FLEX_GEMM_AUTOSAVE_AUTOTUNE_CACHE", "0")
os.environ.setdefault("CUDA_MODULE_LOADING", "LAZY")
os.environ.setdefault("ATTN_BACKEND", "xformers")
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("HF_HOME", str(REPO_ROOT / ".cache" / "huggingface"))
os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("TRELLIS_DINOV3_MODEL", "camenduru/dinov3-vitl16-pretrain-lvd1689m")
os.environ.setdefault("TRELLIS_DISABLE_REMBG", "1")
os.environ.setdefault("TRELLIS_MODEL_PROFILE", "512")

hf_hub_cache = REPO_ROOT / ".cache" / "huggingface" / "hub"
required_model_caches = (
    "models--microsoft--TRELLIS.2-4B",
    "models--microsoft--TRELLIS-image-large",
    "models--camenduru--dinov3-vitl16-pretrain-lvd1689m",
)
if all(any((hf_hub_cache / name / "snapshots").rglob("*.safetensors")) for name in required_model_caches):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch
import trimesh
from PIL import Image

from trellis2.pipelines import Trellis2ImageTo3DPipeline


def export_glb(mesh, output_path: Path, textured: bool, decimation_target: int, texture_size: int) -> str:
    if textured:
        import o_voxel

        glb = o_voxel.postprocess.to_glb(
            vertices=mesh.vertices,
            faces=mesh.faces,
            attr_volume=mesh.attrs,
            coords=mesh.coords,
            attr_layout=mesh.layout,
            voxel_size=mesh.voxel_size,
            aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
            decimation_target=decimation_target,
            texture_size=texture_size,
            remesh=False,
            verbose=True,
        )
        glb.export(output_path, extension_webp=True)
        return "pbr"

    fallback = trimesh.Trimesh(
        vertices=mesh.vertices.detach().cpu().numpy(),
        faces=mesh.faces.detach().cpu().numpy(),
        process=False,
    )
    fallback.export(output_path)
    return "geometry"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run TRELLIS.2-4B in Windows low-VRAM mode.")
    parser.add_argument("--input", type=Path, default=REPO_ROOT / "samples/input/retro_robot_rgba.png")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "outputs/retro_robot.glb")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--decimation-target", type=int, default=150_000)
    parser.add_argument("--texture-size", type=int, default=1024)
    parser.add_argument("--geometry-only", action="store_true")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available to PyTorch.")
    image = Image.open(args.input)
    if image.mode != "RGBA" or image.getextrema()[3] == (255, 255):
        raise ValueError("The low-VRAM sample runner requires an RGBA image with real transparency.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    pipeline = Trellis2ImageTo3DPipeline.from_pretrained("microsoft/TRELLIS.2-4B")
    pipeline.cuda()
    loaded = time.perf_counter()

    outputs = pipeline.run(
        image,
        seed=args.seed,
        pipeline_type="512",
        sparse_structure_sampler_params={"steps": args.steps},
        shape_slat_sampler_params={"steps": args.steps},
        tex_slat_sampler_params={"steps": args.steps},
    )
    generated = time.perf_counter()
    mesh = outputs[0]
    mesh.simplify(16_777_216)

    del outputs, pipeline
    gc.collect()
    torch.cuda.empty_cache()

    export_mode = export_glb(
        mesh,
        args.output,
        textured=not args.geometry_only,
        decimation_target=args.decimation_target,
        texture_size=args.texture_size,
    )
    finished = time.perf_counter()

    metadata = {
        "model": "microsoft/TRELLIS.2-4B",
        "dinov3_model": os.environ["TRELLIS_DINOV3_MODEL"],
        "input": str(args.input.resolve()),
        "output": str(args.output.resolve()),
        "pipeline_type": "512",
        "steps": args.steps,
        "seed": args.seed,
        "export_mode": export_mode,
        "vertices": int(mesh.vertices.shape[0]),
        "faces": int(mesh.faces.shape[0]),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "seconds": {
            "load": round(loaded - started, 2),
            "generation": round(generated - loaded, 2),
            "export": round(finished - generated, 2),
            "total": round(finished - started, 2),
        },
    }
    metadata_path = args.output.with_suffix(".json")
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
