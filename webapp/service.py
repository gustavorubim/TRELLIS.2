from __future__ import annotations

import gc
import os
from pathlib import Path
from typing import Callable


REPO_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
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
from PIL import Image

from scripts.convert_glb_to_stl import convert_glb_to_stl
from scripts.prepare_rgba import make_transparent
from scripts.run_sample import export_glb
from trellis2.pipelines import Trellis2ImageTo3DPipeline


ProgressCallback = Callable[[float, str, str], None]


class TrellisService:
    def __init__(self) -> None:
        self.pipeline: Trellis2ImageTo3DPipeline | None = None

    def load(self, progress: ProgressCallback) -> None:
        if self.pipeline is not None:
            return
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available to PyTorch.")
        progress(0.12, "loading", "Loading TRELLIS.2-4B into the staged CUDA pipeline")
        self.pipeline = Trellis2ImageTo3DPipeline.from_pretrained("microsoft/TRELLIS.2-4B")
        self.pipeline.cuda()

    @staticmethod
    def _prepare_image(input_path: Path, output_path: Path) -> Image.Image:
        with Image.open(input_path) as source:
            source.load()
            has_alpha = source.mode == "RGBA" and source.getextrema()[3][0] < 255
            if has_alpha:
                source.save(output_path)
            else:
                make_transparent(input_path, output_path, tolerance=42.0)

        prepared = Image.open(output_path)
        prepared.load()
        if prepared.mode != "RGBA" or prepared.getextrema()[3][0] == 255:
            prepared.close()
            raise ValueError(
                "The object could not be separated from its background. "
                "Use a transparent PNG or an object photographed against a plain light background."
            )
        return prepared

    def process(
        self,
        input_path: Path,
        output_dir: Path,
        seed: int,
        steps: int,
        progress: ProgressCallback,
    ) -> dict[str, object]:
        output_dir.mkdir(parents=True, exist_ok=True)
        rgba_path = output_dir / "input_rgba.png"
        glb_path = output_dir / "model.glb"
        stl_path = output_dir / "model.stl"

        progress(0.05, "preparing", "Preparing the foreground and transparency mask")
        image = self._prepare_image(input_path, rgba_path)
        self.load(progress)
        assert self.pipeline is not None

        progress(0.25, "generating", "Generating geometry and PBR material on the CUDA GPU")
        outputs = self.pipeline.run(
            image,
            seed=seed,
            pipeline_type="512",
            sparse_structure_sampler_params={"steps": steps},
            shape_slat_sampler_params={"steps": steps},
            tex_slat_sampler_params={"steps": steps},
        )
        image.close()
        mesh = outputs[0]
        mesh.simplify(16_777_216)

        progress(0.78, "exporting_glb", "Baking texture and exporting the interactive GLB")
        export_mode = export_glb(
            mesh,
            glb_path,
            textured=True,
            decimation_target=150_000,
            texture_size=1024,
        )

        progress(0.92, "exporting_stl", "Converting the finalized mesh to geometry-only STL")
        stl_info = convert_glb_to_stl(glb_path, stl_path)
        raw_vertices = int(mesh.vertices.shape[0])
        raw_faces = int(mesh.faces.shape[0])

        del outputs, mesh
        gc.collect()
        torch.cuda.empty_cache()
        return {
            "glb": str(glb_path),
            "stl": str(stl_path),
            "export_mode": export_mode,
            "raw_vertices": raw_vertices,
            "raw_faces": raw_faces,
            "final_vertices": stl_info["vertices"],
            "final_faces": stl_info["faces"],
            "gpu": torch.cuda.get_device_name(0),
        }
