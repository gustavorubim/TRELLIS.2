from __future__ import annotations

import argparse
import json
from pathlib import Path

import trimesh


def convert_glb_to_stl(input_path: Path, output_path: Path) -> dict[str, int | str]:
    scene = trimesh.load(input_path, force="scene", process=False)
    geometries = [
        geometry
        for geometry in scene.geometry.values()
        if isinstance(geometry, trimesh.Trimesh) and len(geometry.faces) > 0
    ]
    if not geometries:
        raise ValueError(f"No triangle geometry was found in {input_path}.")

    mesh = trimesh.util.concatenate(geometries)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(output_path, file_type="stl")
    return {
        "input": str(input_path.resolve()),
        "output": str(output_path.resolve()),
        "vertices": int(len(mesh.vertices)),
        "faces": int(len(mesh.faces)),
        "bytes": int(output_path.stat().st_size),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert a TRELLIS GLB mesh to geometry-only STL.")
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path, nargs="?")
    args = parser.parse_args()
    output = args.output or args.input.with_suffix(".stl")
    print(json.dumps(convert_glb_to_stl(args.input, output), indent=2))


if __name__ == "__main__":
    main()
