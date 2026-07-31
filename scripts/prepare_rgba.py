from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def make_transparent(input_path: Path, output_path: Path, tolerance: float) -> None:
    image = np.asarray(Image.open(input_path).convert("RGB"))
    border = np.concatenate((image[0], image[-1], image[:, 0], image[:, -1]), axis=0)
    background_color = np.median(border.astype(np.float32), axis=0)
    distance = np.linalg.norm(image.astype(np.float32) - background_color, axis=2)
    transparent_threshold = tolerance
    opaque_threshold = max(160.0, tolerance * 3.8)
    candidate = (distance < opaque_threshold).astype(np.uint8)

    count, labels = cv2.connectedComponents(candidate, connectivity=4)
    edge_labels = np.unique(
        np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1]))
    )
    background = np.isin(labels, edge_labels[edge_labels != 0]) if count > 1 else candidate.astype(bool)

    matte = np.clip(
        (distance - transparent_threshold) / (opaque_threshold - transparent_threshold),
        0.0,
        1.0,
    )
    alpha = np.full(image.shape[:2], 255, dtype=np.uint8)
    alpha[background] = np.round(matte[background] * 255).astype(np.uint8)
    rgba = np.dstack((image, alpha))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgba, "RGBA").save(output_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Remove a flat background from a TRELLIS test image.")
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tolerance", type=float, default=42.0)
    args = parser.parse_args()
    make_transparent(args.input, args.output, args.tolerance)


if __name__ == "__main__":
    main()
