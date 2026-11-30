from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.inference.predict import load_trained_predict_fn
from src.patching.grid import compute_patch_origins
from src.eval.reconstruct import reconstruct_prediction

PATCH_SIZE = 256
STRIDE = 128
NUM_CLASSES = 5

# Update these paths only if your checkpoint filenames/folders differ.
CHECKPOINTS = {
    "Type I": PROJECT_ROOT / "combined_comparison" / "candidate_checkpoints" / "Type_I" / "I-DL-BOTH.pt",
    "Type II": PROJECT_ROOT / "combined_comparison" / "candidate_checkpoints" / "Type_II" / "II-AUN-L.pt",
    "Type III": PROJECT_ROOT / "combined_comparison" / "candidate_checkpoints" / "Type_III" / "III-AUN-L.pt",
}

CLASS_NAMES = ["Alpha", "TiB2", "TiN", "FeTiB", "Fe2B"]
CLASS_COLORS = [
    (128, 128, 128),   # Alpha
    (0, 114, 178),     # TiB2
    (220, 50, 47),     # TiN
    (0, 158, 115),     # FeTiB
    (230, 159, 0),     # Fe2B
]


def load_config() -> dict:
    candidates = [
        PROJECT_ROOT / "configs" / "config_personC.yaml",
        PROJECT_ROOT / "configs" / "config.yaml",
    ]
    config_path = next((p for p in candidates if p.exists()), None)
    if config_path is None:
        raise FileNotFoundError(
            "Could not find configs/config_personC.yaml or configs/config.yaml."
        )
    with config_path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}

    # Checkpoints contain trained weights; avoid downloading ImageNet weights.
    config.setdefault("training", {})
    config["training"]["deeplab_encoder_weights"] = None
    return config


def _to_numpy_probs(value: Any) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=np.float32)


def _pad_if_too_small(image: np.ndarray, patch_size: int) -> tuple[np.ndarray, tuple[int, int]]:
    h, w = image.shape
    pad_h = max(0, patch_size - h)
    pad_w = max(0, patch_size - w)
    if pad_h == 0 and pad_w == 0:
        return image, (h, w)

    # Reflect padding fails for a dimension of length 1; edge padding handles that case.
    mode = "reflect" if h > 1 and w > 1 else "edge"
    padded = np.pad(image, ((0, pad_h), (0, pad_w)), mode=mode)
    return padded, (h, w)


def run_segmentation(image: np.ndarray, predict_fn) -> tuple[np.ndarray, int]:
    """Run tiled inference and return a full-resolution class-ID mask."""
    image = np.asarray(image, dtype=np.uint8)
    if image.ndim != 2:
        raise ValueError("Expected a 2-D grayscale image.")

    padded, original_shape = _pad_if_too_small(image, PATCH_SIZE)
    h, w = padded.shape
    origins = compute_patch_origins(h, w, PATCH_SIZE, STRIDE)

    patch_probs = {}
    patch_coords = []
    for y0, x0 in origins:
        patch = padded[y0:y0 + PATCH_SIZE, x0:x0 + PATCH_SIZE]
        probs = _to_numpy_probs(predict_fn(patch))
        if probs.ndim == 4 and probs.shape[0] == 1:
            probs = probs[0]
        if probs.shape != (NUM_CLASSES, PATCH_SIZE, PATCH_SIZE):
            raise ValueError(
                f"Model returned probability shape {probs.shape}; expected "
                f"({NUM_CLASSES}, {PATCH_SIZE}, {PATCH_SIZE})."
            )
        patch_probs[(y0, x0)] = probs
        patch_coords.append((y0, x0, PATCH_SIZE))

    mask = reconstruct_prediction(
        patch_probs=patch_probs,
        patch_coords=patch_coords,
        image_shape=(h, w),
        num_classes=NUM_CLASSES,
        validate_probabilities=True,
    )
    original_h, original_w = original_shape
    return np.asarray(mask[:original_h, :original_w], dtype=np.uint8), len(origins)


def get_predictor(steel_type: str):
    checkpoint_path = CHECKPOINTS[steel_type]
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found:\n{checkpoint_path}\n\n"
            "Check the checkpoint folder structure in the README."
        )

    config = load_config()
    predict_fn, metadata = load_trained_predict_fn(str(checkpoint_path), config)
    return predict_fn, metadata
