"""Model loading utilities for violence detection inference.

This project is inference-only. HuggingFace automatically caches model files
after the first successful download, so later runs can reuse the local cache.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
from transformers import (
    AutoImageProcessor,
    AutoModelForImageClassification,
    AutoModelForVideoClassification,
    AutoProcessor,
)


PRIMARY_MODEL_ID = "Nikeytas/videomae-crime-detector-production-v1"
FALLBACK_MODEL_ID = "jaranohaal/vit-base-violence-detection"

ModelKind = Literal["video", "image"]


@dataclass
class LoadedModel:
    """Container for whichever HuggingFace model loaded successfully."""

    model_id: str
    kind: ModelKind
    processor: object
    model: torch.nn.Module
    device: torch.device


def _friendly_hf_error(model_id: str, exc: Exception) -> RuntimeError:
    return RuntimeError(
        "Could not load HuggingFace model "
        f"'{model_id}'. Check your internet connection, HuggingFace availability, "
        "and that the model repository is public. If this is the first run, the "
        "model must be downloaded before offline inference can work. "
        f"Original error: {type(exc).__name__}: {exc}"
    )


def _load_primary(device: torch.device) -> LoadedModel:
    # Primary model: VideoMAE fine-tuned on the UCF Crime dataset for video-level
    # crime/violence classification across short clips.
    processor = AutoProcessor.from_pretrained(PRIMARY_MODEL_ID)
    model = AutoModelForVideoClassification.from_pretrained(PRIMARY_MODEL_ID)
    model.to(device)
    model.eval()
    return LoadedModel(PRIMARY_MODEL_ID, "video", processor, model, device)


def _load_fallback(device: torch.device) -> LoadedModel:
    # Fallback model: ViT fine-tuned on the Real Life Violence Situations dataset
    # for frame-by-frame image classification.
    try:
        processor = AutoImageProcessor.from_pretrained(FALLBACK_MODEL_ID)
    except Exception:
        processor = AutoProcessor.from_pretrained(FALLBACK_MODEL_ID)

    model = AutoModelForImageClassification.from_pretrained(FALLBACK_MODEL_ID)
    model.to(device)
    model.eval()
    return LoadedModel(FALLBACK_MODEL_ID, "image", processor, model, device)


def load_model() -> LoadedModel:
    """Try the VideoMAE model first, then fall back to ViT if needed."""

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    primary_error: Exception | None = None

    try:
        loaded = _load_primary(device)
        print(f"Using model: {loaded.model_id}")
        print(f"Model type: VideoMAE clip classification")
        print(f"Device: {loaded.device}")
        return loaded
    except (OSError, RuntimeError, ValueError) as exc:
        primary_error = exc
        print(f"Primary model failed to load: {type(exc).__name__}: {exc}")
        print("Trying fallback ViT frame classifier...")

    try:
        loaded = _load_fallback(device)
        print(f"Using model: {loaded.model_id}")
        print(f"Model type: ViT frame classification")
        print(f"Device: {loaded.device}")
        return loaded
    except (OSError, RuntimeError, ValueError) as exc:
        if primary_error is not None:
            raise _friendly_hf_error(
                f"{PRIMARY_MODEL_ID}' and fallback '{FALLBACK_MODEL_ID}", exc
            ) from exc
        raise _friendly_hf_error(FALLBACK_MODEL_ID, exc) from exc


def violent_class_index(model: torch.nn.Module) -> int:
    """Best-effort lookup for the label that represents violence."""

    id2label = getattr(model.config, "id2label", {}) or {}
    for idx, label in id2label.items():
        normalized = str(label).lower()
        if any(term in normalized for term in ("violence", "violent", "fight", "abuse", "assault")):
            return int(idx)

    # Binary classifiers commonly expose labels as LABEL_0/LABEL_1. In many
    # violence-detection checkpoints, index 1 is the positive class.
    if getattr(model.config, "num_labels", 2) == 2:
        return 1

    return 0
