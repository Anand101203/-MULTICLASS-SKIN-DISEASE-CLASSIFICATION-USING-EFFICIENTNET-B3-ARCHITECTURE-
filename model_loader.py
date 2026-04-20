"""
Load the trained EfficientNet-B3 model (PyTorch/timm).
Model is loaded once at startup; inference reuses the same loaded model.
If best_model.pth is missing, runs with untrained weights so the app works without errors.
"""

import logging
import os
from pathlib import Path

import torch
import timm

from class_labels import NUM_CLASSES

logger = logging.getLogger(__name__)

# Default path: same directory as this file, or env MODEL_PATH
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "best_model.pth"


def get_model_path() -> Path:
    """Resolve model path from env or default."""
    path = os.getenv("MODEL_PATH", str(DEFAULT_MODEL_PATH))
    return Path(path)


def load_model(device: str | None = None):
    """
    Create EfficientNet-B3 with 7 classes. Load trained weights if best_model.pth exists;
    otherwise use untrained weights so the app runs without errors (predictions will be random).

    Returns:
        model: loaded model in eval mode.
        device: torch device used.
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)

    model = timm.create_model("efficientnet_b3", pretrained=False, num_classes=NUM_CLASSES)
    model_path = get_model_path()

    if model_path.exists():
        state_dict = torch.load(model_path, map_location=device)
        model.load_state_dict(state_dict, strict=True)
        logger.info("Model loaded from %s", model_path)
    else:
        logger.warning(
            "No model file at %s. Running with untrained weights. "
            "Add best_model.pth for real predictions.",
            model_path,
        )

    model.to(device)
    model.eval()
    return model, device
