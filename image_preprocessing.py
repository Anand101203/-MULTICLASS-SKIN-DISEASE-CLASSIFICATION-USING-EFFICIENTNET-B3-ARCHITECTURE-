"""
Image preprocessing for inference. Must match training pipeline:
- Resize to 224x224
- ImageNet normalization: mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)
- Output: tensor of shape (1, 3, 224, 224) for PyTorch model
"""

import io
import numpy as np
from PIL import Image
import torch

# ImageNet normalization (same as in Colab training)
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

INPUT_SIZE = (224, 224)


def load_and_preprocess_image(image_bytes: bytes) -> torch.Tensor:
    """
    Load image from bytes, resize to 224x224, normalize, and return tensor.
    Expects RGB image; converts if necessary.

    Returns:
        Tensor of shape (1, 3, 224, 224), dtype float32, device unchanged.
    """
    img = Image.open(io.BytesIO(image_bytes))
    img = img.convert("RGB")
    arr = np.array(img, dtype=np.float32) / 255.0

    # Resize using PIL for consistency (then convert to numpy)
    img_resized = img.resize((INPUT_SIZE[1], INPUT_SIZE[0]), Image.BILINEAR)
    arr = np.array(img_resized, dtype=np.float32) / 255.0

    # Normalize with ImageNet stats
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD

    # HWC -> CHW, then add batch dim: (1, 3, 224, 224)
    arr = np.transpose(arr, (2, 0, 1))
    tensor = torch.from_numpy(arr).float().unsqueeze(0)
    return tensor


