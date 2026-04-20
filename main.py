"""
FastAPI backend for skin disease classification.
Loads the trained EfficientNet-B3 model on startup; runs inference on POST /predict.
"""

import logging
from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from class_labels import get_all_class_names, get_class_name
from image_preprocessing import load_and_preprocess_image
from model_loader import get_model_path, load_model

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Global model state (loaded once at startup)
# ---------------------------------------------------------------------------
_model = None
_device = None
_trained_weights_loaded = False

# Allowed image content types and max size (e.g. 10 MB)
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp"}
MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model once when the app starts. Uses trained weights if .pth exists, else untrained (app runs without errors)."""
    global _model, _device, _trained_weights_loaded
    _model, _device = load_model()
    _trained_weights_loaded = get_model_path().exists()
    logger.info("Model ready on device: %s", _device)
    yield
    _model = None
    _device = None
    _trained_weights_loaded = False


app = FastAPI(
    title="Skin Disease Classification API",
    description="Predict skin disease class from an image using EfficientNet-B3.",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS: allow frontend (development and common deployment origins)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Restrict in production to your frontend URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Response model
# ---------------------------------------------------------------------------
def build_prediction_response(predicted_class: str, confidence: float, all_probabilities: dict[str, float]) -> dict:
    """Standard JSON response for /predict."""
    return {
        "predicted_class": predicted_class,
        "confidence": round(confidence, 2),
        "all_probabilities": {k: round(v, 2) for k, v in all_probabilities.items()},
    }


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/health")
def health():
    """Health check for deployment platforms and load balancers."""
    return {
        "status": "ok",
        "model_loaded": _model is not None,
        "trained_weights_loaded": _trained_weights_loaded,
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    Run inference on an uploaded image.
    Expects multipart/form-data with field 'file' (image file).
    """
    if _model is None or _device is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    # Validate file type
    content_type = file.content_type or ""
    if content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type. Allowed: {', '.join(ALLOWED_CONTENT_TYPES)}",
        )

    # Read and validate size
    contents = await file.read()
    if len(contents) > MAX_FILE_SIZE_BYTES:
        raise HTTPException(
            status_code=400,
            detail=f"File too large. Max size: {MAX_FILE_SIZE_BYTES // (1024*1024)} MB",
        )
    if len(contents) == 0:
        raise HTTPException(status_code=400, detail="Empty file")

    try:
        # Preprocess: bytes -> tensor (1, 3, 224, 224)
        tensor = load_and_preprocess_image(contents)
        tensor = tensor.to(_device)
    except Exception as e:
        logger.exception("Image preprocessing failed")
        raise HTTPException(status_code=400, detail=f"Invalid image: {str(e)}") from e

    try:
        with torch.no_grad():
            logits = _model(tensor)
            probs = torch.softmax(logits, dim=1)
            probs_np = probs.cpu().numpy().flatten()
    except Exception as e:
        logger.exception("Inference failed")
        raise HTTPException(status_code=500, detail="Inference failed") from e

    class_names = get_all_class_names()
    if len(probs_np) != len(class_names):
        raise HTTPException(status_code=500, detail="Model output size mismatch")

    all_probabilities = {name: float(probs_np[i]) * 100 for i, name in enumerate(class_names)}
    predicted_idx = int(probs_np.argmax())
    predicted_class = get_class_name(predicted_idx)
    confidence = float(probs_np[predicted_idx]) * 100

    return build_prediction_response(predicted_class, confidence, all_probabilities)
