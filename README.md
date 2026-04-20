# Skin Disease Classification – Backend (FastAPI)

REST API for skin disease classification using a trained **EfficientNet-B3** model (7 classes). The model is loaded once at startup; each request runs inference only.

## Model

- **Architecture**: EfficientNet-B3 (via `timm`), 7 classes.
- **Trained in**: Google Colab (PyTorch).
- **Saved format**: PyTorch state dict (e.g. `best_model.pth`).

Place your trained `best_model.pth` in the `backend` folder (or set `MODEL_PATH` in `.env`). The notebook saves it with `torch.save(model.state_dict(), 'best_model.pth')`.

## Setup

```bash
cd backend
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
# source venv/bin/activate
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and set `MODEL_PATH` if your model is not at `backend/best_model.pth`.

## Run

```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

- API: http://localhost:8000  
- Docs: http://localhost:8000/docs  

## Endpoints

| Method | Path     | Description                    |
|--------|----------|--------------------------------|
| GET    | /health  | Health check, model loaded     |
| POST   | /predict | Upload image, get prediction   |

### POST /predict

- **Request**: `multipart/form-data`, field `file` = image (JPEG/PNG/WebP, max 10 MB).
- **Response** (JSON):
  - `predicted_class`: display name of top class
  - `confidence`: percentage (0–100)
  - `all_probabilities`: `{ "Melanoma": 92.45, "Nevus": 3.12, ... }`

## Deployment

Compatible with Render, Railway, AWS, GCP, etc. Set `PORT` and optionally `MODEL_PATH`. Use a single worker or ensure the model is loaded once per process.
