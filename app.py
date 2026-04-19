from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, validator
import numpy as np
import os
import logging

from model_utils import MLPInference

# -------------------------
# Logging (Cloud Run friendly)
# -------------------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# -------------------------
# App init
# -------------------------
app = FastAPI(title="MNIST Prediction API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten later for production
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -------------------------
# Load model (once at startup)
# -------------------------
MODEL_PATH = os.getenv("MODEL_PATH", "saved_models/mnist_mlp.npz")

try:
    model = MLPInference(MODEL_PATH)
    logger.info(f"Model loaded from {MODEL_PATH}")
except Exception as e:
    logger.error(f"Failed to load model: {e}")
    model = None


# -------------------------
# Request schema
# -------------------------
class PredictRequest(BaseModel):
    pixels: list[float] = Field(..., min_length=784, max_length=784)

    @validator("pixels")
    def validate_pixels(cls, v):
        if any(p < 0 or p > 255 for p in v):
            raise ValueError("Pixel values must be between 0 and 255")
        return v


# -------------------------
# Routes
# -------------------------
@app.get("/")
def root():
    return {"message": "MNIST prediction API is running"}


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": model is not None
    }


@app.post("/predict")
def predict_digit(request: PredictRequest):
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded")

    try:
        # Normalize + reshape
        x = np.array(request.pixels, dtype=np.float32) / 255.0
        x = x.reshape(1, 784)

        preds, confidences, probs = model.predict(x)

        return {
            "prediction": int(preds[0]),
            "confidence": float(confidences[0]),
            "probabilities": probs[0].tolist(),
        }

    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail="Prediction failed")