"""FastAPI service for the FA23-BCS-003 Food-101 classifier.

GET  /accuracy -> values from metrics.json written by the training run that produced the served model.pt
POST /predict  -> multipart field "image"; returns {"label": <Food-101 class>, "confidence": <0..1>}
"""
import io
import json
import os
from pathlib import Path

import torch
import torchvision
import torchvision.transforms as T
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

MODEL_DIR = Path(os.environ.get("MODEL_DIR", Path(__file__).parent / "model"))
torch.set_num_threads(max(1, os.cpu_count() or 1))

METRICS = json.loads((MODEL_DIR / "metrics.json").read_text())
_ck = torch.load(MODEL_DIR / "model.pt", map_location="cpu")
CLASSES = _ck["classes"]
MODEL = torchvision.models.resnet50(weights=None)
MODEL.fc = torch.nn.Linear(MODEL.fc.in_features, len(CLASSES))
MODEL.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in _ck["state_dict"].items()})
MODEL.eval()
del _ck

# Exactly the test-time transform used in kaggle/train.py
PREPROCESS = T.Compose([
    T.Resize(256),
    T.CenterCrop(224),
    T.ToTensor(),
    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

app = FastAPI(title="FA23-BCS-003 Food-101 classifier")


@app.get("/accuracy")
def accuracy():
    return {
        "accuracy": float(METRICS["accuracy"]),
        "model_version": METRICS["model_version"],
        "trained_on_batch": METRICS["trained_on_batch"],
        "gpus": int(METRICS["gpus"]),
        "train_minutes": float(METRICS["train_minutes"]),
        "student_id": METRICS["student_id"],
    }


@app.post("/predict")
async def predict(image: UploadFile = File(...)):
    data = await image.read()
    try:
        img = Image.open(io.BytesIO(data)).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="field 'image' is not a readable image")
    with torch.inference_mode():
        probs = torch.softmax(MODEL(PREPROCESS(img).unsqueeze(0)), dim=1)[0]
    conf, idx = probs.max(0)
    return {"label": CLASSES[int(idx)], "confidence": round(float(conf), 4)}


@app.get("/health")
def health():
    return {"status": "ok"}
