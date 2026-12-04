import os
import json
import shutil
import time
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse
from tier1_edge.models.tier2_server.trainer import train_and_export, REGISTRY_DIR, REGISTRY_META

app = FastAPI(title="Tier 2 - Automated Sorting Server")

DATASET_TRAIN_DIR = "tier2_server/dataset/train"
FLAGGED_DIR = "tier2_server/flagged"

@app.post("/ingest")
async def ingest_image(
    file: UploadFile = File(...),
    label: str = Form(None),
    confidence: float = Form(0.0)
):
    """Ingests flagged images from Tier 1 into the dataset."""
    timestamp = int(time.time() * 1000)
    filename = f"{timestamp}_{file.filename}"

    # If a ground-truth label is provided, add directly to training dataset
    if label:
        target_dir = os.path.join(DATASET_TRAIN_DIR, label)
        os.makedirs(target_dir, exist_ok=True)
    else:
        target_dir = FLAGGED_DIR
        os.makedirs(target_dir, exist_ok=True)

    file_path = os.path.join(target_dir, filename)
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    return {
        "status": "ingested",
        "saved_to": file_path,
        "confidence": confidence
    }

@app.post("/train")
def trigger_training(epochs: int = 5):
    """Retrains the model on the expanded dataset and versions it."""
    result = train_and_export(epochs=epochs)
    return {"status": "trained", "model_metadata": result}

@app.get("/model/latest")
def get_latest_model_metadata():
    """Returns metadata for the newest model version in the registry."""
    if not os.path.exists(REGISTRY_META):
        raise HTTPException(status_code=404, detail="No models trained yet.")
    with open(REGISTRY_META, "r") as f:
        history = json.load(f)
    return history[-1]

@app.get("/model/download/{version}")
def download_model(version: int):
    """Serves the requested ONNX model file to Tier 1."""
    model_path = os.path.join(REGISTRY_DIR, f"model_v{version}.onnx")
    if not os.path.exists(model_path):
        raise HTTPException(status_code=404, detail="Model version not found.")
    return FileResponse(model_path, media_type="application/octet-stream", filename=f"model_v{version}.onnx")