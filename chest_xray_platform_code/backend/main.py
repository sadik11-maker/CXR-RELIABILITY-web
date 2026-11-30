from pathlib import Path
import tempfile
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from config import CORS_ORIGINS, FINDINGS, MODEL_NAMES
from model_adapter import checkpoint_status, inference_ready, predict_image

app = FastAPI(
    title="Chest X-ray Reliability Audit API",
    version="0.1.0",
    description="Research prototype API. Not for clinical use.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

@app.get("/api/health")
def health():
    ready = inference_ready()
    return {
        "status": "ok",
        "inference_ready": ready,
        "message": "Backend is running." if ready else
            "Backend is running, but real model inference has not been connected yet.",
    }

@app.get("/api/models")
def models():
    checkpoints = checkpoint_status()
    ids = [
        "efficientnet_b0", "resnet50", "densenet121",
        "convnext_tiny", "hybrid_a", "hybrid_c", "hybrid_d",
    ]
    return {
        "models": [
            {
                "id": model_id,
                "name": name,
                "checkpoint_found": checkpoints.get(model_id, False),
                "inference_enabled": inference_ready(),
            }
            for model_id, name in zip(ids, MODEL_NAMES)
        ]
    }

@app.get("/api/findings")
def findings():
    return {"findings": FINDINGS}

@app.get("/api/metrics")
def metrics():
    # Connect your final report metrics/artifacts here. Empty data is intentional:
    # do not substitute illustrative or invented values for measured results.
    return {
        "status": "not_configured",
        "message": "Connect the final experiment metrics from your research artifacts.",
        "models": [],
    }

@app.post("/api/predict")
async def predict(model: str = Form(...), file: UploadFile = File(...)):
    if not inference_ready():
        raise HTTPException(
            status_code=503,
            detail="Inference is not enabled. Integrate and verify the notebook model/checkpoint first.",
        )
    if not file.content_type or not (
        file.content_type.startswith("image/") or
        file.content_type in {"application/dicom", "application/octet-stream"}
    ):
        raise HTTPException(status_code=415, detail="Upload an image or supported DICOM file.")
    suffix = Path(file.filename or "upload.img").suffix[:12]
    content = await file.read()
    if not content or len(content) > 20 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="File is empty or exceeds 20 MB.")
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp:
            temp.write(content)
            temp_path = Path(temp.name)
        scores = predict_image(temp_path, model)
        return {
            "model": model,
            "findings": scores,
            "warning": "Research output only. Not a diagnosis or medical advice.",
        }
    except NotImplementedError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    finally:
        if temp_path and temp_path.exists():
            temp_path.unlink()
