from pathlib import Path
import tempfile
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from config import CORS_ORIGINS, FINDINGS
from model_adapter import MODEL_CHECKPOINTS, MODEL_NAMES, checkpoint_status, explain_image, inference_ready, predict_image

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
            "Backend is running, but one or more model checkpoints or calibration files are missing.",
    }

@app.get("/api/models")
def models():
    checkpoints = checkpoint_status()
    return {
        "models": [
            {
                "id": model_id,
                "name": name,
                "checkpoint_found": checkpoints.get(model_id, False),
                "inference_enabled": inference_ready(),
            }
            for model_id, name in MODEL_NAMES.items()
        ]
    }

@app.get("/api/findings")
def findings():
    return {"findings": FINDINGS}

@app.get("/api/metrics")
def metrics():
    import json
    import numpy as np

    rows = []
    for model_id, name in MODEL_NAMES.items():
        records = []
        for seed in range(3):
            run_root = MODEL_CHECKPOINTS[model_id].parents[1]
            metric_file = run_root / f"{model_id}_raw_s{seed}" / "metrics.json"
            if metric_file.is_file():
                records.append(json.loads(metric_file.read_text(encoding="utf-8")))
        if not records:
            continue
        class_names = records[0].get("test_auc", {}).keys()
        rows.append({
            "id": model_id,
            "name": name,
            "seeds": len(records),
            "val_macro_auc_mean": float(np.mean([r["val_macro_auc"] for r in records])),
            "test_macro_auc_mean": float(np.mean([r["test_macro_auc"] for r in records])),
            "test_macro_auc_sd": float(np.std([r["test_macro_auc"] for r in records], ddof=1)) if len(records) > 1 else None,
            "test_auc": {c: float(np.mean([r["test_auc"][c] for r in records])) for c in class_names},
        })
    return {
        "status": "ready" if rows else "not_configured",
        "message": "Measured seed-level run metrics from the saved experiment artifacts.",
        "models": rows,
    }

@app.get("/api/calibration")
def calibration():
    import json
    from pathlib import Path
    from config import PROJECT_ROOT

    calibration_file = PROJECT_ROOT / "app" / "calibration.json"
    if not calibration_file.is_file():
        raise HTTPException(status_code=503, detail="Calibration results are unavailable.")
    raw = json.loads(calibration_file.read_text(encoding="utf-8"))
    return {"models": [
        {"id": model_id, "name": MODEL_NAMES[model_id], "temperature": values["T"],
         "val_bce_before": values["val_bce_before"], "val_bce_after": values["val_bce_after"]}
        for model_id, values in raw.items() if model_id in MODEL_NAMES
    ]}

@app.post("/api/predict")
async def predict(model: str = Form(...), file: UploadFile = File(...)):
    if not inference_ready():
        raise HTTPException(
            status_code=503,
            detail="Inference is unavailable because model checkpoints or calibration data are missing.",
        )
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=415, detail="Upload a supported image file (PNG or JPEG). DICOM is not supported.")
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
    except ValueError as exc:
        raise HTTPException(status_code=415, detail=str(exc))
    finally:
        if temp_path and temp_path.exists():
            temp_path.unlink()

@app.post("/api/explain")
async def explain(model: str = Form(...), finding: str = Form(...), file: UploadFile = File(...)):
    if not inference_ready():
        raise HTTPException(status_code=503, detail="Model inference is unavailable: checkpoints or calibration data are missing.")
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=415, detail="Upload a PNG or JPEG image.")
    content = await file.read()
    if not content or len(content) > 20 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="File is empty or exceeds 20 MB.")
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=Path(file.filename or "upload.png").suffix[:12]) as temp:
            temp.write(content)
            temp_path = Path(temp.name)
        return {"model": model, "finding": finding, "overlay_png_base64": explain_image(temp_path, model, finding),
                "method": "Grad-CAM", "warning": "Attribution visualization only; it does not establish model correctness."}
    except ValueError as exc:
        raise HTTPException(status_code=415, detail=str(exc))
    finally:
        if temp_path and temp_path.exists():
            temp_path.unlink()
