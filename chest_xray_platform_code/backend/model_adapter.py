"""Adapter to the project's existing, notebook-derived inference implementation."""
import sys
from pathlib import Path

from config import PROJECT_ROOT

_APP_DIR = PROJECT_ROOT / "app"
if str(_APP_DIR) not in sys.path:
    sys.path.insert(0, str(_APP_DIR))

from inference import ARCHS, ARCH_LABEL, CLASSES, ENSEMBLE, RUNS, SEED, calibrated_probs

MODEL_CHECKPOINTS = {arch: RUNS / f"{arch}_raw_s{SEED}" / "best.pt" for arch in ARCHS}
MODEL_NAMES = {arch: ARCH_LABEL[arch] for arch in ARCHS}

def checkpoint_status() -> dict[str, bool]:
    return {model_id: path.is_file() for model_id, path in MODEL_CHECKPOINTS.items()}

def inference_ready() -> bool:
    return all(checkpoint_status().values()) and (_APP_DIR / "calibration.json").is_file()

def predict_image(image_path: Path, model_id: str) -> list[dict]:
    if model_id not in (*ARCHS, ENSEMBLE):
        raise ValueError(f"Unsupported model: {model_id}")
    from PIL import Image, UnidentifiedImageError
    from inference import preprocess

    try:
        with Image.open(image_path) as image:
            x224 = preprocess(image)
    except (OSError, UnidentifiedImageError) as exc:
        raise ValueError("The uploaded file is not a supported image.") from exc
    probabilities = calibrated_probs(x224)[model_id]
    return [
        {"finding": finding, "probability": float(probability)}
        for finding, probability in zip(CLASSES, probabilities)
    ]

def explain_image(image_path: Path, model_id: str, finding: str) -> str:
    """Return a base64 PNG Grad-CAM overlay from the model's audited CAM code."""
    import base64
    import cv2
    import numpy as np
    import torch
    from PIL import Image, UnidentifiedImageError
    from gradcam import gradcam_batch
    from inference import DEV, get_model, preprocess, to_gray_uint8, to_tensor

    if model_id == ENSEMBLE:
        model_id = "convnext_tiny"
    if model_id not in ARCHS:
        raise ValueError(f"Unsupported model: {model_id}")
    if finding not in CLASSES:
        raise ValueError(f"Unsupported finding: {finding}")
    try:
        with Image.open(image_path) as image:
            x224 = preprocess(image)
            gray = to_gray_uint8(image)
    except (OSError, UnidentifiedImageError) as exc:
        raise ValueError("The uploaded file is not a supported image.") from exc
    model = get_model(model_id)
    x = to_tensor(x224)
    cls = torch.tensor([CLASSES.index(finding)], device=DEV)
    cam = gradcam_batch(model, model_id, x, cls)[0]
    cam = cam / (float(cam.max()) + 1e-8)
    gray = cv2.resize(gray, (512, 512), interpolation=cv2.INTER_AREA)
    cam = cv2.resize(cam, (512, 512), interpolation=cv2.INTER_LINEAR)
    heat = cv2.cvtColor(cv2.applyColorMap((np.clip(cam, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    base = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    overlay = cv2.addWeighted(base, 0.6, heat, 0.4, 0)
    ok, encoded = cv2.imencode(".png", cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    if not ok:
        raise RuntimeError("Could not encode Grad-CAM overlay.")
    return base64.b64encode(encoded.tobytes()).decode("ascii")
