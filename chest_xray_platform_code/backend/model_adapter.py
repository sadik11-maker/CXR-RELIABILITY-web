"""
Notebook integration point.

IMPORTANT:
- Do not invent scores or load an arbitrary checkpoint into the wrong architecture.
- Move/copy the exact architecture, transforms, label order and checkpoint-loading
  functions from your notebooks into this adapter.
- Verify inference against saved notebook logits before exposing predictions.
"""
from pathlib import Path
from config import PROJECT_ROOT, FINDINGS

MODEL_CHECKPOINTS = {
    "efficientnet_b0": PROJECT_ROOT / "runs" / "efficientnet_b0_raw_s0" / "best.pt",
    "resnet50": PROJECT_ROOT / "runs" / "resnet50_raw_s0" / "best.pt",
    "densenet121": PROJECT_ROOT / "runs" / "densenet121_raw_s0" / "best.pt",
    "convnext_tiny": PROJECT_ROOT / "runs" / "convnext_tiny_raw_s0" / "best.pt",
    "hybrid_a": PROJECT_ROOT / "runs" / "hybrid_a_raw_s0" / "best.pt",
    "hybrid_c": PROJECT_ROOT / "runs_v2" / "hybrid_c_raw_s0" / "best.pt",
    "hybrid_d": PROJECT_ROOT / "runs_v2" / "hybrid_d_raw_s0" / "best.pt",
}

def checkpoint_status() -> dict[str, bool]:
    return {model_id: path.is_file() for model_id, path in MODEL_CHECKPOINTS.items()}

def inference_ready() -> bool:
    # This remains False until the real notebook model code is integrated and verified.
    return False

def predict_image(image_path: Path, model_id: str) -> list[dict]:
    """
    TODO: implement using the exact notebook code.

    Expected return:
      [{"finding": "Atelectasis", "probability": 0.42}, ...]

    Use the exact 14-class order, image preprocessing, architecture and calibration
    configuration used by the selected experiment.
    """
    raise NotImplementedError(
        "Connect the trained checkpoint and notebook inference pipeline first."
    )
