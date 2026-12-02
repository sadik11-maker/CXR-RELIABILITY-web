"""Preprocessing, model loading, calibration and ensemble. Logic copied from Sadik.ipynb (cells 18, 38)."""
import json
import os
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as tvm

APP = Path(__file__).resolve().parent
ROOT = APP.parent
RUNS = Path(os.getenv("CXR_RUNS_DIR", ROOT / "runs")).resolve()

# From notebook cell 6 (do not reorder: this is the model's output order).
CLASSES = ["Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule",
           "Pneumonia", "Pneumothorax", "Consolidation", "Edema", "Emphysema",
           "Fibrosis", "Pleural_Thickening", "Hernia"]

ARCHS = ["convnext_tiny", "densenet121", "resnet50", "efficientnet_b0"]
ARCH_LABEL = {"convnext_tiny": "ConvNeXt-Tiny", "densenet121": "DenseNet121",
              "resnet50": "ResNet50", "efficientnet_b0": "EfficientNet-B0"}
ENSEMBLE = "ensemble"
SEED = 0

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
AMP = DEV.type == "cuda"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def build_model(arch, pretrained, prior):
    m = tvm.get_model(arch, weights="DEFAULT" if pretrained else None)
    if hasattr(m, "classifier") and isinstance(m.classifier, nn.Linear):       # densenet
        parent, key = m, "classifier"; old = m.classifier
    elif hasattr(m, "fc"):                                                       # resnet
        parent, key = m, "fc"; old = m.fc
    else:                                                                        # efficientnet / convnext
        parent, key = m.classifier, -1; old = m.classifier[-1]
    new = nn.Linear(old.in_features, 14)
    with torch.no_grad():
        new.bias.copy_(torch.log(prior / (1 - prior)))
    if key == -1:
        parent[-1] = new
    else:
        setattr(parent, key, new)
    return m


def prep(x):
    x = x.expand(-1, 3, -1, -1)
    return ((x - MEAN.to(x.device)) / STD.to(x.device)).contiguous(memory_format=torch.channels_last)


def to_gray_uint8(img):
    """PIL image or ndarray -> 2-D uint8 gray, like cv2.imread(..., IMREAD_GRAYSCALE) in the notebook."""
    if hasattr(img, "mode") and img.mode not in ("L", "I;16", "I", "RGB"):   # palette / alpha / CMYK
        img = img.convert("RGB")
    a = np.asarray(img)
    if a.dtype != np.uint8:                                  # e.g. 16-bit PNG
        a = (a.astype(np.float32) / max(float(a.max()), 1.0) * 255).astype(np.uint8)
    if a.ndim == 3:
        a = cv2.cvtColor(a[..., :3], cv2.COLOR_RGB2GRAY)
    return a


def preprocess(img):
    """Any-size image -> 224x224 uint8, identical to cache/nb/raw224.npy (gray, cv2 INTER_AREA)."""
    return cv2.resize(to_gray_uint8(img), (224, 224), interpolation=cv2.INTER_AREA)


def to_tensor(x224):
    """(224,224) uint8 -> normalised (1,3,224,224) tensor on DEV."""
    x = torch.from_numpy(np.ascontiguousarray(x224)).float().div(255)[None, None].to(DEV)
    return prep(x)


_models = {}


def get_model(arch):
    if arch not in _models:
        m = build_model(arch, False, torch.full((14,), 0.1))
        m.load_state_dict(torch.load(RUNS / f"{arch}_raw_s{SEED}" / "best.pt", map_location="cpu"))
        _models[arch] = m.to(DEV).to(memory_format=torch.channels_last).eval()
    return _models[arch]


@torch.no_grad()
def raw_logits(arch, x224):
    with torch.autocast(device_type=DEV.type, dtype=torch.bfloat16, enabled=AMP):
        return get_model(arch)(to_tensor(x224)).float().cpu().numpy()[0]


def load_temperatures():
    p = APP / "calibration.json"
    if not p.exists():
        raise FileNotFoundError("app/calibration.json missing: run `python app/calibration.py` first")
    return {a: v["T"] for a, v in json.load(open(p)).items()}


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def calibrated_probs(x224):
    """-> {arch: (14,) calibrated probabilities, 'ensemble': mean of the four}."""
    T = load_temperatures()
    out = {a: sigmoid(raw_logits(a, x224) / T[a]) for a in ARCHS}
    out[ENSEMBLE] = np.mean([out[a] for a in ARCHS], axis=0)
    return out
