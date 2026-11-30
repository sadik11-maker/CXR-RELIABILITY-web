import os
from pathlib import Path

PROJECT_ROOT = Path(os.getenv("CXR_PROJECT_ROOT", "..")).resolve()
CORS_ORIGINS = [
    origin.strip()
    for origin in os.getenv("CORS_ORIGINS", "http://localhost:3000").split(",")
    if origin.strip()
]

FINDINGS = [
    "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration",
    "Mass", "Nodule", "Pneumonia", "Pneumothorax",
    "Consolidation", "Edema", "Emphysema", "Fibrosis",
    "Pleural_Thickening", "Hernia",
]

MODEL_NAMES = [
    "EfficientNet-B0", "ResNet50", "DenseNet121",
    "ConvNeXt-Tiny", "Hybrid A", "Hybrid C", "Hybrid D",
]
