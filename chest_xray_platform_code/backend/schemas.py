from pydantic import BaseModel
from typing import Optional

class HealthResponse(BaseModel):
    status: str
    inference_ready: bool
    message: str

class ModelInfo(BaseModel):
    id: str
    name: str
    available: bool
    note: Optional[str] = None

class FindingScore(BaseModel):
    finding: str
    probability: float

class PredictionResponse(BaseModel):
    model: str
    findings: list[FindingScore]
    warning: str
