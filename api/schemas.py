from pydantic import BaseModel
from typing import Optional

class PredictRequest(BaseModel):
    description: str
    equipment: str = ""
    area: str = ""
    equipment_type: str = ""
    department: str = ""

class RetrieveRequest(BaseModel):
    description: str
    top_k: int = 5

class KPIRequest(BaseModel):
    equipment_name: str

class FeedbackRequest(BaseModel):
    description:           str
    equipment:              str = ""
    area:                   str = ""
    predicted_cause:        str
    confirmed_cause:        str
    confirmed_duration_hr:  float | None = None
    confirmed_severity:     str | None = None
    rca_summary:            str | None = None