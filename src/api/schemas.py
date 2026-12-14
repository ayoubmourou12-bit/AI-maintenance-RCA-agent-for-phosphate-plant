from __future__ import annotations

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    description: str = Field(..., min_length=1, description="Technician incident description (FR or EN)")
    equipment: str = ""
    area: str = ""
    equipment_type: str = ""
    department: str = ""
    timestamp: Optional[datetime] = Field(
        default=None,
        description="Optional ISO timestamp of the incident; defaults to current server time",
    )
    include_shap: bool = Field(
        default=True,
        description="Compute SHAP feature attributions (set false for faster WhatsApp/agent calls)",
    )


class RetrieveRequest(BaseModel):
    description: str = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)
    equipment: str = ""
    area: str = ""
    exclude_planned: bool = True


class KPIRequest(BaseModel):
    equipment_name: str = Field(..., min_length=1)


class FeedbackRequest(BaseModel):
    description: str = Field(..., min_length=1)
    equipment: str = ""
    area: str = ""
    predicted_family: Optional[str] = None
    predicted_mechanism: Optional[str] = None
    predicted_cause: Optional[str] = None
    confirmed_cause: str = Field(..., min_length=1)
    confirmed_family: Optional[str] = None
    confirmed_mechanism: Optional[str] = None
    confirmed_duration_hr: Optional[float] = None
    confirmed_severity: Optional[str] = None
    rca_summary: Optional[str] = None
    source: str = "api"
